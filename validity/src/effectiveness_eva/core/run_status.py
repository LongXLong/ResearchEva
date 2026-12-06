"""Helpers for interpreting evaluation script execution results."""

from __future__ import annotations

import json
import re
from typing import Any


MAX_WM_OUTPUT_CHARS = 12000


def derive_execution_status(result: Any) -> tuple[str, bool, dict]:
    payload = _last_json_object(result.stdout)
    if isinstance(payload, dict):
        explicit = str(payload.get("status", "")).lower()
        if explicit in {"partial", "partial_success"}:
            error = summarize_execution_error(result)
            error["reported_status"] = explicit
            error["error_type"] = "PartialExecution"
            return explicit, False, error

    semantic_error = semantic_error_from_stdout(result.stdout)
    if semantic_error:
        return "failed", False, semantic_error
    if result.success:
        output_issue = structured_output_issue(result.stdout)
        if output_issue:
            return "failed", False, output_issue
        return result.status, True, {}
    return result.status, False, summarize_execution_error(result)


def semantic_error_from_stdout(stdout: str) -> dict:
    """Detect non-success JSON payloads emitted by generated scripts.

    A generated wrapper can print a JSON payload after running a repository
    entry point. The wrapper process itself is not the source of truth: if the
    payload says the inner entry point only partially succeeded, returned a
    non-zero exit code, or carried a real warning/error pair, the run must stay
    failed so later phases do not promote partial metrics into final evidence.
    """
    payload = _last_json_object(stdout)
    if not isinstance(payload, dict):
        return {}
    status = str(payload.get("status", "")).lower()
    inner_exit = payload.get("exit_code")
    has_nonzero_inner_exit = isinstance(inner_exit, int) and inner_exit != 0
    has_warning = bool(payload.get("warning"))
    has_error_detail = bool(payload.get("error") or payload.get("traceback") or payload.get("stderr_tail"))

    if status in {"partial", "partial_success"} and has_nonzero_inner_exit:
        return {
            "error_type": "PartialExecution",
            "error_message": f"Inner entry point exited with code {inner_exit}: {payload.get('warning', payload.get('error', ''))}",
            "error_line": "",
            "traceback": str(payload.get("traceback") or payload.get("stderr_tail") or stdout)[:2000],
            "reported_status": status,
            "inner_exit_code": inner_exit,
        }

    if status not in {"error", "failed", "failure", "partial", "partial_success", "needs_review"}:
        if not (has_nonzero_inner_exit or (has_warning and has_error_detail)):
            return {}

    error_type = "ScriptReportedError"
    if status in {"partial", "partial_success"} or has_nonzero_inner_exit:
        error_type = "PartialExecution"

    message = payload.get("error") or payload.get("warning") or f"Script reported status={status or '<missing>'}"
    if has_nonzero_inner_exit:
        message = f"Inner entry point exited with code {inner_exit}: {message}"
    traceback = payload.get("traceback") or payload.get("stderr_tail") or payload.get("stdout_tail") or stdout

    return {
        "error_type": error_type,
        "error_message": str(message)[:500],
        "error_line": "",
        "traceback": str(traceback)[:2000],
        "reported_status": status,
        "inner_exit_code": inner_exit if isinstance(inner_exit, int) else None,
    }


def structured_output_issue(stdout: str) -> dict:
    """Detect successful processes that did not produce trustworthy JSON output."""
    payload = _last_json_object(stdout)
    if not isinstance(payload, dict):
        return {
            "error_type": "NoStructuredOutput",
            "error_message": "Script exited successfully but did not print a JSON result payload",
            "error_line": "",
            "traceback": stdout[:2000],
        }

    metric_data = payload.get("metrics", payload.get("results", payload))
    numeric_values = []
    if isinstance(metric_data, dict):
        if str(payload.get("status", "")).lower() == "success" and not metric_data:
            return {
                "error_type": "NoMetricsOutput",
                "error_message": "Script reported success but produced no metrics",
                "error_line": "",
                "traceback": stdout[:2000],
            }
        numeric_values = [
            value
            for value in metric_data.values()
            if isinstance(value, (int, float))
        ]
    has_explicit_status = "status" in payload
    if numeric_values and all(value == 0 for value in numeric_values) and not has_explicit_status:
        return {
            "error_type": "UnvalidatedMetrics",
            "error_message": "Script produced all-zero metrics without an explicit success status",
            "error_line": "",
            "traceback": stdout[:2000],
        }

    return {}


def summarize_execution_error(result: Any) -> dict:
    """Extract a structured error summary from execution output."""
    stderr = result.stderr or ""
    stdout = result.stdout or ""
    combined = "\n".join(part for part in (stderr, stdout) if part)

    error_type = "UnknownError"
    error_message = ""
    error_line = ""

    if getattr(result, "timeout", False):
        error_type = "Timeout"
        error_message = f"Process exceeded timeout and was killed after {getattr(result, 'runtime_seconds', 0):.1f}s"
    elif getattr(result, "killed", False):
        error_type = "Killed"
        error_message = "Process was killed by the sandbox"

    traceback_match = re.search(
        r"(?m)^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)):\s*(.*)$",
        combined,
    )
    if traceback_match and error_type == "UnknownError":
        error_type = traceback_match.group(1)
        error_message = traceback_match.group(2).strip()

    for line in stderr.splitlines():
        stripped = line.strip()
        if "Error:" in stripped or "Error " in stripped:
            if ":" in stripped:
                parts = stripped.split(":", 1)
                error_type = parts[0].strip()
                error_message = parts[1].strip() if len(parts) > 1 else ""
            break

    for line in combined.splitlines():
        if "line" in line.lower() and ('.py"' in line or ".py'" in line):
            error_line = line.strip()

    return {
        "error_type": error_type,
        "error_message": error_message[:500],
        "error_line": error_line[:200],
        "traceback": combined[-4000:],
    }


def compact_output_for_wm(text: str, limit: int = MAX_WM_OUTPUT_CHARS) -> str:
    """Store execution output without losing the final JSON payload.

    Generated scripts print the machine-readable result at the end. Keeping the
    first N characters can truncate that payload and break later phases. If a
    final JSON object exists, store that object; otherwise keep the tail where
    tracebacks and summaries usually live.
    """
    text = text or ""
    payload = _last_json_object(text)
    if isinstance(payload, dict):
        compacted = json.dumps(_trim_large_payload_fields(payload), ensure_ascii=False)
        if len(compacted) <= limit:
            return compacted
        return compacted[-limit:]
    if len(text) <= limit:
        return text
    return text[-limit:]


def _trim_large_payload_fields(payload: dict) -> dict:
    """Trim bulky text fields inside a structured run payload."""
    trimmed = dict(payload)
    for key in ("stdout_tail", "stderr_tail", "traceback", "error"):
        value = trimmed.get(key)
        if isinstance(value, str) and len(value) > 3000:
            trimmed[key] = value[-3000:]
    return trimmed


def _last_json_object(text: str) -> dict | None:
    """Parse the last JSON object from noisy stdout."""
    if not text:
        return None
    matches = list(re.finditer(r"\{", text))
    for match in reversed(matches):
        candidate = text[match.start():].strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None
