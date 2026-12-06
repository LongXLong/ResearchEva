"""Phase 10: Error diagnosis — diagnose failures (LLM).

Analyzes unsuccessful script runs to identify root causes and suggest fixes.

Input:  run_records (failed/timeout/killed), evaluation_scripts
Output: error_diagnoses in WM
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext

logger = logging.getLogger(__name__)

ERROR_CATEGORIES = [
    "path_error",
    "api_mismatch",
    "config_missing",
    "data_not_found",
    "type_error",
    "dependency_missing",
    "logic_error",
    "timeout",
]

FIX_STRATEGIES = [
    "replace_import",
    "add_sys_path",
    "fix_api_call",
    "add_config",
    "fix_data_path",
    "pip_install",
    "rewrite_logic",
    "increase_timeout",
]


def run_error_diagnosis(
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Diagnose all failed script executions."""
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = wm.get_collection("run_records")
    scripts = wm.get_collection("evaluation_scripts")

    failed_runs = {
        run_id: run for run_id, run in runs.items()
        if _needs_diagnosis(run)
    }

    if not failed_runs:
        logger.info("[phase10_error_diagnosis] no failed runs to diagnose")
        return

    clusters = _cluster_failed_runs(failed_runs)
    diagnosis_counter = 0
    all_diagnoses = []

    for run_id, run in sorted(failed_runs.items()):
        script_id = run.get("script_id", "")
        script = scripts.get(script_id, {})

        diagnosis_counter += 1
        diagnosis_id = f"DIAG_{diagnosis_counter:03d}"

        deterministic = _diagnose_deterministic(run, script)
        if ctx.llm is not None and _requires_llm_diagnosis(deterministic):
            ctx.llm.set_step(f"phase10_{run_id}")
            plan = wm.get_node("script_plans", script.get("plan_id", "")) if script.get("plan_id") else None
            diagnosis = _diagnose_with_llm(ctx.llm, run, script, wm, plan)
        else:
            diagnosis = deterministic

        for key, value in _diagnosis_context_from_run(run).items():
            if value and not diagnosis.get(key):
                diagnosis[key] = value
        cluster_key = _run_cluster_key(run)
        if clusters.get(cluster_key, {}).get("systemic"):
            diagnosis["systemic_error"] = True
            diagnosis["systemic_group_size"] = clusters[cluster_key]["count"]

        diagnosis["diagnosis_id"] = diagnosis_id
        diagnosis["run_id"] = run_id
        diagnosis["script_id"] = script_id
        diagnosis["applied"] = False
        diagnosis["fixed_script_version"] = ""

        wm.upsert(
            "error_diagnoses",
            diagnosis_id,
            diagnosis,
            step="error_diagnosis",
            merge_strategy="override",
        )
        all_diagnoses.append(diagnosis)

    (output_dir / "error_diagnoses.json").write_text(
        json.dumps(all_diagnoses, indent=2, ensure_ascii=False))

    logger.info("[phase10_error_diagnosis] diagnosed %d failures", len(all_diagnoses))


def _diagnose_deterministic(run: dict, script: dict) -> dict:
    """Basic deterministic error classification."""
    error = run.get("error_summary", {})
    error_type = error.get("error_type", "UnknownError")
    error_msg = error.get("error_message", "")
    stderr = run.get("stderr", "") or ""
    stdout = run.get("stdout", "") or ""
    combined_error = "\n".join(
        str(part or "") for part in (error_type, error_msg, stderr, stdout)
    )

    precise = _precise_error_diagnosis(combined_error, run)
    if precise:
        return precise

    # Classify error
    category = "logic_error"
    fix_strategy = "rewrite_logic"

    missing_match = re.search(
        r"(?:ModuleNotFoundError|ImportError):\s*No module named ['\"]([^'\"]+)['\"]",
        combined_error,
    ) or re.search(r"No module named ['\"]([^'\"]+)['\"]", combined_error)

    if missing_match:
        category = "dependency_missing"
        fix_strategy = "pip_install"
        error_type = "ModuleNotFoundError"
        error_msg = f"Missing module: {missing_match.group(1)}"

    elif error_type in ("ImportError", "ModuleNotFoundError"):
        category = "dependency_missing"
        fix_strategy = "pip_install"

    elif error_type in ("FileNotFoundError",):
        category = "data_not_found"
        fix_strategy = "fix_data_path"

    elif error_type in ("TypeError", "AttributeError", "ValueError"):
        category = "api_mismatch"
        fix_strategy = "fix_api_call"

    elif error_type in ("SyntaxError",):
        category = "logic_error"
        fix_strategy = "rewrite_logic"

    elif "timeout" in error_msg.lower() or run.get("timeout"):
        category = "timeout"
        fix_strategy = "increase_timeout"

    return {
        "error_type": error_type,
        "error_category": category,
        "root_cause": f"{error_type}: {error_msg[:200]}",
        "fix_strategy": fix_strategy,
        "fix_action": {"type": fix_strategy},
        "fix_description": f"Deterministic diagnosis: {category} → {fix_strategy}",
        "fixed_code_snippet": "",
        "confidence": 0.5,
        "alternative_fixes": [],
    }


def _requires_llm_diagnosis(diagnosis: dict) -> bool:
    """Reserve remote diagnosis for failures lacking a concrete local classification."""
    return float(diagnosis.get("confidence", 0) or 0) < 0.8


def _precise_error_diagnosis(text: str, run: dict) -> dict | None:
    """Classify common Python/CLI failures with concrete repair hints."""
    patterns = [
        (r"ModuleNotFoundError: No module named ['\"]([^'\"]+)['\"]", "ModuleNotFoundError", "dependency_missing", "pip_install", lambda m: {"package": m.group(1)}),
        (r"ImportError: No module named ['\"]([^'\"]+)['\"]", "ImportError", "dependency_missing", "pip_install", lambda m: {"package": m.group(1)}),
        (r"argument ([-\w]+): invalid choice: ['\"]?([^'\"\s]+)['\"]?.*choose from (.+)", "ArgumentChoiceError", "config_missing", "retry_with_modified_args", lambda m: {"argument": m.group(1), "invalid": m.group(2), "choices": re.findall(r"['\"]([^'\"]+)['\"]", m.group(3))}),
        (r"usage: .*? error: (?:the following arguments are required: )(.+)", "ArgumentRequiredError", "config_missing", "retry_with_modified_args", lambda m: {"required": [x.strip() for x in m.group(1).split(",")]}),
        (r"AttributeError: .* has no attribute ['\"]([^'\"]+)['\"].*Did you mean: ['\"]([^'\"]+)['\"]", "AttributeError", "api_mismatch", "fix_api_call", lambda m: {"replace": m.group(1), "with": m.group(2)}),
        (r"AttributeError: module ['\"]([^'\"]+)['\"] has no attribute ['\"]([^'\"]+)['\"]", "AttributeError", "api_mismatch", "fix_api_call", lambda m: {"module": m.group(1), "attribute": m.group(2)}),
        (r"TypeError: ['\"]?([^'\"]+)['\"]? object is not callable", "TypeError", "api_mismatch", "fix_api_call", lambda m: {"callable_object": m.group(1)}),
        (r"(?:TypeError:\s*)?['\"]?([^'\"]+)['\"]? object cannot be interpreted as an integer", "TypeError", "type_error", "rewrite_logic", lambda m: {"value_type": m.group(1), "scope": "generated_harness"}),
        (r"(?:TypeError:\s*)?['\"]?([^'\"]+)['\"]? object is not iterable", "TypeError", "type_error", "rewrite_logic", lambda m: {"value_type": m.group(1), "scope": "generated_harness"}),
        (r"TypeError: .* got an unexpected keyword argument ['\"]([^'\"]+)['\"]", "TypeError", "api_mismatch", "retry_with_modified_args", lambda m: {"remove_argument": m.group(1)}),
        (r"TypeError: .* missing .* required positional argument: ['\"]([^'\"]+)['\"]", "TypeError", "api_mismatch", "fix_api_call", lambda m: {"missing_argument": m.group(1)}),
        (r"FileNotFoundError: .*['\"]([^'\"]+)['\"]", "FileNotFoundError", "data_not_found", "fix_data_path", lambda m: {"path": m.group(1)}),
        (r"IsADirectoryError: .*['\"]([^'\"]+)['\"]", "IsADirectoryError", "path_error", "fix_data_path", lambda m: {"path_is_directory": m.group(1)}),
        (r"NotADirectoryError: .*['\"]([^'\"]+)['\"]", "NotADirectoryError", "path_error", "fix_data_path", lambda m: {"path_not_directory": m.group(1)}),
        (r"PermissionError: .*['\"]([^'\"]+)['\"]", "PermissionError", "path_error", "fix_data_path", lambda m: {"path": m.group(1)}),
        (r"SyntaxError: (.+)", "SyntaxError", "logic_error", "rewrite_logic", lambda m: {"message": m.group(1)}),
        (r"NameError: name ['\"]([^'\"]+)['\"] is not defined", "NameError", "api_mismatch", "fix_api_call", lambda m: {"name": m.group(1)}),
        (r"KeyError: ['\"]?([^'\"\n]+)['\"]?", "KeyError", "config_missing", "add_config", lambda m: {"key": m.group(1)}),
        (r"ValueError: (.+)", "ValueError", "config_missing", "retry_with_modified_args", lambda m: {"message": m.group(1)[:200]}),
        (r"SSL: CERTIFICATE_VERIFY_FAILED|certificate verify failed", "SSLError", "data_not_found", "fix_data_path", lambda m: {"network": "certificate_verify_failed"}),
        (r"CUDA out of memory|out of memory", "OutOfMemoryError", "config_missing", "retry_with_modified_args", lambda m: {"reduce": "batch_size"}),
        (r"TimeoutExpired|Process exceeded timeout", "Timeout", "timeout", "retry_with_modified_args", lambda m: {"reduce": "epochs_or_iterations"}),
    ]
    for pattern, err_type, category, strategy, action_builder in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if not match:
            continue
        target_file, target_line = _extract_traceback_location(text)
        action = action_builder(match)
        action["type"] = strategy
        return {
            "error_type": err_type,
            "error_category": category,
            "root_cause": f"{err_type}: {match.group(0)[:220]}",
            "fix_strategy": strategy,
            "fix_action": action,
            "fix_description": f"Detected {err_type}; recommended action: {strategy}",
            "fixed_code_snippet": "",
            "target_file": target_file,
            "target_line": target_line,
            "confidence": 0.8,
            "alternative_fixes": [],
        }
    return None


def _cluster_failed_runs(failed_runs: dict[str, dict]) -> dict[str, dict]:
    counts: dict[str, int] = {}
    for run in failed_runs.values():
        key = _run_cluster_key(run)
        counts[key] = counts.get(key, 0) + 1
    total = max(len(failed_runs), 1)
    return {
        key: {"count": count, "systemic": count / total > 0.5}
        for key, count in counts.items()
    }


def _run_cluster_key(run: dict) -> str:
    error = run.get("error_summary", {}) or {}
    message = re.sub(r"\s+", " ", str(error.get("error_message") or ""))[:160]
    return f"{error.get('error_type', 'UnknownError')}|{message}"


def _needs_diagnosis(run: dict) -> bool:
    """Return true for any completed run that did not produce valid results."""
    status = str(run.get("status", "") or "").lower()
    if status in {"success", "skipped", "blocked", "partial", "partial_success"}:
        return False
    if status in {"failed", "timeout", "killed", "error"}:
        return True
    return bool(run.get("error_summary") or run.get("exit_code") not in (None, 0))


def _diagnose_with_llm(llm, run: dict, script: dict, wm: WorkingMemory, plan: dict | None = None) -> dict:
    """Use LLM to diagnose script failure and suggest fix."""
    system_prompt = (
        "You are a Python debugging expert. Diagnose the script failure and suggest "
        "a concrete fix. Return only a JSON object."
    )

    # Build historical error context from all previous runs of this script
    script_id = script.get("script_id", "")
    historical_errors = ""
    if script_id:
        all_runs = wm.get_collection("run_records")
        prev_errors = []
        for rid, r in sorted(all_runs.items()):
            if r.get("script_id") == script_id and rid != run.get("run_id", ""):
                prev_err = r.get("error_summary", {})
                prev_stderr = str(r.get("stderr", ""))[:500]
                prev_errors.append(
                    f"  Previous run {rid}: exit={r.get('exit_code')}, "
                    f"error={prev_err.get('error_type', '?')} — {prev_err.get('error_message', '')[:200]}\n"
                    f"    stderr: {prev_stderr}"
                )
        if prev_errors:
            historical_errors = "PREVIOUS FAILURES FOR THIS SCRIPT:\n" + "\n".join(prev_errors) + "\n\n"

    # Build plan context
    plan_context = ""
    if plan:
        plan_context = f"""EXPERIMENT PLAN:
- Description: {plan.get('description', '')[:300]}
- Entry strategy: {plan.get('entry_strategy', '?')}
- Expected metrics: {json.dumps(plan.get('expected_metrics', []))}
- Call sequence:
{json.dumps(plan.get('call_sequence', []), indent=2)}

"""

    user_prompt = f"""Analyze this script execution failure and suggest a fix.

{historical_errors}{plan_context}ERROR:
- Exit code: {run.get('exit_code', '?')}
- Status: {run.get('status', '?')}
- Error type: {run.get('error_summary', {}).get('error_type', '?')}
- Error message: {run.get('error_summary', {}).get('error_message', '?')}

STDERR:
{run.get('stderr', '')[:3000]}

ERROR TRACEBACK:
{run.get('error_summary', {}).get('traceback', '')[:3000]}

STDOUT:
{run.get('stdout', '')[:1000]}

SCRIPT SOURCE:
{script.get('source_code', '')[:4000]}

Return a JSON object with:
- error_type: ImportError | SyntaxError | RuntimeError | ConfigError | DataError | Timeout | Other
- error_category: path_error | api_mismatch | config_missing | data_not_found | type_error | dependency_missing | logic_error | timeout
- root_cause: one-line explanation (be specific — name the exact variable/function/line that caused the failure)
- fix_strategy: replace_import | add_sys_path | fix_api_call | add_config | fix_data_path | pip_install | rewrite_logic | increase_timeout | retry_with_modified_args
- fix_action: structured object, e.g. {{"type":"retry_with_modified_args","argument":"--epochs","value":5}}
- fix_description: natural language explanation of the fix
- fixed_code_snippet: the COMPLETE corrected script (if the logic is fundamentally wrong, provide the entire fixed script, not just a snippet)
- target_file: repository-relative or absolute .py file to patch if the failure is inside evaluated repository code; otherwise empty string
- target_line: 1-based line number to patch if known; otherwise 0
- confidence: 0.0-1.0
- alternative_fixes: list of alternative fix dicts
"""
    try:
        result = llm.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=4096,
        )
        return {
            "error_type": result.get("error_type", "UnknownError"),
            "error_category": result.get("error_category", "logic_error"),
            "root_cause": result.get("root_cause", "Unknown"),
            "fix_strategy": result.get("fix_strategy", "rewrite_logic"),
            "fix_action": result.get("fix_action", {"type": result.get("fix_strategy", "rewrite_logic")}),
            "fix_description": result.get("fix_description", ""),
            "fixed_code_snippet": result.get("fixed_code_snippet", ""),
            "target_file": result.get("target_file", ""),
            "target_line": result.get("target_line", 0),
            "confidence": result.get("confidence", 0.5),
            "alternative_fixes": result.get("alternative_fixes", []),
        }
    except Exception as e:
        logger.warning("[phase10_error_diagnosis] LLM diagnosis failed: %s", e)
        return _diagnose_deterministic(run, script)


def _diagnosis_context_from_run(run: dict) -> dict:
    """Preserve structured execution context for later repair stages."""
    error = run.get("error_summary", {}) or {}
    text = "\n".join(
        str(part or "")
        for part in (
            error.get("error_line", ""),
            error.get("traceback", ""),
            error.get("error_message", ""),
            run.get("stderr", ""),
            run.get("stdout", ""),
        )
    )
    target_file, target_line = _extract_traceback_location(text)
    return {
        "error_message": error.get("error_message", ""),
        "error_line": error.get("error_line", ""),
        "error_traceback": error.get("traceback", ""),
        "target_file": target_file,
        "target_line": target_line,
    }


def _extract_traceback_location(text: str) -> tuple[str, int]:
    """Return the deepest Python file location from traceback-like text."""
    matches = list(re.finditer(r'File\s+["\']([^"\']+\.py)["\'],\s+line\s+(\d+)', text or ""))
    if not matches:
        return "", 0
    match = matches[-1]
    try:
        return match.group(1), int(match.group(2))
    except ValueError:
        return "", 0
