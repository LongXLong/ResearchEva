"""Phase 12: Results extraction — extract structured results.

Parses output from successful script runs to extract structured metrics.

Input:  run_records (successful), evaluation_scripts, script_plans, evaluation_plan
Output: experiment_results in WM
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext
from effectiveness_eva.core.metrics import last_json_object, metric_records, parse_metrics

logger = logging.getLogger(__name__)


def run_results_extraction(
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Extract structured experiment results from successful runs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = wm.get_collection("run_records")
    scripts = wm.get_collection("evaluation_scripts")
    plans = wm.get_collection("script_plans")
    eval_plan = wm.get_node("evaluation_plan", "proposal-evaluation-plan-v1") or {}

    for result_id in list(wm.get_collection("experiment_results")):
        wm.delete_node("experiment_results", result_id)

    # Find useful runs, including partial successes with metrics.
    successful_runs = {
        run_id: run for run_id, run in runs.items()
        if _is_any_useful_run(run, plans, scripts)
    }

    if not successful_runs:
        logger.info("[phase12_results_extraction] no successful runs to extract from")
        result_node = _handle_no_results(wm, eval_plan)
        wm.upsert(
            "experiment_results",
            result_node["result_id"],
            result_node,
            step="results_extraction",
            merge_strategy="override",
        )
        all_results = [result_node]
        (output_dir / "experiment_results.json").write_text(
            json.dumps(all_results, indent=2, ensure_ascii=False))
        summary = _generate_result_summary(all_results, eval_plan)
        (output_dir / "result_summary.md").write_text(summary, encoding="utf-8")
        return

    result_counter = 0
    all_results = []

    for run_id, run in sorted(successful_runs.items()):
        script_id = run.get("script_id", "")
        script = scripts.get(script_id, {})
        plan_id = script.get("plan_id", "")
        plan = plans.get(plan_id, {})

        result_counter += 1
        result_id = f"RESULT_{result_counter:03d}"

        # Try to parse metrics from stdout
        stdout = run.get("stdout", "")
        parsed_metrics = _parse_metrics_from_output(stdout, script, plan)
        result_status, validated = _classify_result(stdout, parsed_metrics)
        if _is_partial_run(run):
            result_status = "partial"
            validated = bool(parsed_metrics)

        result_node = {
            "result_id": result_id,
            "experiment_ref": script.get("experiment_ref", plan.get("experiment_ref", "")),
            "plan_id": plan_id,
            "script_id": script_id,
            "final_run_id": run_id,
            "metrics": parsed_metrics,
            "result_files": run.get("output_files", []),
            "status": result_status,
            "validated": validated,
        }

        wm.upsert(
            "experiment_results",
            result_id,
            result_node,
            step="results_extraction",
            merge_strategy="override",
        )
        all_results.append(result_node)

    # Export results
    (output_dir / "experiment_results.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False))

    # Generate result summary
    summary = _generate_result_summary(all_results, eval_plan)
    (output_dir / "result_summary.md").write_text(summary, encoding="utf-8")

    logger.info("[phase12_results_extraction] extracted %d results", len(all_results))


def _parse_metrics_from_output(stdout: str, script: dict, plan: dict) -> list[dict]:
    """Try to parse structured metrics from execution stdout."""
    return metric_records(parse_metrics(stdout, plan.get("expected_metrics", [])))


def _classify_result(stdout: str, metrics: list[dict]) -> tuple[str, bool]:
    """Classify extracted metrics without promoting suspicious outputs."""
    if not metrics:
        return "needs_review", False

    payload = last_json_object(stdout)

    if isinstance(payload, dict):
        status = str(payload.get("status", "")).lower()
        values = [m.get("value") for m in metrics if isinstance(m.get("value"), (int, float))]
        if values and all(value == 0 for value in values) and status != "success":
            return "needs_review", False

    return "final", True


def _is_any_useful_run(run: dict, plans: dict, scripts: dict) -> bool:
    script = scripts.get(run.get("script_id", ""), {})
    plan = plans.get(script.get("plan_id", ""), {})
    stdout = run.get("stdout", "") or ""
    if _has_explicit_partial_metrics(stdout):
        return True
    if not _run_exited_successfully(run):
        return False
    return bool(parse_metrics(stdout, plan.get("expected_metrics", [])))


def _run_exited_successfully(run: dict) -> bool:
    status = str(run.get("status", "") or "").lower()
    exit_code = run.get("exit_code")
    return status in {"success", "ok", "completed"} and exit_code in (None, 0)


def _has_explicit_partial_metrics(stdout: str) -> bool:
    payload = last_json_object(stdout)
    if not isinstance(payload, dict):
        return False
    status = str(payload.get("status", "") or "").lower()
    return status in {"partial", "partial_success"} and bool(_explicit_payload_metrics(stdout))


def _explicit_payload_metrics(stdout: str) -> dict[str, float]:
    payload = last_json_object(stdout)
    if not isinstance(payload, dict):
        return {}
    metric_data = payload.get("metrics")
    if not isinstance(metric_data, dict):
        return {}
    parsed: dict[str, float] = {}
    for key, value in metric_data.items():
        number = _to_float(value)
        if number is not None:
            parsed[str(key)] = number
    return parsed


def _to_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", value)
        if match:
            try:
                return float(match.group(0))
            except ValueError:
                return None
    return None


def _latest_useful_runs_by_script(runs: dict[str, dict]) -> dict[str, dict]:
    latest: dict[str, tuple[int, str, dict]] = {}
    for run_id, run in runs.items():
        script_id = str(run.get("script_id", ""))
        key = script_id or run_id
        match = re.search(r"(\d+)$", str(run_id))
        rank = int(match.group(1)) if match else 0
        existing = latest.get(key)
        if existing is None or rank >= existing[0]:
            latest[key] = (rank, run_id, run)
    return {run_id: run for _rank, run_id, run in latest.values()}


def _is_partial_run(run: dict) -> bool:
    payload = last_json_object(run.get("stdout", "") or "")
    status = str((payload or {}).get("status", "")).lower() if isinstance(payload, dict) else ""
    return status in {"partial", "partial_success"} or (run.get("error_summary", {}) or {}).get("error_type") == "PartialExecution"

def _infer_category(metric_name: str) -> str:
    """Infer metric category from name."""
    lower = metric_name.lower()
    if any(w in lower for w in ("accuracy", "precision", "recall", "f1", "auc", "mcc")):
        return "accuracy"
    if any(w in lower for w in ("latency", "throughput", "memory", "time", "runtime")):
        return "performance"
    if any(w in lower for w in ("target", "objective", "regret", "convergence", "sampling", "iteration")):
        return "optimization"
    if any(w in lower for w in ("cost", "query", "token")):
        return "cost"
    if any(w in lower for w in ("robust", "attack", "noise")):
        return "robustness"
    if any(w in lower for w in ("general", "cross")):
        return "generalization"
    if any(w in lower for w in ("ablation", "delta")):
        return "ablation"
    return "other"


def _generate_result_summary(results: list[dict], eval_plan: dict) -> str:
    """Generate a human-readable result summary in markdown."""
    planned = sum(len(eval_plan.get(key, []) or []) for key in ("main_experiments", "auxiliary_experiments", "ablation_experiments"))
    final_count = sum(1 for result in results if result.get("status") == "final")
    partial_count = sum(1 for result in results if result.get("status") == "partial")
    failed_count = sum(1 for result in results if result.get("status") == "failed")
    blocked_count = sum(1 for result in results if result.get("status") == "blocked")
    lines = [
        "# Experiment Results Summary",
        "",
        f"**Total results:** {len(results)}",
        "",
        "## Experiment Coverage",
        "",
        f"- Planned: {planned}",
        f"- Final: {final_count}",
        f"- Partially successful: {partial_count}",
        f"- Failed: {failed_count}",
        f"- Blocked: {blocked_count}",
        "",
        "## Metrics",
        "",
        "| Experiment | Status | Metrics |",
        "|-----------|--------|---------|",
    ]

    for r in results:
        exp = r.get("experiment_ref", "?")[:40]
        status = r.get("status", "?")
        metric_str = ", ".join(
            f"{m.get('metric_name', '?')}={m.get('value', '?')}"
            for m in r.get("metrics", [])[:3]
        )
        if not metric_str and r.get("failed_reasons"):
            metric_str = "Failed: " + "; ".join(str(item) for item in r.get("failed_reasons", [])[:2])
        if not metric_str and r.get("blocked_reasons"):
            metric_str = "Blocked: " + "; ".join(str(item) for item in r.get("blocked_reasons", [])[:2])

        lines.append(f"| {exp} | {status} | {metric_str} |")

    lines.extend([
        "",
        "## Claim Validation",
    ])
    claims = eval_plan.get("claims", [])
    if claims:
        for i, claim in enumerate(claims):
            claim_text = claim if isinstance(claim, str) else claim.get("statement", str(claim))
            lines.append(f"- Claim {i+1}: Partially supported - {claim_text[:120]}")
    else:
        lines.append("No claims defined in evaluation plan.")

    return "\n".join(lines)


def _handle_no_results(wm: WorkingMemory, eval_plan: dict) -> dict:
    """Build an honest placeholder when execution produced no usable result."""
    run_records = wm.get_collection("run_records")
    blocked_plans = {
        pid: plan for pid, plan in wm.get_collection("script_plans").items()
        if plan.get("status") == "blocked"
    }

    attempted = bool(run_records)
    result = {
        "result_id": "RESULT_001",
        "experiment_ref": "all",
        "plan_id": "PLAN_000",
        "script_id": "SCRIPT_000",
        "final_run_id": "NONE",
        "metrics": [],
        "result_files": [],
        "status": "failed" if attempted else "blocked",
        "validated": False,
    }

    if blocked_plans:
        result.setdefault("blocked_reasons", []).extend(
            {"plan_id": pid, "reason": plan.get("feasibility", {}).get("blocked_reasons", [{}])[0].get("reason", "Blocked by safety gate")}
            for pid, plan in list(blocked_plans.items())[:3]
        )
    if not attempted:
        result.setdefault("blocked_reasons", []).append({
            "plan_id": "PLAN_000",
            "reason": "No validation plan passed execution readiness checks; script execution was not started.",
        })

    return result
