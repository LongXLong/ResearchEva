"""Pipeline health report generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from effectiveness_eva.core.wm import WorkingMemory


def build_health_report(wm: WorkingMemory) -> dict[str, Any]:
    plans = list(wm.get_collection("script_plans").values())
    scripts = list(wm.get_collection("evaluation_scripts").values())
    runs = list(wm.get_collection("run_records").values())
    terminal_runs = _latest_runs_by_script(runs)
    results = list(wm.get_collection("experiment_results").values())
    eval_plan = wm.get_node("evaluation_plan", "proposal-evaluation-plan-v1") or {}
    planned = _planned_experiment_count(eval_plan)
    blocked = [plan for plan in plans if plan.get("status") == "blocked" or plan.get("entry_strategy") == "blocked"]
    partial_statuses = {"partial", "partial_success"}
    partial = [
        run for run in terminal_runs
        if str(run.get("status", "")).lower() in partial_statuses
        or "partial_success" in str(run.get("stdout", "")).lower()
    ]
    failed = [
        run for run in terminal_runs
        if str(run.get("status", "")).lower() not in {"success", "skipped", "blocked", *partial_statuses}
    ]
    evidence_results = [
        result for result in results
        if result.get("validated") and str(result.get("status", "")).lower() in {"final", "partial"}
    ]
    useful_metric_count = sum(len(result.get("metrics", []) or []) for result in evidence_results)

    return {
        "planned_experiments": planned,
        "script_plans": len(plans),
        "implemented_scripts": len(scripts),
        "executed_runs": len(runs),
        "successful_runs": sum(1 for run in terminal_runs if run.get("status") == "success"),
        "partial_runs": len(partial),
        "failed_runs": len(failed),
        "transient_failed_runs": sum(
            1 for run in runs
            if str(run.get("status", "")).lower() in {"failed", "timeout", "killed", "error"}
        ) - len(failed),
        "blocked_plans": len(blocked),
        "valid_results": len(evidence_results),
        "valid_metric_count": useful_metric_count,
        "blocked_reasons": _blocked_reasons(blocked),
        "failed_reasons": _failed_reasons(failed),
        "phase_checkpoints": getattr(wm, "_checkpoints", {}),
    }


def write_health_report(wm: WorkingMemory, output_dir: Path) -> None:
    report = build_health_report(wm)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "health_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "health_report.md").write_text(render_health_markdown(report), encoding="utf-8")


def render_health_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Pipeline Health Report",
        "",
        f"- Planned experiments: {report.get('planned_experiments', 0)}",
        f"- Script plans: {report.get('script_plans', 0)}",
        f"- Implemented scripts: {report.get('implemented_scripts', 0)}",
        f"- Executed runs: {report.get('executed_runs', 0)}",
        f"- Successful runs: {report.get('successful_runs', 0)}",
        f"- Partial runs: {report.get('partial_runs', 0)}",
        f"- Failed runs: {report.get('failed_runs', 0)}",
        f"- Transient failed runs: {report.get('transient_failed_runs', 0)}",
        f"- Blocked plans: {report.get('blocked_plans', 0)}",
        f"- Valid metric count: {report.get('valid_metric_count', 0)}",
        "",
        "## Blocked Reasons",
    ]
    for reason, count in report.get("blocked_reasons", {}).items():
        lines.append(f"- {reason}: {count}")
    if not report.get("blocked_reasons"):
        lines.append("- None")
    lines.append("")
    lines.append("## Failed Reasons")
    for reason, count in report.get("failed_reasons", {}).items():
        lines.append(f"- {reason}: {count}")
    if not report.get("failed_reasons"):
        lines.append("- None")
    return "\n".join(lines)


def _planned_experiment_count(eval_plan: dict) -> int:
    return sum(len(eval_plan.get(key, []) or []) for key in ("main_experiments", "auxiliary_experiments", "ablation_experiments"))


def _latest_runs_by_script(runs: list[dict]) -> list[dict]:
    latest: dict[str, tuple[int, dict]] = {}
    for run in runs:
        script_id = str(run.get("script_id", "") or run.get("run_id", ""))
        rank = _run_rank(str(run.get("run_id", "")))
        existing = latest.get(script_id)
        if existing is None or rank >= existing[0]:
            latest[script_id] = (rank, run)
    return [item[1] for item in latest.values()]


def _run_rank(run_id: str) -> int:
    import re

    match = re.search(r"(\d+)$", run_id)
    return int(match.group(1)) if match else 0


def _blocked_reasons(plans: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for plan in plans:
        for item in (plan.get("feasibility", {}) or {}).get("blocked_reasons", []) or []:
            reason = item.get("reason") if isinstance(item, dict) else str(item)
            if reason:
                counts[reason[:200]] = counts.get(reason[:200], 0) + 1
    return counts


def _failed_reasons(runs: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for run in runs:
        summary = run.get("error_summary", {}) or {}
        reason = summary.get("error_message") or summary.get("error_type") or "script execution failed"
        counts[str(reason)[:200]] = counts.get(str(reason)[:200], 0) + 1
    return counts
