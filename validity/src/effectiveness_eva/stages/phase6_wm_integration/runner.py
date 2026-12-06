"""Phase 6 — wm_integration: cross-reference blueprint elements with code artifacts.

Pipeline:
  1. Build bp_code_map: blueprint element → matched functions, datasets, hooks, configs.
  2. Generate arch.json-compatible projection for downstream script generator.
  3. Generate human-readable integration report.
  4. Validate WM completeness.

Input:  All WM collections (exploration_items, code_functions, code_classes,
        experiment_hooks, config_parameters, dataset_specs, entry_points)
Output: bp_code_map collection in WM + arch_compat.json + integration_report.txt
"""

from __future__ import annotations

import json
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext

from .cross_ref import (
    build_bp_code_map,
    project_arch_compat,
    generate_integration_report,
)


def run_wm_integration(
    *,
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Build cross-references and generate integration outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Build bp_code_map ──
    bp_code_map = build_bp_code_map(wm)
    for bp_ref, mapping in bp_code_map.items():
        wm.upsert("bp_code_map", bp_ref, mapping, step="wm_integration")

    # ── 2. Generate arch.json-compatible projection ──
    arch_compat = project_arch_compat(wm)
    arch_path = output_dir / "arch_compat.json"
    arch_path.write_text(json.dumps(arch_compat, indent=2, ensure_ascii=False))

    # Also write to parent output dir for easy access by downstream tools
    parent_arch = ctx.output_dir / "arch_compat.json"
    parent_arch.write_text(json.dumps(arch_compat, indent=2, ensure_ascii=False))

    # ── 3. Generate integration report ──
    report = generate_integration_report(wm)
    report_path = output_dir / "integration_report.txt"
    report_path.write_text(report, encoding="utf-8")

    # Also write a JSON version
    summary = _build_summary_json(wm)
    (output_dir / "integration_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    feasibility = _build_feasibility_report(wm)
    (output_dir / "feasibility_report.json").write_text(
        json.dumps(feasibility, indent=2, ensure_ascii=False))

    # ── 4. Save final WM state ──
    wm_path = ctx.output_dir / "wm_state.json"
    wm.save(wm_path)


def _build_summary_json(wm: WorkingMemory) -> dict:
    """Build a JSON summary of the entire WM for downstream consumption."""
    return {
        "collections": {
            name: len(wm.get_collection(name))
            for name in sorted(wm.collection_names)
        },
        "total_nodes": wm.total_nodes,
        "checkpoints": {
            name: ckpt["status"]
            for name, ckpt in wm._checkpoints.items()
        },
        "exploration_items_summary": _summarize_items(wm),
        "feasibility_summary": _summarize_feasibility(wm),
    }


def _summarize_items(wm: WorkingMemory) -> list[dict]:
    """Summarize each exploration item with its match coverage."""
    items = wm.get_collection("exploration_items")
    summary = []
    for item_id, item in sorted(items.items()):
        summary.append({
            "id": item_id,
            "category": item.get("category", "?"),
            "priority": item.get("priority", "?"),
            "description": (item.get("description", "") or "")[:100],
            "status": item.get("status", "?"),
            "num_funcs": len(item.get("matched_functions", [])),
            "num_datasets": len(item.get("matched_datasets", [])),
            "num_configs": len(item.get("matched_configs", [])),
        })
    return summary


def _build_feasibility_report(wm: WorkingMemory) -> list[dict]:
    report = []
    for bp_ref, mapping in sorted(wm.get_collection("bp_code_map").items()):
        item = dict(mapping.get("feasibility_report", {}) or {})
        item["blueprint_element"] = bp_ref
        item["expected_metrics"] = _expected_metrics_for_mapping(wm, mapping)
        report.append(item)
    return report


def _summarize_feasibility(wm: WorkingMemory) -> dict:
    reports = _build_feasibility_report(wm)
    return {
        "total": len(reports),
        "runnable": sum(1 for item in reports if item.get("status") == "runnable"),
        "blocked": sum(1 for item in reports if item.get("status") == "blocked"),
    }


def _expected_metrics_for_mapping(wm: WorkingMemory, mapping: dict) -> list[str]:
    eval_plan = wm.get_node("evaluation_plan", "proposal-evaluation-plan-v1") or {}
    metrics = []
    for metric in eval_plan.get("metrics", []) or []:
        if isinstance(metric, dict) and metric.get("canonical_key"):
            metrics.append(metric.get("canonical_key"))
    return metrics[:5]
