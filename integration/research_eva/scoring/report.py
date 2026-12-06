"""Human-readable Markdown for one score record."""
from __future__ import annotations
import json

from .constants import EFFECTIVENESS_DIMENSION_LABELS

LABELS = {"fidelity": "Code Fidelity", "effectiveness": "Idea Effectiveness", "novelty": "Idea Novelty"}
STATUS = {"scored": "Formal score", "provisional": "Provisional", "unscorable": "Unscorable", "failed": "Failed"}


def _num(value):
    return "—" if value is None else (f"{value:.1f}" if isinstance(value, float) else str(value))


def _module_line(name: str, item: dict) -> list[str]:
    lines = [f"### {LABELS[name]}", f"- Status: {STATUS.get(item.get('status'), item.get('status'))}",
             f"- Formal score: {_num(item.get('score'))}", f"- Candidate score (provisional): {_num(item.get('candidate_score'))}"]
    if item.get("reasons"):
        lines.append("- Reasons: " + "; ".join(map(str, item["reasons"])))
    if item.get("warnings"):
        lines.append("- Notes: " + "; ".join(map(str, item["warnings"])))
    return lines


def render_markdown(result: dict) -> str:
    total = result.get("total") or {}
    lines = ["# Three-Dimensional Research Quality Report", "",
             f"- Task: `{result.get('task_id')}`",
             f"- Scoring record: `{result.get('score_id') or 'Not saved'}`",
             f"- Rule version: `{result.get('rule_version')}`",
             f"- Scale version: `{result.get('scale_version')}`; prompt version: `{result.get('prompt_version')}`",
             f"- Input hash: `{result.get('input_sha256')}`",
             f"- Scored at: {result.get('scored_at')}",
             f"- Paper: `{((result.get('paper') or {}).get('path'))}`",
             f"- Paper content hash: `{((result.get('paper') or {}).get('sha256'))}`", ""]
    if not (result.get("paper") or {}).get("consistent", True):
        lines += ["> Paper identity or cross-module provenance failed validation; formal total withheld.", ""]
        lines += [f"> - {error}" for error in (result.get("paper") or {}).get("errors", [])]
        lines.append("")

    lines += ["## Total Score", f"- Status: {STATUS.get(total.get('status'), total.get('status'))}",
              f"- Formal total: {_num(total.get('score'))}",
              f"- Formally scored modules: {total.get('formal_module_count', 0)}/3",
              f"- Candidate total (provisional): {_num(total.get('candidate_score'))}",
              f"- Display: {total.get('prompt') if total.get('score') is None else str(_num(total.get('display')))}"]
    if total.get("reasons"):
        lines.append("- Explanation: " + "; ".join(map(str, total["reasons"])))
    if (total.get("proxy") or {}).get("formal") is False:
        lines.append(f"- Composite proxy (informal reference): {_num(total['proxy'].get('display'))}. "
                     "Uses the configured outer weights in a weighted harmonic mean of formal fidelity, formal effectiveness, and the novelty P/M proxy.")
    lines += ["", "| Module | Weight | Formal score | Candidate score | Status | Realization factor | Effective novelty N_eff | Harmonic denominator term (w/s) |",
              "|---|---:|---:|---:|---|---:|---:|---:|"]
    for module in ("fidelity", "effectiveness", "novelty"):
        component = (total.get("components") or {}).get(module) or {}
        term = component.get("harmonic_term")
        if term is None:
            term = component.get("candidate_harmonic_term")
        factor = component.get("fidelity_realization_factor")
        factor_text = "—" if factor is None else f"{factor:.4f}"
        effective = component.get("effective_score")
        if effective is None:
            effective = component.get("candidate_effective_score")
        term_str = "—" if term is None else f"{term:.4f}"
        lines.append(f"| {LABELS[module]} | {component.get('weight')} | {_num(component.get('score'))} | "
                     f"{_num(component.get('candidate_score'))} | {STATUS.get(component.get('status'), component.get('status'))} | "
                     f"{factor_text} | "
                     f"{_num(effective)} | {term_str} |")
    lines.append("")

    fidelity = result.get("fidelity") or {}
    coverage = fidelity.get("coverage") or {}
    blend = (coverage.get("aggregation") in {"block_mean_min_blend", "block_mean_min_blend_with_critical_missing_penalty"}
             or result.get("rule_version") == "composite-scoring-1.5.0")
    formula = ("Aggregate published block scores as 0.5 × mean + 0.5 × minimum to emphasize weak blocks. "
               if blend else "Equally aggregate the original published block values.")
    lines += ["## Code Fidelity", *_module_line("fidelity", fidelity)[1:], "",
              f"> {formula}Numerical scores do not replace original grades or conflict judgments.", ""]
    lines += ["| Block | adjusted_score | Effective block score | critical_missing | Grade | Review required | Conflict | Notes |", "|---|---:|---:|---|---|---|---|---|"]
    for block in fidelity.get("blocks") or []:
        lines.append(f"| {block.get('block_id')} {block.get('block_name') or ''} | {block.get('adjusted_score') if block.get('adjusted_score') is not None else '—'} | "
                     f"{block.get('effective_score') if block.get('effective_score') is not None else '—'} | {'、'.join(map(str, block.get('critical_missing') or [])) or '—'} | "
                     f"{block.get('level') or 'Not scored'} | {block.get('review_required')} | "
                     f"{'；'.join(map(str, block.get('conflicts') or [])) or 'None'} | {block.get('review_hint') or 'None'} |")
    blend_detail = (f"; block mean: {_num(coverage.get('block_mean_score'))}; "
                    f"minimum block score: {_num(coverage.get('block_min_score'))}; "
                    f"weakest block IDs: {', '.join(coverage.get('min_block_ids') or []) or '—'}"
                    if blend else "")
    lines += ["", f"Block coverage: {coverage.get('block_with_value')}/{coverage.get('block_total')}; "
                  f"missing score values: {', '.join(map(str, coverage.get('missing_block_ids') or [])) or 'None'}; "
                  f"missing scoring records: {', '.join(map(str, coverage.get('missing_scoring_ids') or [])) or 'None'}; "
                  f"missing mappings: {', '.join(map(str, coverage.get('missing_mapping_ids') or [])) or 'None'}"
                  f"{blend_detail}。", ""]

    lines += ["White-grade semantics awaiting independent audit: " + (", ".join(coverage.get("pending_white_audit_block_ids") or []) or "None"),
              "White-grade gates awaiting human review: " + (", ".join(coverage.get("white_gate_review_block_ids") or []) or "None"), ""]
    effectiveness = result.get("effectiveness") or {}
    lines += ["## Idea Effectiveness", *_module_line("effectiveness", effectiveness)[1:], ""]
    coverage = effectiveness.get("coverage") or {}
    lines += [f"- Applicable requirements K: {coverage.get('applicable_total')}; full coverage rate: "
              f"{_num(coverage.get('full_coverage_display'))}%",
              f"- Excluded requirements: {coverage.get('excluded')}"]
    if coverage.get("deduplicated_count", 0) > 0:
        mappings = "、".join(f"{item['dropped_id']} → {item['kept_id']}"
                            for item in effectiveness["deduplicated_requirements"])
        lines.append(f"- Requirements before deduplication: {coverage['raw_requirement_total']}. "
                     f"Removed duplicates: {coverage['deduplicated_count']} ({mappings}).")
    lines.append("")
    lines.append(f"- Total author experiments: {coverage.get('author_experiment_total', 0)} ({', '.join(coverage.get('author_experiment_ids_all') or []) or 'None'})")
    for contradiction in effectiveness.get("reason_contradictions") or []:
        lines.append(f"- Inaccurate source reason: {contradiction.get('requirement_id')} / {contradiction.get('dimension')}: {contradiction.get('text')}")
    if effectiveness.get("applicability_flags"):
        lines += ["### Applicability Flags in Source Reasons", "| Requirement | Field | Rule | Triggering text |", "|---|---|---|---|"]
        for flag in effectiveness["applicability_flags"]:
            lines.append(f"| {flag.get('requirement_id')} | {flag.get('field')} | {flag.get('rule_id')} | "
                         f"{flag.get('text')} |")
        lines.append("")
    snapshot = result.get("applicability_snapshot") or {}
    if snapshot.get("records") is not None:
        lines += ["### Applicability Review Snapshot for This Score",
                  f"- Effectiveness source run: `{snapshot.get('source_run_id')}`; records used: {len(snapshot.get('records') or [])}",
                  "```json", json.dumps(snapshot.get("records") or [], ensure_ascii=False, indent=2), "```", ""]
    if effectiveness.get("applicability"):
        lines += ["### Applicability Review Records", "| Requirement | Decision | Reason | Evidence | Reviewer | Time |",
                  "|---|---|---|---|---|---|"]
        for record in effectiveness["applicability"]:
            lines.append(f"| {record.get('requirement_id')} | {record.get('decision')} | {record.get('reason')} | "
                         f"{record.get('evidence')} | {record.get('reviewer')} | {record.get('created')} |")
        lines.append("")
    for requirement in effectiveness.get("requirements") or []:
        lines.append(f"### {requirement.get('requirement_id')} {requirement.get('name') or ''} "
                     f" ({requirement.get('score')} points)")
        lines.append("- Matched experiments: " + (", ".join(requirement.get("author_experiment_ids") or []) or "No match"))
        for dimension, label in EFFECTIVENESS_DIMENSION_LABELS.items():
            criterion = (requirement.get("criteria") or {}).get(dimension) or {}
            lines.append(f"- {label}：{criterion.get('aligned')}；{criterion.get('reason') or ''}")
        for issue in requirement.get("evidence_issues") or []:
            lines.append(f"- Evidence issue: {issue}")
        lines.append("")

    novelty = result.get("novelty") or {}
    lines += ["## Idea Novelty", *_module_line("novelty", novelty)[1:], ""]
    proxy = novelty.get("proxy") or {}
    if proxy.get("formal") is False:
        lines += [f"- Novelty proxy (informal reference): {_num(proxy.get('display'))}. "
                  "R is unknown; the retained dimensions cover 70% of original weights: (0.20 × P + 0.50 × M) ÷ 0.70.", ""]
    if novelty.get("failure_detail"):
        lines += ["Failure details:", "```json", json.dumps(novelty["failure_detail"], ensure_ascii=False, indent=2), "```"]
    lines += ["| Component | Tier | Weight | Weighted contribution | Comparison IDs |", "|---|---:|---:|---:|---|"]
    for code in ("P", "M", "R"):
        item = (novelty.get("dimensions") or {}).get(code) or {}
        lines.append(f"| {code} {item.get('label')} | {_num(item.get('score'))} | {item.get('weight')} | "
                     f"{_num(item.get('weighted_contribution'))} | {'、'.join(map(str, item.get('comparison_ids') or []))} |")
    lines += ["", "### Component Evidence"]
    for code in ("P", "M", "R"):
        item = (novelty.get("dimensions") or {}).get(code) or {}
        lines += [f"- **{code}** Shared: {item.get('shared_content') or '—'}; differences: {item.get('essential_differences') or '—'}; "
                  f"justification: {item.get('justification') or item.get('reason') or '—'}; next tier not reached: {item.get('next_tier_reason') or '—'}"]
    relation = (novelty.get("dimensions") or {}).get("R") or {}
    if "implemented_and_validated" in relation:
        lines.append(f"- implemented_and_validated：{relation['implemented_and_validated']}")
    if relation.get("capped_reason"):
        lines.append(f"- R cap: {relation['capped_from']} -> {relation['score']}. {relation['capped_reason']}")
    lines += ["", "Model, reference landscape, and source judgment status:", "```json",
              json.dumps({"model_binding": result.get("model_binding"),
                          "novelty_model": novelty.get("model"),
                          "reference_space": novelty.get("reference_space"),
                          "attribution": novelty.get("attribution"),
                          "input_sha256": novelty.get("input_sha256")}, ensure_ascii=False, indent=2), "```", ""]
    lines += ["## Formal Scoring Blockers and Review Items", "```json",
              json.dumps({"total_blockers": total.get("blockers"), "module_reasons": {
                  module: (result.get(module) or {}).get("reasons") for module in LABELS}},
                  ensure_ascii=False, indent=2), "```", ""]
    lines += ["## Source Runs", "```json", json.dumps(result.get("source_runs"), ensure_ascii=False, indent=2), "```"]
    return "\n".join(lines)
