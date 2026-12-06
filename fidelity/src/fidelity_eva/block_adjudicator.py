"""Conservative final block adjudicator.

Principle: correct a block only when an independent, block-level verdict with a
known source says otherwise. Everything else is kept as recorded and described
by diagnostics. Commitment-level and gap-level records never change a block's
status (R3, R4). Rule order: R2, then R1, then R5 (keep). Rule R3 and R4 are
evaluated for every block and only ever add diagnostics.

No model is called and no ground truth is read. Inputs are normalized records
from adjudication_normalizer; outputs are plain dicts ready for JSON/CSV.
"""
from __future__ import annotations

from typing import Any

from fidelity_eva.adjudication_diagnostics import (
    FIELD_PROVENANCE, compute_diagnostics, evidence_quality,
)
from fidelity_eva.adjudication_normalizer import BLOCK_STATUSES, EMPTY, MISSING, NULL

ADJUDICATOR_VERSION = "block_adjudicator_v1"
NOT_APPLICABLE = "not_applicable"
ABSTAIN_STATUS = "insufficient_evidence"


def _candidate(name: str, value: Any, eligible: bool, reason: str) -> dict[str, Any]:
    return {"candidate": name, "value": value, "eligible": eligible, "reason": reason,
            "provenance": FIELD_PROVENANCE.get(name, {}).get("source", "")}


def authority_candidates(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Audit every block-level field against the authority criteria.

    A field may act as an authoritative block verdict only when it (1) is
    block-level, (2) is independent of the original status, (3) is independent
    of the commitment aggregate, (4) has a known source and meaning, and
    (5) covers the same review scope. The checks below apply those criteria to
    this run's data; a rejected field is reported with its reason.
    """
    declared = rec["declared_commitments"]
    has_commitments = bool(declared) or bool(rec["commitment_judgments"])

    semantic = rec["semantic_status"]
    semantic_reason = ("semantic_status enum is consistent/inconsistent (paper-code consistency), "
                       "not a block implementation status; no mapping is defined, so it cannot be applied")
    if semantic in (None, "", "not_reviewed"):
        semantic_reason = f"no informative value (semantic_status={semantic!r}); " + semantic_reason

    model_status = rec["model_status"]["value"] if rec["model_status"]["known"] else rec["model_status"]["raw"]
    model_reason = ("model_status is the commitment aggregate written at merge time "
                    "(commitment_batches.py:427); not an independent block verdict")

    label = rec["model_label"]
    if has_commitments:
        label_reason = ("block has commitments; its raw label is superseded by commitment aggregation by design "
                        "(system_review.py:3134-3137) and is not an independent block verdict")
    elif label in (None, ""):
        label_reason = "no label recorded"
    elif label not in BLOCK_STATUSES:
        label_reason = f"label {label!r} is not a block status; kept verbatim, not mapped"
    else:
        label_reason = "block without commitments; raw label is the block's own verdict"
    label_eligible = (not has_commitments) and label in BLOCK_STATUSES
    if rec["model_label_state"] in (EMPTY, MISSING, NULL):
        label_reason += f"; model_label state={rec['model_label_state']}"

    return [
        _candidate("semantic_status", semantic, False, semantic_reason),
        _candidate("model_status", model_status, False, model_reason),
        _candidate("model_label", label, label_eligible, label_reason),
        _candidate("execution_status", rec["execution_status"], False,
                   "completion of execution is not a semantic verdict (execution_status is not used for coverage)"),
        _candidate("capability_check.validation_status", rec["capability_validation_status"], False,
                   "evidence-contract status (accepted/pending), not a verdict"),
        _candidate("rationale", rec["rationale"], False,
                   "free text joining commitment statuses; not an independent verdict"),
    ]


def _trace(rule_id: str, check: str, fields: str, result: str, effect: str, detail: str) -> dict[str, Any]:
    return {"rule_id": rule_id, "check": check, "fields_used": fields, "result": result,
            "effect": effect, "detail": detail}


def _r1_trace(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in candidates:
        rows.append(_trace(
            "R1", f"authority_criteria:{item['candidate']}", item["candidate"],
            "eligible" if item["eligible"] else "rejected",
            "candidate" if item["eligible"] else "none",
            f"value={item['value']!r}; {item['reason']}",
        ))
    return rows


def _r2_trace(eligible: list[dict[str, Any]]) -> tuple[bool, list[dict[str, Any]]]:
    values = sorted({str(item["value"]) for item in eligible})
    conflict = len(values) > 1
    row = _trace("R2", "two_or_more_eligible_block_verdicts_disagree",
                 ",".join(item["candidate"] for item in eligible) or "(none)",
                 "triggered" if conflict else "not_triggered",
                 "ABSTAIN" if conflict else "none",
                 f"eligible={len(eligible)}; distinct values={values}")
    return conflict, [row]


def _r3_trace(rec: dict[str, Any], diag: dict[str, Any], original: str | None) -> list[dict[str, Any]]:
    rows = []

    def add(check: str, condition: bool | None, fields: str, detail: str) -> None:
        if condition is None:
            result = "not_evaluable"
        else:
            result = "triggered" if condition else "not_triggered"
        rows.append(_trace("R3", check, fields, result, "diagnostic_only", detail))

    add("R3.implemented_with_not_found_commitment",
        original == "implemented" and diag["not_found_count"] > 0 if original else None,
        "status; commitment_judgments[].status",
        f"not_found_count={diag['not_found_count']}")
    add("R3.implemented_with_partial_commitment",
        original == "implemented" and diag["partially_implemented_count"] > 0 if original else None,
        "status; commitment_judgments[].status",
        f"partially_implemented_count={diag['partially_implemented_count']}")
    add("R3.not_found_with_implemented_commitment",
        original == "not_found" and diag["implemented_count"] > 0 if original else None,
        "status; commitment_judgments[].status",
        f"implemented_count={diag['implemented_count']}")
    add("R3.partial_with_all_commitments_implemented",
        original == "partially_implemented" and diag["judgment_count"] > 0
        and diag["implemented_count"] == diag["judgment_count"] if original else None,
        "status; commitment_judgments[].status",
        f"implemented_count={diag['implemented_count']} of judgment_count={diag['judgment_count']}")
    add("R3.not_reviewed_commitments_present",
        diag["not_reviewed_count"] > 0 if diag["not_reviewed_count"] is not None else None,
        "commitment_judgments[].status; blocks[].commitments",
        f"not_reviewed_count={diag['not_reviewed_count']}")
    add("R3.block_status_differs_from_commitment_aggregate",
        diag["block_commitment_disagreement"],
        "status; commitment_judgments[].status (recomputed aggregate)",
        f"recomputed={diag['commitment_aggregate_recomputed']!r}; "
        f"status_explained_by={diag['status_explained_by']}")
    add("R3.commitment_batch_conflict",
        diag["commitment_batch_conflict"], "capability_check.batches[].target_commitment_ids",
        f"conflicting_commitment_ids={diag['conflicting_commitment_ids']}")
    return rows


def _r4_trace(rec: dict[str, Any], diag: dict[str, Any]) -> list[dict[str, Any]]:
    gaps = rec["core_gap_checks"]
    accepted = [g for g in gaps if g.get("validation_status") == "accepted"]
    rejected = [g for g in gaps if g.get("validation_status") not in (None, "accepted")]
    rows = [
        _trace("R4", "core_gap_checks_present", "core_gap_checks", "triggered" if gaps else "not_triggered",
               "diagnostic_only", f"gap_check_count={len(gaps)}; accepted={len(accepted)}; other={len(rejected)}"),
        _trace("R4", "gap_linked_to_implemented_commitment", "core_gap_checks; commitment_judgments",
               "triggered" if diag["gap_on_implemented_count"] else "not_triggered",
               "diagnostic_only", f"gap_on_implemented_count={diag['gap_on_implemented_count']}"),
        _trace("R4", "unlinked_gap_checks", "core_gap_checks.commitment_id",
               "triggered" if diag["unlinked_gap_count"] else "not_triggered",
               "diagnostic_only", f"unlinked_gap_count={diag['unlinked_gap_count']}"),
        _trace("R4", "gap_text_fields_not_treated_as_confirmed", "core_gap_checks; unresolved; unconfirmed_details",
               "recorded", "diagnostic_only",
               "gap text, accepted status, unresolved and unconfirmed details are never used as coverage evidence"),
        _trace("R4", "unresolved_and_unconfirmed_recorded", "unresolved; unconfirmed_details",
               "recorded", "diagnostic_only",
               f"unresolved={diag['unresolved_count']}; unconfirmed_details={diag['unconfirmed_detail_count']}"),
    ]
    return rows


def adjudicate_block(rec: dict[str, Any]) -> dict[str, Any]:
    diag = compute_diagnostics(rec)
    label, quality_flags = evidence_quality(diag)
    original_known = rec["status"]["known"]
    original = rec["status"]["value"] if original_known else None
    candidates = authority_candidates(rec)
    eligible = [item for item in candidates if item["eligible"]]

    trace: list[dict[str, Any]] = []
    trace.extend(_r1_trace(candidates))
    conflict, r2_rows = _r2_trace(eligible)
    trace.extend(r2_rows)

    rule_id = "R5"
    decision = "KEEP"
    adjudicated = original if original_known else rec["status"]["raw"]
    override = None
    reason = ""
    evidence_sources = ["block_mappings[].status"]
    adjudicable = original_known

    if not original_known:
        reason = "original_status_missing_or_unrecognized_unadjudicable"
        trace.append(_trace("R5", "original_status_recognized", "status", "triggered", "KEEP",
                            f"raw status={rec['status']['raw']!r}; unadjudicable"))
    elif conflict:
        rule_id = "R2"
        decision = "ABSTAIN"
        adjudicated = ABSTAIN_STATUS
        reason = "conflicting_authoritative_block_verdicts"
        evidence_sources = [item["candidate"] for item in eligible]
        trace.append(_trace("R2", "decision", ",".join(evidence_sources), "triggered", "ABSTAIN", reason))
    elif eligible:
        value = eligible[0]["value"]
        evidence_sources = [eligible[0]["candidate"]]
        if value == original:
            rule_id, decision, reason = "R1", "KEEP", "authoritative_block_verdict_equals_original"
        elif value in BLOCK_STATUSES:
            rule_id, decision, reason = "R1", "OVERRIDE", "independent_block_verdict_differs_from_original"
            adjudicated = value
            override = {"field": eligible[0]["candidate"], "original_value": original,
                        "new_value": value, "rule_id": "R1"}
        elif value == NOT_APPLICABLE:
            rule_id, decision, reason = "R1", "NOT_APPLICABLE", "authoritative_block_marked_not_applicable"
            adjudicated = NOT_APPLICABLE
            override = {"field": eligible[0]["candidate"], "original_value": original,
                        "new_value": value, "rule_id": "R1"}
        else:
            rule_id, decision, reason = "R5", "KEEP", "authoritative_value_unrecognized_kept_original"
        trace.append(_trace("R1", "apply_single_eligible_verdict", evidence_sources[0],
                            "triggered", decision, reason))
    else:
        reason = "no_eligible_independent_block_verdict"
        trace.append(_trace("R1", "apply_single_eligible_verdict", "(none)", "not_triggered", "none",
                            "no candidate passed the authority criteria"))
        trace.append(_trace("R5", "keep_original", "status", "triggered", "KEEP", reason))

    trace.extend(_r3_trace(rec, diag, original))
    trace.extend(_r4_trace(rec, diag))

    unresolved = []
    for name in ("block_commitment_disagreement", "block_execution_disagreement",
                 "block_semantic_disagreement", "commitment_batch_conflict", "gap_commitment_conflict"):
        if diag.get(name) is True:
            unresolved.append(name)
    unresolved.extend(diag["other_conflicts"])

    result = {
        "paper_id": rec["paper_id"],
        "source_file": rec["source_file"],
        "block_id": rec["block_id"],
        "block_name": rec["name"],
        "original_status": original if original_known else rec["status"]["raw"],
        "original_status_raw": rec["status"]["raw"],
        "adjudicated_status": adjudicated,
        "decision": decision,
        "rule_id": rule_id,
        "reason": reason,
        "adjudicable": adjudicable,
        "override": override,
        "evidence_sources": evidence_sources,
        "eligible_authoritative_candidates": [item["candidate"] for item in eligible],
        "rejected_authoritative_candidates": [
            {"candidate": item["candidate"], "reason": item["reason"]} for item in candidates if not item["eligible"]],
        "unresolved_conflicts": unresolved,
        "evidence_quality_label": label,
        "evidence_quality_flags": quality_flags,
        "field_snapshot": {
            "status": rec["status"]["raw"],
            "model_status": rec["model_status"]["raw"],
            "model_label": rec["model_label"],
            "semantic_status": rec["semantic_status"],
            "execution_status": rec["execution_status"],
            "capability_validation_status": rec["capability_validation_status"],
        },
        "source_pointer": f"{rec['source_file']}#block_mappings[block_id={rec['block_id']}]",
        "diagnostics": diag,
        "missing_field_list": diag["missing_field_list"],
        "empty_field_list": list(rec["empty_field_list"]),
        "unknown_value_list": list(rec["unknown_value_list"]),
        "adjudicator_version": ADJUDICATOR_VERSION,
    }
    return {"result": result, "trace": trace}


def adjudicate_all(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adjudicate every normalized block. Nothing is dropped: an unmatched block is still returned."""
    return [adjudicate_block(rec) for rec in records]
