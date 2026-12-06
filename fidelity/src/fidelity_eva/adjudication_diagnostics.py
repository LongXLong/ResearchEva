"""Per-block diagnostics for final block adjudication.

Every value here is computed from the normalized record. A quantity whose source
is absent is ``None`` (unknown), never ``0`` or ``False``. Diagnostics describe
conflicts and evidence gaps; they never change a block's status by themselves.
"""
from __future__ import annotations

from typing import Any

from fidelity_eva.adjudication_normalizer import COMMITMENT_STATUSES, EMPTY, MISSING, NULL

#: Provenance of block-level fields as read from the source code (see schema_audit.md).
FIELD_PROVENANCE: dict[str, dict[str, str]] = {
    "status": {
        "source": "system_ir.BlockMapping.status; set by commitment aggregation and later batch/connection stages",
        "independent_of_commitments": "no",
    },
    "model_status": {
        "source": "commitment_batches.merge_batch_mappings sets model_status=status (commitment_batches.py:427); "
                  "system_review.py:3157 also assigns the aggregate",
        "independent_of_commitments": "no",
    },
    "model_label": {
        "source": "system_review.py:3125 keeps the reply's raw block label; merge_batch_mappings never sets it",
        "independent_of_commitments": "only when the block has no commitments",
    },
    "semantic_status": {
        "source": "system_ir.BlockMapping.semantic_status, aggregated from behavior checks (system_fidelity.aggregate_semantic_status)",
        "independent_of_commitments": "not a commitment aggregate, but enum consistent/inconsistent is a different dimension",
    },
    "execution_status": {
        "source": "execution completion of the review (budget/batch execution)",
        "independent_of_commitments": "n/a: completion, not a verdict",
    },
    "capability_check.validation_status": {
        "source": "evidence-contract status accepted/pending (commitment_batches.py:454)",
        "independent_of_commitments": "n/a: evidence validation, not a verdict",
    },
    "rationale": {
        "source": "joined commitment statuses (commitment_batches.py:442)",
        "independent_of_commitments": "no",
    },
}


def recompute_commitment_aggregate(statuses: list[str], function_presence: bool) -> str:
    """Re-implementation of system_review.aggregate_commitment_status (L2413-2461).

    Tests compare this with the original function so the two cannot drift apart.
    It is used only to detect whether a recorded block status matches its
    commitments; it never produces a final status by itself.
    """
    if not statuses:
        return "insufficient_evidence"
    if function_presence:
        if statuses.count("not_reviewed"):
            return "insufficient_evidence"
        if statuses.count("implemented") * 2 > len(statuses):
            return "implemented"
    if all(item == "implemented" for item in statuses):
        return "implemented"
    if "partially_implemented" in statuses:
        return "partially_implemented"
    if "not_found" in statuses and "implemented" in statuses:
        return "partially_implemented"
    if all(item == "not_found" for item in statuses):
        return "not_found"
    return "insufficient_evidence"


def _judgment_status(judgment: dict[str, Any]) -> str | None:
    status = judgment["status"]
    return status["value"] if status["state"] != MISSING and status["value"] is not None else None


def _count(values: list[Any], target: Any) -> int:
    return sum(1 for value in values if value == target)


def _gap_missing(state: str) -> bool:
    return state in (MISSING, NULL, EMPTY)


def compute_diagnostics(rec: dict[str, Any]) -> dict[str, Any]:
    judgments = rec["commitment_judgments"]
    declared = rec["declared_commitments"]
    declared_ids = [item["commitment_id"] for item in declared]
    judged_ids = [item["commitment_id"] for item in judgments]
    statuses = [_judgment_status(item) for item in judgments]
    status_value = rec["status"]["value"] if rec["status"]["known"] else None
    gaps = rec["core_gap_checks"]
    batches = rec["batches"]

    declared_known = bool(rec["definition_present"])
    missing_judgments = len(set(declared_ids) - set(judged_ids)) if declared_known else None
    unknown_status_count = sum(1 for status in statuses if status not in COMMITMENT_STATUSES)

    diagnostics: dict[str, Any] = {
        "source_completion": rec.get("source_completion"),
        "source_run_complete": rec.get("source_run_complete"),
        "commitment_count": len(declared) if declared_known else None,
        "judgment_count": len(judgments),
        "implemented_count": _count(statuses, "implemented"),
        "partially_implemented_count": _count(statuses, "partially_implemented"),
        "not_found_count": _count(statuses, "not_found"),
        "insufficient_evidence_count": _count(statuses, "insufficient_evidence"),
        "not_reviewed_count": (_count(statuses, "not_reviewed") + missing_judgments)
        if missing_judgments is not None else None,
        "missing_judgment_count": missing_judgments,
        "unknown_status_count": unknown_status_count,
    }

    membership: dict[str, list[dict[str, Any]]] = {}
    for batch in batches or []:
        for commitment_id in batch.get("target_commitment_ids") or []:
            membership.setdefault(commitment_id, []).append(batch)
    duplicated = [cid for cid, items in membership.items() if len(items) > 1]
    conflicting = sorted({cid for cid, items in membership.items()
                          if len({str(b.get("execution_status")) for b in items}) > 1})
    nonfinal_batches = [b for b in batches or [] if b.get("execution_status") != "completed"]
    diagnostics.update({
        "batch_count": len(batches) if batches is not None else None,
        "batch_verdicts_recorded": False,
        "batch_sources": [b.get("batch_id") for b in batches] if batches is not None else None,
        "duplicated_commitment_count": len(duplicated) if batches is not None else None,
        "duplicated_commitment_ids": sorted(duplicated) if batches is not None else None,
        "batch_conflict_count": len(conflicting) if batches is not None else None,
        "conflicting_commitment_ids": conflicting if batches is not None else None,
        "nonfinal_batch_count": len(nonfinal_batches) if batches is not None else None,
    })

    declared_set = set(declared_ids) | set(judged_ids)
    linked = [g for g in gaps if g.get("commitment_id") in declared_set]
    judgment_by_id = {item["commitment_id"]: item for item in judgments}
    gap_on_implemented = [g for g in linked if g["commitment_id"] in judgment_by_id
                          and _judgment_status(judgment_by_id[g["commitment_id"]]) == "implemented"]
    diagnostics.update({
        "code_reference_count": (len(rec["code_locations"]) + len(rec["entry_points"])),
        "code_quote_count": sum(len(item["code_quotes"]) for item in judgments),
        "execution_evidence_count": sum(
            1 for item in judgments
            if item["function_text"] not in (None, "") or item["call_text"] not in (None, "")),
        "gap_check_count": len(gaps),
        "linked_gap_count": len(linked),
        "unlinked_gap_count": len(gaps) - len(linked),
        "missing_expected_behavior_count": sum(1 for g in gaps if _gap_missing(g["expected_behavior_state"])),
        "missing_observed_behavior_count": sum(1 for g in gaps if _gap_missing(g["observed_behavior_state"])),
        "missing_reviewed_scope_count": sum(1 for g in gaps if g["reviewed_scope_state"] in (MISSING, NULL)),
        "unresolved_count": len(rec["unresolved"]),
        "unconfirmed_detail_count": len(rec["unconfirmed_details"]),
    })

    gap_field_missing = {}
    for gap in gaps:
        for key in ("expected_behavior", "observed_behavior", "reviewed_scope"):
            if _gap_missing(gap.get(f"{key}_state", MISSING)):
                gap_field_missing[key] = gap_field_missing.get(key, 0) + 1
    diagnostics["missing_field_list"] = list(rec["missing_field_list"]) + [
        f"core_gap_checks[].{key}:{count}" for key, count in sorted(gap_field_missing.items())]

    if declared_known and judgments and all(s in COMMITMENT_STATUSES for s in statuses):
        recomputed = recompute_commitment_aggregate(statuses, function_presence=bool(declared) and all(
            item["function_id"] for item in declared))
    else:
        recomputed = None
    if recomputed is None or status_value is None:
        block_commitment_disagreement = None
    else:
        block_commitment_disagreement = recomputed != status_value
    diagnostics["commitment_aggregate_recomputed"] = recomputed
    if declared_known and judgments and all(s in COMMITMENT_STATUSES for s in statuses) and status_value:
        non_presence = recompute_commitment_aggregate(statuses, function_presence=False)
        if status_value == recomputed:
            explained_by = "aggregate_presence_rule"
        elif status_value == non_presence:
            explained_by = "aggregate_non_presence_branch"
        else:
            explained_by = "not_reproducible_by_aggregate"
        diagnostics["status_explained_by"] = explained_by
    else:
        diagnostics["status_explained_by"] = None

    execution_status = rec["execution_status"]
    if execution_status is None and rec["execution_status_state"] in (MISSING, NULL):
        block_execution_disagreement = None
    elif status_value is None or status_value == "insufficient_evidence":
        block_execution_disagreement = False
    else:
        block_execution_disagreement = execution_status != "completed" or len(nonfinal_batches) > 0

    semantic = rec["semantic_status"]
    if semantic in (None, "", "not_reviewed", "insufficient_evidence") or status_value is None:
        block_semantic_disagreement = None
    elif semantic == "inconsistent":
        block_semantic_disagreement = status_value == "implemented"
    elif semantic == "consistent":
        block_semantic_disagreement = status_value == "not_found"
    else:
        block_semantic_disagreement = None

    commitment_batch_conflict = None if batches is None else len(conflicting) > 0

    other: list[str] = []
    if status_value is not None and rec["model_status"]["known"] and rec["model_status"]["value"] != status_value:
        other.append("status_differs_from_model_status")
    validation = rec["capability_validation_status"]
    if status_value == "implemented" and validation != "accepted":
        other.append("implemented_without_accepted_capability_validation")
    if nonfinal_batches:
        other.append("non_final_batch_execution")
    if unknown_status_count:
        other.append("unknown_commitment_status_kept_verbatim")

    diagnostics.update({
        "block_commitment_disagreement": block_commitment_disagreement,
        "block_execution_disagreement": block_execution_disagreement,
        "block_semantic_disagreement": block_semantic_disagreement,
        "commitment_batch_conflict": commitment_batch_conflict,
        "gap_commitment_conflict": (len(gap_on_implemented) > 0) if gaps is not None else None,
        "gap_on_implemented_count": len(gap_on_implemented),
        "other_conflicts": other,
    })
    return diagnostics


def evidence_quality(diag: dict[str, Any]) -> tuple[str, dict[str, bool]]:
    conflict_flags = [diag.get("block_commitment_disagreement"), diag.get("block_execution_disagreement"),
                      diag.get("block_semantic_disagreement"), diag.get("commitment_batch_conflict"),
                      diag.get("gap_commitment_conflict")]
    flags = {
        "conflicted": any(flag is True for flag in conflict_flags) or bool(diag.get("other_conflicts")),
        "unlinked": diag.get("unlinked_gap_count", 0) > 0 or (
            diag.get("code_reference_count", 0) == 0 and diag.get("code_quote_count", 0) == 0),
        "incomplete": bool(diag.get("missing_field_list")) or diag.get("source_run_complete") is False or any(
            (diag.get(key) or 0) > 0 for key in (
                "missing_expected_behavior_count", "missing_observed_behavior_count",
                "missing_reviewed_scope_count", "missing_judgment_count", "unknown_status_count"))
            or diag.get("batch_count") is None,
    }
    active = [name for name, value in flags.items() if value]
    if not active:
        label = "consistent"
    elif len(active) == 1:
        label = active[0]
    else:
        label = "mixed"
    return label, flags
