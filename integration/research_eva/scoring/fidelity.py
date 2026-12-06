"""Deterministic fidelity score blending the mean and minimum published V5 block scores.

The original module's block values are consumed as-is.  Nothing is re-judged,
re-mapped from black/half/white, or replaced by zero.
"""
from __future__ import annotations
from .constants import FIDELITY_ADAPTER_VERSION, STATUS_FAILED, STATUS_PROVISIONAL, STATUS_SCORED, STATUS_UNSCORABLE
from .util import finite_number, round1

CRITICAL_MISSING_BLOCK_FACTOR = 0.5
SUPPORTED_POLICY_PREFIX = "2026-11-05.equal-weight-absence-share.v5"


def _block_blockers(block: dict, index: int, mapping_ids: set[str] | None, allow_pending: bool = False,
                    allow_unconfirmed_white: bool = False) -> list[str]:
    block_id = block.get("block_id")
    label = block_id or f"Block {index + 1}"
    blockers = []
    if not block_id:
        blockers.append(f"{label} is missing block_id")
    if block.get("review_required") is True and not (allow_pending or allow_unconfirmed_white):
        blockers.append(f"{label} is marked review_required")
    if block.get("level") is None and not allow_unconfirmed_white:
        blockers.append(f"{label} has no final grade")
    gate = block.get("white_fact_gate")
    if isinstance(gate, dict) and gate and gate.get("confirmed") is not True and not (allow_pending or allow_unconfirmed_white):
        blockers.append(f"{label} white-grade factual gate is unconfirmed ({gate.get('status') or 'status missing'})")
    if mapping_ids is not None and block_id and block_id not in mapping_ids:
        blockers.append(f"{label} has no corresponding block verification record")
    return blockers


def score_fidelity(binding: dict) -> dict:
    raw = binding.get("raw") or {}
    meta = raw.get("run_metadata") or {}
    scoring = meta.get("fidelity_scoring") or {}
    scoring_blocks = scoring.get("blocks")
    policy = scoring.get("policy_version")
    execution = meta.get("execution_summary") or {}
    run_status = binding.get("run_status")
    full_blocks = raw.get("blocks")

    result = {
        "module": "fidelity",
        "adapter_version": FIDELITY_ADAPTER_VERSION,
        "source": {"run_id": binding.get("run_id"), "status": run_status,
                   "policy_version": policy, "paper_sha256": binding.get("paper_sha256")},
        "status": STATUS_UNSCORABLE,
        "score": None, "display": None, "candidate_score": None, "candidate_display": None,
        "reasons": [], "warnings": [], "blocks": [], "coverage": {},
        "execution": {
            "run_complete": execution.get("run_complete"),
            "validity_status": execution.get("validity_status"),
            "required_tasks": execution.get("required_tasks"),
            "completed_tasks": execution.get("completed_tasks"),
        },
    }
    if binding.get("load_error"):
        result["reasons"].append("Source fidelity artifacts unreadable: " + str(binding["load_error"]))
        return result
    if run_status in {"failed", "interrupted"}:
        result["reasons"].append("Source fidelity run did not finish successfully")
        return result
    if not isinstance(policy, str) or not policy.startswith(SUPPORTED_POLICY_PREFIX):
        result["reasons"].append(f"Unsupported fidelity scoring policy: {policy or 'Not recorded'}; only V5 equal-weight-absence-share is supported")
        return result
    if not isinstance(full_blocks, list) or not full_blocks:
        result["reasons"].append("Source lacks the authoritative complete block list; scoring records alone do not establish completeness")
        return result
    if not isinstance(scoring_blocks, list) or not scoring_blocks:
        result["reasons"].append("Source has no block scoring records")
        return result

    full_ids = []
    for item in full_blocks:
        if not isinstance(item, dict) or not item.get("block_id"):
            result["status"] = STATUS_FAILED
            result["reasons"].append("Authoritative block list contains non-object entries or missing block_id values")
            return result
        full_ids.append(str(item["block_id"]))
    if len(set(full_ids)) != len(full_ids):
        result["status"] = STATUS_FAILED
        result["reasons"].append("Authoritative block list has duplicate block_id values; silent merging is forbidden")
        return result

    scored = {}
    for item in scoring_blocks:
        if not isinstance(item, dict) or not item.get("block_id"):
            result["status"] = STATUS_FAILED
            result["reasons"].append("Block scoring records contain non-object entries or missing block_id values")
            return result
        bid = str(item["block_id"])
        if bid in scored:
            result["status"] = STATUS_FAILED
            result["reasons"].append(f"Duplicate block scoring record: {bid}")
            return result
        scored[bid] = item
    extra_scored = sorted(set(scored) - set(full_ids))
    if extra_scored:
        result["status"] = STATUS_FAILED
        result["reasons"].append("Scoring records include blocks outside the authoritative list: " + ", ".join(extra_scored))
        return result

    mappings = raw.get("block_mappings")
    mapping_ids = None
    if isinstance(mappings, list):
        mapping_ids = []
        for item in mappings:
            if not isinstance(item, dict) or not item.get("block_id"):
                result["status"] = STATUS_FAILED
                result["reasons"].append("Block verification mappings contain non-object entries or missing block_id values")
                return result
            mapping_ids.append(str(item["block_id"]))
        if len(set(mapping_ids)) != len(mapping_ids):
            result["status"] = STATUS_FAILED
            result["reasons"].append("Block verification mappings have duplicate block_id values")
            return result
        extra_mapped = sorted(set(mapping_ids) - set(full_ids))
        if extra_mapped:
            result["status"] = STATUS_FAILED
            result["reasons"].append("Verification mappings include blocks outside the authoritative list: " + ", ".join(extra_mapped))
            return result
    else:
        mapping_ids = None

    blockers: list[str] = []
    values: list[float] = []
    missing_values = []
    missing_scored = [bid for bid in full_ids if bid not in scored]
    missing_mapped = [bid for bid in full_ids if mapping_ids is not None and bid not in mapping_ids]
    if missing_scored:
        blockers.append("Authoritative blocks missing scoring records: " + ", ".join(missing_scored))
    if mapping_ids is None:
        blockers.append("Source did not publish block verification mappings; scoring completeness cannot be checked")
    elif missing_mapped:
        blockers.append("Missing block verification mappings: " + ", ".join(missing_mapped))

    pending_audit = []
    white_gate_review = []
    complete = (execution.get("run_complete") is True and execution.get("validity_status") in {None, "valid"} and execution.get("completed_tasks") == execution.get("required_tasks"))
    for index, full in enumerate(full_blocks):
        bid = str(full["block_id"])
        item = scored.get(bid)
        adjusted = finite_number(item.get("adjusted_score")) if item else None
        missing = (item or {}).get("critical_missing") or []
        if not isinstance(missing, list):
            result["status"] = STATUS_FAILED
            result["reasons"].append(f"{bid} critical_missing must be a list")
            return result
        factor = CRITICAL_MISSING_BLOCK_FACTOR if missing else 1.0
        effective = None if adjusted is None else adjusted * factor
        if item is None:
            missing_values.append(bid)
        elif adjusted is None:
            missing_values.append(bid)
        elif not 0 <= adjusted <= 1:
            result["status"] = STATUS_FAILED
            result["reasons"].append(f"{bid} adjusted_score is outside 0-1: {adjusted}")
            return result
        else:
            values.append(effective)
        review_hint = ""
        if item is not None:
            gate = item.get("white_fact_gate") or {}
            allow_pending = bool(complete and item.get("level") is not None and gate.get("status") == "pending_review" and gate.get("accepted_absence_check_ids") and gate.get("confirmed") is None)
            allow_unconfirmed_white = bool(complete and adjusted is not None and isinstance(gate, dict) and gate.get("status") == "no_confirmed_absence_or_conflict" and gate.get("confirmed") is False)
            if allow_pending:
                pending_audit.append(bid)
                review_hint = "White-grade semantics await independent audit (pending_review). Completed commitment scores are included; human review is recommended."
            elif allow_unconfirmed_white:
                white_gate_review.append(bid)
                review_hint = "White-grade gate awaits human review: no confirmed absence or conflict. The original conservative score is included; inspect this block's code."
            blockers.extend(_block_blockers(item, index, set(mapping_ids) if mapping_ids is not None else None, allow_pending, allow_unconfirmed_white))
        result["blocks"].append({
            "block_id": bid,
            "block_name": (item or {}).get("block_name") or full.get("name"),
            "adjusted_score": adjusted, "effective_score": effective,
            "critical_missing": missing, "critical_missing_factor": factor,
            "raw_score": finite_number((item or {}).get("raw_score")),
            "level": (item or {}).get("level"),
            "status": (item or {}).get("status"),
            "review_required": (item or {}).get("review_required"),
            "white_fact_gate": (item or {}).get("white_fact_gate"),
            "review_hint": review_hint,
            "conflicts": (item or {}).get("conflicts") or [],
            "reasons": (item or {}).get("reasons") or [],
            "scoring_present": item is not None,
            "mapping_present": mapping_ids is not None and bid in mapping_ids,
        })

    if execution.get("run_complete") is not True:
        blockers.append("Source run incomplete (run_complete is not true)")
    if execution.get("validity_status") not in {None, "valid"}:
        blockers.append(f"Source run validity status: {execution.get('validity_status')}")
    required, completed = execution.get("required_tasks"), execution.get("completed_tasks")
    if required != completed:
        blockers.append(f"Required verification tasks incomplete: {completed}/{required}")

    total = len(full_ids)
    mean_score = 100.0 * sum(values) / total if len(values) == total else None
    minimum = min(values) if len(values) == total else None
    min_score = 100.0 * minimum if minimum is not None else None
    penalized = [b["block_id"] for b in result["blocks"] if b["critical_missing"]]
    if penalized:
        result["warnings"].append("Blocks with missing core commitments discounted by 0.5: " + ", ".join(penalized))
    result["coverage"] = {"critical_missing_block_ids": penalized, "block_total": total, "block_with_value": len(values),
                          "aggregation": "block_mean_min_blend_with_critical_missing_penalty",
                          "block_mean_score": mean_score, "block_min_score": min_score,
                          "min_block_ids": [b["block_id"] for b in result["blocks"]
                                            if minimum is not None and b["effective_score"] == minimum],
                          "block_missing_value": len(missing_values),
                          "missing_block_ids": missing_values,
                          "missing_scoring_ids": missing_scored,
                          "missing_mapping_ids": missing_mapped,
                          "pending_white_audit_block_ids": pending_audit,
                          "white_gate_review_block_ids": white_gate_review,
                          "conflict_block_ids": [b["block_id"] for b in result["blocks"] if b["conflicts"]]}
    if mean_score is not None and min_score is not None:
        value = 0.5 * mean_score + 0.5 * min_score
        result["candidate_score"] = value
        result["candidate_display"] = round1(value)
    else:
        result["reasons"].append("Some authoritative blocks lack adjusted_score; no weakest-block aggregation candidate is calculated")
        result["candidate_score"] = None
        result["candidate_display"] = None

    if pending_audit:
        result["warnings"].append("Blocks awaiting independent white-grade semantic audit: " + ", ".join(pending_audit) + (". Valid block scores are aggregated with 50% weight each on the mean and minimum to emphasize weak blocks. Numerical scores do not replace original grades or conflict judgments." if not blockers and result["candidate_score"] is not None else ". Numerical scores do not replace original grades or conflict judgments."))
    if white_gate_review:
        result["warnings"].append("Blocks with white-grade gates awaiting human review: " + ", ".join(white_gate_review) + " (no_confirmed_absence_or_conflict). Conservative candidate scores are included in formal fidelity scoring; inspect the block details manually.")
    conflicts = result["coverage"]["conflict_block_ids"]
    if conflicts:
        result["warnings"].append("The original module confirmed conflicts (" + ", ".join(map(str, conflicts)) +
                                  "); original numerical scores are retained rather than zeroed. Original grades and conflict judgments remain authoritative.")

    if result["candidate_score"] is None:
        result["status"] = STATUS_UNSCORABLE
        result["reasons"] = list(result["reasons"]) + blockers
        return result
    if blockers:
        result["status"] = STATUS_PROVISIONAL
        result["reasons"] = blockers + ["Weakest-block aggregation is provisional; no formal fidelity score is published"]
        return result
    result["status"] = STATUS_SCORED
    result["score"] = result["candidate_score"]
    result["display"] = result["candidate_display"]
    result["reasons"].append("Aggregate valid block scores with 50% weight each on the mean and minimum to emphasize weak blocks. Numerical scores do not replace original grades or conflict judgments.")
    return result
