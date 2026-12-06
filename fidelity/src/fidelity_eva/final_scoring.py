"""Publish V5 aggregation after review, without changing review-time decisions."""
from __future__ import annotations

from typing import Any

from fidelity_eva.scoring_v5 import POLICY_VERSION, _conflicts, _plain, _white_fact_gate, rescore_result, score_level


LEVEL_STATUS = {"black": "implemented", "half": "partially_implemented",
                "white": "not_found", None: "insufficient_evidence"}


def apply_v5_scoring(result: Any) -> dict[str, Any]:
    """Refresh the authoritative final grade; retain every original small judgment.

    Old blocks lacking function bindings are unscored unless a saved conflict
    forces white. The superseded majority and whole-block model label are unused.
    Malformed bindings on otherwise current blocks still fail validation.
    """
    # Repository indexes, prompts and old score copies are not scoring facts.
    # Avoid cloning a potentially large repository snapshot at every publish.
    data = _plain({"paper_system": {"functions": result.paper_system.functions},
                   "blocks": result.blocks, "block_mappings": result.block_mappings,
                   "function_mappings": result.function_mappings,
                   "run_metadata": {"source_evidence_packets": result.run_metadata.get("source_evidence_packets", [])}})
    unsupported = {b["block_id"] for b in data["blocks"]
                   if not b.get("commitments") or any(not c.get("function_id") for c in b["commitments"])}
    scoring_input = {**data,
                     "blocks": [b for b in data["blocks"] if b["block_id"] not in unsupported],
                     "block_mappings": [m for m in data["block_mappings"] if m["block_id"] not in unsupported]}
    scoring = rescore_result(scoring_input)
    by_id = {b["block_id"]: b for b in scoring["blocks"]}
    mappings = {m["block_id"]: m for m in data["block_mappings"]}
    for block in data["blocks"]:
        if block["block_id"] in unsupported:
            mapping = mappings.get(block["block_id"], {})
            conflicts = _conflicts(data, mapping, set(block.get("function_ids", [])))
            level, reasons = score_level(None, conflicts)
            level, reasons, gate = _white_fact_gate(level, reasons, [], conflicts, mapping, None)
            by_id[block["block_id"]] = {
                "block_id": block["block_id"], "block_name": block.get("name", ""),
                "score": None, "raw_score": None, "adjusted_score": None, "level": level,
                "details": [], "conflicts": conflicts,
                "binding_issue": "missing_commitment_function_bindings",
                "reasons": [*reasons, "Function-to-paper-capability bindings are missing; cannot calculate the V5 score. No fallback to legacy scoring."],
                **({"unscored_reason": "missing_commitment_function_bindings", "review_required": True}
                   if level is None else gate),
            }
    scoring["blocks"] = [by_id[b["block_id"]] for b in data["blocks"]]
    # Compute everything before mutating the result, so invalid inputs cannot
    # leave a partially updated mix of old and new grades.
    for mapping in result.block_mappings:
        score = by_id[mapping.block_id]
        mapping.fidelity_score = score
        mapping.status = LEVEL_STATUS[score["level"]]
    result.run_metadata["fidelity_scoring"] = scoring
    return scoring


def v5_capability_summary(result: Any, *, unfinished_block_ids=(),
                          run_admissible: bool | None = None) -> dict[str, Any]:
    """Adapt final V5 grades to existing summary consumers, without re-gating them.

    A white grade with uncertainty is distinct from a confirmed negative fact.
    Legacy source/call certification remains available for review and reports,
    but cannot override an already published V5 aggregate.
    """
    scoring = result.run_metadata["fidelity_scoring"]
    blocks = scoring["blocks"]
    ids = {level: [b["block_id"] for b in blocks if b["level"] == level]
           for level in ("black", "half", "white", None)}
    unfinished = set(unfinished_block_ids)
    unresolved = [b["block_id"] for b in blocks
                  if b["level"] in (None, "half") or b["block_id"] in unfinished]
    confirmed = [b for b in blocks if b["level"] == "white"
                 and b.get("white_fact_gate", {}).get("confirmed") is True]
    gaps = [{"block_id": b["block_id"], "name": b["block_name"],
             "gap": "; ".join(b["reasons"]), "capability_loss": "V5 white",
             "kind": "contradiction" if b["conflicts"] else "absence",
             "paper_evidence_id": "", "code_locations": []} for b in confirmed]
    states = {"implemented": "found", "partially_implemented": "partial",
              "not_found": "missing", "insufficient_evidence": "unconfirmed", "not_reviewed": "unconfirmed"}
    functions = {state: [] for state in ("found", "partial", "missing", "unconfirmed")}
    counts = {}
    for block in blocks:
        count = dict.fromkeys((*functions, "not_connected"), 0)
        for detail in block["details"]:
            state = states[detail["status"]]
            functions[state].append(detail["function_id"])
            count[state] += 1
        counts[block["block_id"]] = count
    scored_ids = {d["function_id"] for b in blocks for d in b["details"] if d["included"]}
    unreviewed = [f.function_id for f in result.paper_system.functions if f.function_id not in scored_ids]
    summary = {
        "status": ("major_gap_present" if ids["white"] else "insufficient_evidence" if unresolved
                   else "no_confirmed_major_gap" if blocks else "not_reviewed"),
        "policy_version": POLICY_VERSION,
        "level_counts": {str(level) if level else "unscored": len(values) for level, values in ids.items()},
        "block_levels": {b["block_id"]: b["level"] for b in blocks},
        "has_confirmed_major_gap": bool(confirmed), "confirmed_gap_count": len(gaps),
        "confirmed_gap_block_ids": [b["block_id"] for b in confirmed], "gaps": gaps,
        "white_block_ids": ids["white"],
        "pending_white_block_ids": [b["block_id"] for b in blocks
                                    if b["level"] == "white" and b not in confirmed],
        "reviewed_block_ids": [b["block_id"] for b in blocks if b["level"] is not None],
        "unresolved_block_ids": unresolved, "unreviewed_function_ids": unreviewed,
        "presence_granularity": "function", "function_counts_by_block": counts,
        "function_counts_basis": "saved_commitment_status_without_revalidation",
        "found_function_ids": list(dict.fromkeys(functions["found"])),
        "partially_found_function_ids": list(dict.fromkeys(functions["partial"])),
        "not_found_function_ids": list(dict.fromkeys(functions["missing"])),
        "unconfirmed_function_ids": list(dict.fromkeys(functions["unconfirmed"])),
        "not_connected_function_ids": [],
    }
    if run_admissible is not None:
        summary.update(admissible=bool(run_admissible), provisional=not run_admissible)
    return summary
