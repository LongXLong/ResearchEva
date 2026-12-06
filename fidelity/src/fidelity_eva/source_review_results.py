"""Reduce task findings without combining independent source packets."""
from __future__ import annotations

import re
from copy import copy, deepcopy
from typing import Any
from hashlib import sha256

from fidelity_eva.commitment_batches import merge_batch_mappings, _execution_status
from fidelity_eva.system_review import (
    _validate_commitment_execution,
    _absence_credential_row,
    _absence_quote,
    _absent_capability_statement,
)
from fidelity_eva.capability_summary import confirmed_block_gaps


def _positive_in_own_packet(ctx, block, mapping, judgment):
    if (mapping.execution_status != "completed" and mapping.capability_check.get("aggregation") != "commitment_batches"
            or judgment.status != "implemented"):
        return False
    commitment = next((item for item in block.commitments
                       if item.commitment_id == judgment.commitment_id), None)
    certificate = judgment.execution_evidence
    if commitment is None or certificate.get("validation_status") != "accepted":
        return False
    if getattr(commitment, "function_id", "") and not (certificate.get("function") and certificate.get("call")):
        return False
    batch_id = certificate.get("review_batch_id") or mapping.capability_check.get("batch_id")
    if not batch_id:
        return False
    # A current source read with a different hash invalidates an old finding.
    observed = {row[0].component_id: row[1].source_hash for row in ctx.block_inputs.get(block.block_id, (None, None, None, []))[3]}
    for packet in ctx.service.source_packet_records():
        if (packet.get("review_batch_id") != batch_id
                or judgment.commitment_id not in packet.get("target_commitment_ids", [])
                or packet.get("execution_status") != "completed"):
            continue
        rows = [row for row in packet.get("offered", [])
                if (not row.get("packet_sha256") or row["packet_sha256"] == sha256(row["source"].encode()).hexdigest())
                and (not row.get("evidence_bindings") or any(
                    item.get("block_id") == block.block_id
                    and item.get("commitment_id") == judgment.commitment_id
                    and item.get("component_id") == row["component_id"]
                    for item in row["evidence_bindings"]))]
        cited = {item.get("component_id") for item in certificate.get("code_references", [])}
        if any(row["component_id"] in cited and row["component_id"] in observed
               and row.get("source_hash") != observed[row["component_id"]] for row in rows):
            continue
        if _validate_commitment_execution(
            certificate, rows, set(commitment.evidence_ids),
            require_function_presence=bool(commitment.function_id),
            call_graph=getattr(ctx.service, "call_graph", lambda: None)(),
        )["validation_status"] == "accepted":
            return True
    return False


def select_standing_verdicts(
    candidates: list[tuple[int, str, Any, Any]],
) -> dict[str, tuple[Any, Any]]:
    """The verdict that stands for each capability across review rounds.

    ``candidates`` holds ``(round_index, commitment_id, mapping, judgment)`` for
    every judgment a packet actually established -- a positive proved inside
    its own packet, or a gap with a confirmed check. A packet that established
    nothing is absent, which is the whole point: `insufficient_evidence` and
    `not_reviewed` say what a packet contained, not what the capability is.

    Among the judgments that were established, the later round wins, because it
    read evidence the earlier one did not. That direction is required, not
    optional: on paper_test the first round sees live-looking code for a
    capability whose entry-side call was deleted, and only the corroboration
    round sees the break -- a rule that protected the earlier positive would
    make every such gap undetectable.

    What this rules out is the loss that made the phase net negative: three
    confirmed capabilities became ``not_reviewed`` when their follow-up round
    was refused for budget and returned no judgment at all. A round that
    establishes a gap by mistake is now caught where the gap is decided, by the
    deterministic symbol binding and entry-reachability checks in the review,
    not by refusing every later finding here.
    """
    chosen: dict[str, tuple[int, Any, Any]] = {}
    for round_index, commitment_id, mapping, judgment in candidates:
        best = chosen.get(commitment_id)
        if best is None or round_index >= best[0]:
            chosen[commitment_id] = (round_index, mapping, judgment)
    return {owner: (mapping, judgment)
            for owner, (_round, mapping, judgment) in chosen.items()}


def merge_source_task_results(ctx, block, mappings, *, previous=None):
    """One valid definition/call packet may establish its small function.

    All physical tasks retain their completion states. A later inconclusive
    packet does not erase an independently validated positive; the selected
    certificate remains bound to its original packet, never to a union.
    """
    mappings = list(mappings)
    merged = merge_batch_mappings(block, mappings, previous=previous)
    packet_result = copy(ctx.result)
    packet_result.run_metadata = {**getattr(ctx.result, "run_metadata", {}), "source_evidence_packets": ctx.service.source_packet_records()}
    ordered = [*([previous] if previous else []), *mappings]
    candidates: list[tuple[int, str, Any, Any]] = []
    for round_index, mapping in enumerate(ordered):
        own = mapping if mapping.capability_check.get("aggregation") == "commitment_batches" else (
            merge_batch_mappings(block, [mapping]))
        valid_gaps = {check.get("commitment_id") for check in confirmed_block_gaps(packet_result, own)} if own.core_gap_checks else set()
        for judgment in mapping.commitment_judgments:
            if _positive_in_own_packet(ctx, block, mapping, judgment):
                candidates.append((round_index, judgment.commitment_id, mapping, judgment))
            elif judgment.status in {"partially_implemented", "not_found"} and judgment.commitment_id in valid_gaps:
                candidates.append((round_index, judgment.commitment_id, mapping, judgment))
    winners = select_standing_verdicts(candidates)
    current = {item.commitment_id: item for item in merged.commitment_judgments}
    for owner, (mapping, judgment) in winners.items():
        if current.get(owner) == judgment:
            continue
        selected = deepcopy(mapping)
        selected.commitment_judgments = [deepcopy(judgment)]
        batch_id = judgment.execution_evidence.get("review_batch_id") or mapping.capability_check.get("batch_id")
        archive = next((record for record in reversed(mapping.capability_check.get("batches", []))
                        if owner in record.get("returned_commitment_ids", [])
                        and (record.get("batch_id") == batch_id if batch_id else any(
                            check.get("check_id") in judgment.core_gap_check_ids
                            for check in record.get("core_gap_checks", [])))), {})
        if archive:
            for name in ("entry_points", "code_locations", "inputs", "outputs", "evidence_ids", "reference_repair"):
                setattr(selected, name, deepcopy(archive.get(name, getattr(selected, name))))
        selected.capability_check = {**deepcopy(archive.get("capability_check", selected.capability_check)),
            "batch_id": batch_id or archive.get("batch_id"),
            "target_commitment_ids": [owner]}
        selected.execution_status = "completed"
        selected.core_gap_checks = [deepcopy(check) for check in mapping.core_gap_checks
                                    if check.get("commitment_id") == owner] if judgment.status != "implemented" else []
        merged = merge_batch_mappings(block, [selected], previous=merged)
    required = {record["batch_id"]: record for record in ctx.batch_review_records
                if record.get("block_id") == block.block_id and record.get("phase") == "initial"}
    if required:
        tasks = {task.subject_id: task for task in ctx.service.execution_tracker.tasks
                 if task.subject_type == "paper_commitment_batch" and task.subject_id in required}
        merged.execution_status = _execution_status([tasks[identifier].execution_status
                                                    if identifier in tasks else "not_scheduled" for identifier in required])
        merged.capability_check["commitment_execution_statuses"] = {
            item.commitment_id: _execution_status([tasks[identifier].execution_status
                if identifier in tasks else "not_scheduled" for identifier, record in required.items()
                if item.commitment_id in record["target_commitment_ids"]]) for item in block.commitments}
    merged.capability_check["selected_source_task_ids"] = {
        item.commitment_id: item.execution_evidence.get("review_batch_id", "")
        for item in merged.commitment_judgments if item.status == "implemented"}
    merged = _settle_absent_capabilities(ctx, block, merged)
    return merged


def _candidate_rows(entries: Any) -> list[dict[str, Any]]:
    """Normalize the block's candidate entries into the packing row shape.

    The block input keeps ``(component, source, evidence)`` tuples, while the
    absence helpers read the dict rows the packing step builds. Converting here
    keeps both callers on one row shape instead of teaching each helper two.
    """
    rows: list[dict[str, Any]] = []
    for entry in entries or []:
        if isinstance(entry, dict):
            rows.append(entry)
            continue
        if not isinstance(entry, (tuple, list)) or len(entry) < 3:
            continue
        component, source, evidence = entry[0], entry[1], entry[2]
        rows.append({
            "component_id": getattr(component, "component_id", ""),
            "path": getattr(component, "path", ""),
            "symbol": getattr(component, "symbol", ""),
            "source_role": getattr(component, "source_role", "source"),
            "kind": getattr(component, "kind", "function"),
            "vendored_root": getattr(component, "vendored_root", ""),
            "locator": getattr(evidence, "locator", ""),
            "source_hash": getattr(source, "source_hash", ""),
            "truncated": getattr(source, "truncated", False),
            "source": getattr(source, "text", ""),
            "code_evidence_id": getattr(evidence, "evidence_id", ""),
            "start_line": getattr(source, "start_line", 0),
        })
    return rows


def _judged_by_a_review(judgment: Any) -> bool:
    """Did a review actually return a judgment for this commitment?

    An omitted commitment keeps the parser's ``not_reviewed`` record, and only
    a reply that answered carries an execution-evidence payload. Reading an
    unanswered commitment as "the repository lacks this" would turn every
    skipped question into an accusation, so absence requires an answer.
    """
    evidence = getattr(judgment, "execution_evidence", None) or {}
    return str(evidence.get("paper_evidence_id") or "").strip() != ""


def _settle_absent_capabilities(ctx: Any, block: Any, merged: Any) -> Any:
    """Settle a capability as absent when its own review searched and found nothing.

    The module's own rule is that a missing related function is a presence gap.
    The review states exactly that: on paper_test, responses reported that
    the explorer definition and its actual invocation or registration for PF013 remained unconfirmed, and the capability
    still ended as insufficient_evidence, because ``not_found`` demanded a
    repository-wide absence proof that a bounded search can never produce. The
    detected difference never reached the gap count, so a repository with its
    implementation deleted reported no gap at all.

    This pass settles those capabilities from the evidence the review already
    produced, under three limits: the review must actually have answered (a
    skipped question is not an accusation), the reply must name the *definition*
    as the open link (an unconfirmed call is not a missing function), and the
    certificate must rest on a readable owned source row that was searched. What
    it certifies is bounded: within the material this review was shown, no
    definition of the paper's function exists. It does not claim the function is
    absent from the universe of all code.
    """
    judgments = list(getattr(merged, "commitment_judgments", None) or [])
    commitments = {item.commitment_id: item for item in (getattr(block, "commitments", None) or [])}
    if not judgments or not commitments:
        return merged
    block_input = ctx.block_inputs.get(block.block_id)
    entries = block_input[3] if isinstance(block_input, (tuple, list)) and len(block_input) > 3 else None
    rows = _candidate_rows(entries)
    if not rows:
        return merged
    known_evidence = set(getattr(merged, "evidence_ids", None) or [])
    functions = getattr(getattr(ctx.result, "paper_system", None), "functions", None)
    settled = 0
    for judgment in judgments:
        if judgment.status != "insufficient_evidence" or not _judged_by_a_review(judgment):
            continue
        commitment = commitments.get(judgment.commitment_id)
        if commitment is None or not str(getattr(commitment, "function_id", "") or ""):
            continue
        if not _reports_missing_definition(judgment):
            continue
        # The paper anchor has to travel with the block, or the summary's own
        # provenance check refuses the certificate it just accepted.
        anchor = next((eid for eid in (getattr(commitment, "evidence_ids", None) or [])
                       if eid in known_evidence), "")
        if not anchor:
            continue
        row = _absence_credential_row(commitment, functions, rows)
        if row is None or row.get("code_evidence_id") not in known_evidence:
            continue
        check = _absent_capability_check(block, commitment, row, anchor)
        if check is None:
            continue
        merged.core_gap_checks.append(check)
        merged.missing_stages.append(check["gap"])
        judgment.status = "not_found"
        judgment.gap_impact = check["capability_loss"][:240]
        judgment.core_gap_check_ids = [check["check_id"]]
        # Only insufficient_evidence fills unresolved; a settled absence names its
        # gap instead, and leaving the open link behind would read as unresolved.
        judgment.unresolved = ""
        if merged.capability_check.get("aggregation") == "commitment_batches":
            # A batched summary re-reads each certificate out of the batch that
            # owns the commitment, so the check has to be recorded there too.
            batches = [batch for batch in merged.capability_check.get("batches", [])
                       if isinstance(batch, dict)
                       and judgment.commitment_id in batch.get("target_commitment_ids", [])]
            if batches:
                batches[-1].setdefault("core_gap_checks", []).append(check)
        settled += 1
    if settled:
        merged.validation_notes = [*(getattr(merged, "validation_notes", None) or []),
                                   f"settled {settled} unconfirmed capabilit"
                                   f"{'y' if settled == 1 else 'ies'} as absent from the reviewed scope"]
    return merged


#: A reply naming the *definition* as the open link, in either language. An
#: unconfirmed call deliberately does not match: a defined function whose call
#: stayed unproven is not a missing function.
_MISSING_DEFINITION = re.compile(
    r"\u51fd\u6570\u5b9a\u4e49[^。；;]{0,24}(?:\u672a|\u6ca1\u6709|\u65e0\u6cd5|\u5c1a\u672a|\u4e0d\u80fd|\u4e0d\u5b58\u5728|\u7f3a\u5c11|\u7f3a\u5931)"
    r"|(?:\u672a|\u6ca1\u6709|\u65e0\u6cd5|\u5c1a\u672a|\u4e0d\u80fd|\u4e0d\u5b58\u5728|\u7f3a\u5c11|\u7f3a\u5931)[^。；;]{0,24}\u51fd\u6570\u5b9a\u4e49"
    r"|(?:no|not|never|cannot|can\s?not|can't|unable\s+to)\s+(?:\w+\s+){0,4}(?:definition|defined)"
    r"|definition[^.;]{0,24}(?:not|missing|absent|unavailable|never)",
    re.IGNORECASE,
)


def _reports_missing_definition(judgment: Any) -> bool:
    """Did the reply itself name the missing function definition?"""
    texts = [str(getattr(judgment, "unresolved", "") or "")]
    evidence = getattr(judgment, "execution_evidence", None) or {}
    if isinstance(evidence, dict):
        texts.extend(value for value in evidence.values() if isinstance(value, str))
    return any(_MISSING_DEFINITION.search(text) for text in texts if text)


def _absent_capability_check(
    block: Any, commitment: Any, row: dict[str, Any], anchor: str,
) -> dict[str, Any] | None:
    """The certificate for a capability no definition in scope implements.

    The cited row is the closest source the review actually searched, and the
    check says in its own words that this row does not implement the capability,
    so the certificate never claims the row is the implementation.
    """
    quote = _absence_quote(row)
    if not quote:
        return None
    gap = _absent_capability_statement(commitment, row)
    return {
        "check_id": f"GAP_{block.block_id}_{commitment.commitment_id}_ABSENT",
        "commitment_id": commitment.commitment_id,
        "gap": gap,
        "kind": "absence",
        "scope": "capability",
        "impact": "function_missing",
        "responsibility": "repository",
        "expected_behavior": str(getattr(commitment, "statement", "") or "")[:400],
        "observed_behavior": ("No function definition implementing this capability was found in the searched scope; "
                              "the cited source lines do not perform the capability.")[:400],
        "explanation": ("After searching all supplied candidate code, the block review "
                        "could not confirm the function definition named in the paper; "
                        "no visible symbol defines this capability within the review scope.")[:400],
        "capability_loss": str(getattr(commitment, "statement", "") or "")[:400],
        "paper_evidence_id": anchor,
        "code_references": [{
            "component_id": row.get("component_id", ""),
            "evidence_id": row.get("code_evidence_id", ""),
            "role": "responsible",
            "quote": quote,
        }],
        "validation_status": "accepted",
        "validation_reason": "",
        "open_questions": [],
        "settled_by": "absence_settlement",
    }
