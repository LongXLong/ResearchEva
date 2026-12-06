"""Publish main capability gaps only with their submitted source evidence."""
from __future__ import annotations

import hashlib
import math
import threading
from typing import Any

from fidelity_eva.system_behavior import behavior_review_scope
from fidelity_eva.system_ir import REVIEW_MATERIAL_ROLES, COMMITMENT_EVIDENCE_CONTRACT_VERSION
from fidelity_eva.repository_scope import is_test_path
from fidelity_eva.system_review import (
    _validate_capability_check, _validate_commitment_execution, _validate_core_gaps,
    build_call_graph, call_graph_repository_signature,
)


#: The run's static call graph, so a positive verdict is re-checked against the
#: index's own call relations rather than only the reply's role labels.
_CALL_GRAPH_LOCAL = threading.local()


def bind_summary_call_graph(repository: Any) -> None:
    signature = call_graph_repository_signature(repository)
    if getattr(_CALL_GRAPH_LOCAL, "signature", None) != signature:
        _CALL_GRAPH_LOCAL.repository = repository
        _CALL_GRAPH_LOCAL.signature = signature
        _CALL_GRAPH_LOCAL.graph = build_call_graph(repository)


def summary_call_graph(result: Any = None) -> dict[str, Any] | None:
    """Return the graph only when this repository actually has call relations."""
    bind_summary_call_graph(getattr(result, "repository", None))
    graph = getattr(_CALL_GRAPH_LOCAL, "graph", None)
    if isinstance(graph, dict) and (graph.get("relation_count") or graph.get("entry_roots")):
        return graph
    return None


def _paper_ids(result: Any, block: Any) -> set[str]:
    identifiers = set(block.evidence_ids)
    identifiers.update(ref for commitment in block.commitments for ref in commitment.evidence_ids)
    identifiers.update(ref for function in result.paper_system.functions if function.function_id in block.function_ids
                       for ref in function.evidence_ids)
    return identifiers & {e.evidence_id for e in result.paper_system.evidence}


def _packet_records(result: Any, block_id: str):
    evidence = {e.evidence_id: e for e in result.repository.evidence}
    components = {item.component_id: item for item in result.repository.components}
    for packet in result.run_metadata.get("source_evidence_packets", []):
        if (packet.get("subject_type") != "paper_block" or packet.get("subject_id") != block_id
                or packet.get("execution_status") != "completed"):
            continue
        rows = [row for row in packet.get("offered", [])
               if row.get("source_role", "source") in REVIEW_MATERIAL_ROLES and row.get("source") and row.get("component_id")
               and _component_matches_row(result, row)
               and (source := evidence.get(row.get("code_evidence_id"))) is not None
               and source.directly_observed and source.source_hash
               and source.source_hash == row.get("source_hash")]
        # Old packets may omit ownership/kind metadata. The repository's own
        # component record supplies it; omission cannot admit third-party code.
        yield packet, [{**row, "kind": components[row["component_id"]].kind,
                        "vendored_root": components[row["component_id"]].vendored_root}
                       for row in rows]


def _offered_packets(result: Any, block_id: str):
    for _packet, rows in _packet_records(result, block_id):
        yield rows


def _component_matches_row(result: Any, row: dict[str, Any]) -> bool:
    component = next((item for item in result.repository.components if item.component_id == row.get("component_id")), None)
    return bool(component and component.path.replace("\\", "/") == row.get("path", "").replace("\\", "/")
                and component.symbol == row.get("symbol", "") and component.source_role == row.get("source_role", "source")
                and not component.vendored_root and not is_test_path(component.path))


def _commitment_packets(result: Any, mapping: Any, commitment_id: str):
    """Each certificate must fit one packet offered for its own review target.

    Routing bindings only restrict provenance; they do not establish semantic
    support. Never concatenate independently reviewed source packets here.
    """
    batched = mapping.capability_check.get("aggregation") == "commitment_batches"
    batches = [batch for batch in mapping.capability_check.get("batches", [])
               if isinstance(batch, dict) and commitment_id in batch.get("target_commitment_ids", [])]
    batch = batches[-1] if batches else {}
    if batched and (not batch or batch.get("execution_status") != "completed"
                    or commitment_id not in batch.get("returned_commitment_ids", [])):
        return
    batch_id = batch.get("batch_id") if batched else None
    for packet, rows in _packet_records(result, mapping.block_id):
        targets = packet.get("target_commitment_ids")
        if (targets is not None and commitment_id not in targets
                or batched and (not batch_id or packet.get("review_batch_id") != batch_id
                                or targets is None or commitment_id not in targets)):
            continue
        owned = []
        for row in rows:
            if batched and not _component_matches_row(result, row):
                continue
            bindings = row.get("evidence_bindings", [])
            if bindings and not any(binding.get("block_id") == mapping.block_id
                                    and binding.get("commitment_id") == commitment_id
                                    and binding.get("component_id") == row["component_id"]
                                    for binding in bindings if isinstance(binding, dict)):
                continue
            digest = row.get("packet_sha256")
            if digest is not None and digest != hashlib.sha256(row["source"].encode("utf-8")).hexdigest():
                continue
            owned.append(row)
        yield owned


def confirmed_commitment_capability(result: Any, mapping: Any, commitment_id: str) -> bool:
    """Revalidate one positive judgment against the source it actually saw."""
    batched = mapping.capability_check.get("aggregation") == "commitment_batches"
    if mapping.execution_status != "completed" and not batched:
        return False
    block = next((block for block in result.blocks if block.block_id == mapping.block_id), None)
    if block is None:
        return False
    commitments = [item for item in block.commitments if item.commitment_id == commitment_id]
    judgments = [item for item in mapping.commitment_judgments if item.commitment_id == commitment_id]
    if len(commitments) != 1 or len(judgments) != 1 or judgments[0].status != "implemented":
        return False
    own_paper_ids = set(commitments[0].evidence_ids) & _paper_ids(result, block)
    if not own_paper_ids or (not commitments[0].function_id and
                            (not mapping.entry_points or not mapping.code_locations)):
        return False
    certificate = judgments[0].execution_evidence
    owned_batch_id = certificate.get("review_batch_id")
    batches = [batch for batch in mapping.capability_check.get("batches", []) if isinstance(batch, dict)
               and commitment_id in batch.get("target_commitment_ids", [])]
    if batched and (not owned_batch_id or not batches or batches[-1].get("batch_id") != owned_batch_id):
        return False
    cited_ids = {reference.get("evidence_id") for reference in certificate.get("code_references", [])
                 if isinstance(reference, dict)}
    if not ({certificate.get("paper_evidence_id")} | cited_ids) <= set(mapping.evidence_ids):
        return False
    if owned_batch_id and not any(batch.get("batch_id") == owned_batch_id
                                 and commitment_id in batch.get("returned_commitment_ids", [])
                                 for batch in mapping.capability_check.get("batches", []) if isinstance(batch, dict)):
        return False
    for rows in _commitment_packets(result, mapping, commitment_id):
        checked = _validate_commitment_execution(
            certificate, rows, own_paper_ids,
            require_function_presence=bool(commitments[0].function_id),
            call_graph=summary_call_graph(result),
        )
        if checked["validation_status"] != "accepted":
            continue
        if commitments[0].function_id:
            # The child's submitted definition and call certify presence.
            # Parent display locations add no behavioral requirement and may
            # be incomplete when another batch failed.
            return True
        # Parent-level location strings cannot replace an entry/location from
        # this certificate's own actually offered source.
        locations = {row.get("locator", "") for row in rows if row["code_evidence_id"] in mapping.evidence_ids}
        if (any(value.split(" (", 1)[0] in locations for value in mapping.entry_points)
                and any(value.split(" (", 1)[0] in locations for value in mapping.code_locations)):
            return True
    return False


def is_function_presence_mapping(mapping: Any, *, block: Any = None) -> bool:
    if block is not None and (not block.commitments or not all(item.function_id for item in block.commitments)):
        return False
    return bool(mapping) and (mapping.capability_check.get("aggregation") == "function_presence" or (
        mapping.capability_check.get("aggregation") == "commitment_batches"
        and mapping.evidence_contract_version == COMMITMENT_EVIDENCE_CONTRACT_VERSION))


def block_share_is_confirmed(found: int, total: int) -> bool:
    """Is a block's function-bound capability established by this coverage?

    A strict majority of the block's source-certified functions carries it. This
    is the rule `aggregate_commitment_status` applies as well; the two must agree
    or a block can read as implemented to the verdict and as unresolved to the
    summary, which is how a recorded gap once disappeared from the report.
    """
    if total < 1:
        return False
    return found * 2 > total


def function_presence_coverage(result: Any, mapping: Any) -> dict[str, Any]:
    """Count only independently certified positives over all supplied units."""
    block = next((item for item in result.blocks if mapping and item.block_id == mapping.block_id), None)
    identifiers = [item.commitment_id for item in block.commitments] if block else []
    unique = len(set(identifiers)) == len(identifiers)
    found = sum(confirmed_commitment_capability(result, mapping, identifier) for identifier in identifiers) if unique else 0
    return {"found": found, "total": len(identifiers),
            "majority_confirmed": bool(identifiers) and unique and
            all(item.function_id for item in block.commitments)
            and block_share_is_confirmed(found, len(identifiers))}


def confirmed_block_capability(result: Any, mapping: Any) -> bool:
    """Require a positive contract supported by a packet for this block."""
    check = mapping.capability_check
    block = next((block for block in result.blocks if block.block_id == mapping.block_id), None)
    if is_function_presence_mapping(mapping, block=block):
        # Block presence is a strict majority of source-certified functions.
        # Unknown or negative siblings retain their own conclusions, and
        # execution completion remains the execution tracker's responsibility.
        return function_presence_coverage(result, mapping)["majority_confirmed"]
    if (mapping.execution_status != "completed" or mapping.status != "implemented"
            or not mapping.entry_points or not mapping.code_locations):
        return False
    if block is None:
        return False
    if is_function_presence_mapping(mapping):
        # Older archived presence certificates without function IDs still
        # require every commitment, while retaining their no-handoff policy.
        identifiers = [item.commitment_id for item in block.commitments]
        return bool(identifiers) and len(set(identifiers)) == len(identifiers) and all(
            confirmed_commitment_capability(result, mapping, identifier) for identifier in identifiers)
    if check.get("aggregation") == "commitment_batches":
        if check.get("connection_status") not in {"not_required", "checked"}:
            return False
        from fidelity_eva.batch_connections import batch_connection_obligations
        required_ids = {relation.relation_id for relation, _source, _target, affected in batch_connection_obligations(result)
                        if mapping.block_id in affected}
        if required_ids and (check.get("connection_status") != "checked" or not required_ids <= {
                connection.get("relation_id") for connection in check.get("connection_checks", [])}):
            return False
        if check.get("connection_status") == "checked" and (
                not check.get("connection_checks") or not all(
                    confirmed_batch_connection(result, connection) for connection in check["connection_checks"])):
            return False
        identifiers = [item.commitment_id for item in block.commitments]
        return bool(identifiers) and len(set(identifiers)) == len(identifiers) and all(
            confirmed_commitment_capability(result, mapping, identifier) for identifier in identifiers)
    if check.get("validation_status") != "accepted":
        return False
    for rows in _offered_packets(result, mapping.block_id):
        checked, refs = _validate_capability_check(
            {"capability_check": check}, rows, _paper_ids(result, block),
            call_graph=summary_call_graph(result),
        )
        if checked["validation_status"] == "accepted" and set(refs) <= set(mapping.evidence_ids):
            return True
    return False


def confirmed_batch_connection(result: Any, check: dict[str, Any]) -> bool:
    """Recheck a flow result against its exact independently offered boundary."""
    flow = check.get("flow_mapping", {})
    if (check.get("status") != "checked" or not isinstance(flow, dict)
            or flow.get("status") != "consistent" or flow.get("execution_status") != "completed"):
        return False
    relation = next((item for item in result.paper_system.relations
                     if item.relation_id == check.get("relation_id")), None)
    if relation is None or not relation.required or flow.get("relation_id") != relation.relation_id:
        return False
    from fidelity_eva.models import to_plain
    if check.get("paper_relation") != to_plain(relation):
        return False
    paper = {item.evidence_id: item for item in result.paper_system.evidence}
    if not any(identifier in paper and paper[identifier].quote for identifier in relation.evidence_ids):
        return False
    sides = []
    for prefix, function_id in (("source", relation.source_function_id), ("target", relation.target_function_id)):
        function = next((item for item in result.paper_system.functions if item.function_id == function_id), None)
        block = next((item for item in result.blocks if item.block_id == check.get(f"{prefix}_block_id")), None)
        mapping = next((item for item in result.block_mappings if block and item.block_id == block.block_id), None)
        if function is None or block is None or function_id not in block.function_ids or mapping is None:
            return False
        owners = [item for item in block.commitments if set(item.evidence_ids) & set(function.evidence_ids)]
        if len(owners) != 1 or check.get(f"{prefix}_commitment_ids") != [owners[0].commitment_id]:
            return False
        owner = owners[0].commitment_id
        if not confirmed_commitment_capability(result, mapping, owner):
            return False
        judgment = next(item for item in mapping.commitment_judgments if item.commitment_id == owner)
        if check.get(f"{prefix}_batch_ids") != [judgment.execution_evidence.get("review_batch_id")]:
            return False
        sides.append({ref.get("component_id") for ref in judgment.execution_evidence.get("code_references", [])
                      if isinstance(ref, dict)})
    cited = set(flow.get("evidence_ids", []))
    relation_ids = {item.relation_id for item in result.repository.relations}
    if not set(flow.get("code_relation_ids", [])) <= relation_ids:
        return False
    evidence = {item.evidence_id: item for item in result.repository.evidence}
    signature = check.get("input_signature")
    for packet in result.run_metadata.get("source_evidence_packets", []):
        if (packet.get("subject_type") != "paper_relation" or packet.get("subject_id") != relation.relation_id
                or packet.get("execution_status") != "completed" or not signature
                or packet.get("batch_connection_signature") != signature):
            continue
        rows = [row for row in packet.get("offered", [])
                if row.get("source_role", "source") in REVIEW_MATERIAL_ROLES and row.get("source")
                and _component_matches_row(result, row)
                and (observed := evidence.get(row.get("code_evidence_id"))) is not None
                and observed.directly_observed and observed.source_hash
                and observed.source_hash == row.get("source_hash")
                and row.get("packet_sha256") == hashlib.sha256(row["source"].encode("utf-8")).hexdigest()]
        offered_components = {row.get("component_id") for row in rows}
        if (cited & {row.get("code_evidence_id") for row in rows}
                and all(side & offered_components for side in sides)):
            return True
    return False


def confirmed_block_gaps(result: Any, mapping: Any) -> list[dict[str, Any]]:
    """Recheck archived certificates against the packets for the same block.

    This validates evidence provenance and admission, not semantic truth or
    repository-wide absence. Legacy status/prose alone is not a certificate.
    """
    batched = mapping.capability_check.get("aggregation") == "commitment_batches"
    function_presence = mapping.evidence_contract_version == COMMITMENT_EVIDENCE_CONTRACT_VERSION
    # A block establishes once most of its functions are confirmed, so it can
    # read as implemented while still carrying a confirmed gap. Returning early
    # on that status would discard the gap entirely: measured on paper_test, a
    # commitment whose missing function had its own accepted certificate
    # reached neither the summary nor the report, and the run read as an
    # unqualified pass.
    carries_own_gaps = bool(mapping.core_gap_checks)
    if not batched and (mapping.execution_status != "completed"
                        or not function_presence and mapping.status not in {"partially_implemented", "not_found"}
                        and not carries_own_gaps):
        return []
    block = next((block for block in result.blocks if block.block_id == mapping.block_id), None)
    if block is None:
        return []
    paper_ids = _paper_ids(result, block)
    confirmed = []
    for check in mapping.core_gap_checks:
        if (not isinstance(check, dict) or check.get("validation_status") != "accepted"
                or check.get("gap") not in mapping.missing_stages):
            continue
        refs = check.get("code_references", [])
        refs = refs if isinstance(refs, list) else []
        cited_ids = {ref.get("evidence_id") for ref in refs
                     if isinstance(ref, dict) and isinstance(ref.get("evidence_id"), str)}
        paper_id = check.get("paper_evidence_id")
        if not isinstance(paper_id, str) or not ({paper_id} | cited_ids) <= set(mapping.evidence_ids):
            continue
        commitment_id = check.get("commitment_id")
        # A batch aggregate has no independently reviewed block-wide packet.
        # Only a certificate owned by a current commitment can survive an
        # unrelated sibling's failure or aggregate status.
        if batched and not commitment_id:
            continue
        packets = (_commitment_packets(result, mapping, commitment_id) if commitment_id
                   else _offered_packets(result, mapping.block_id))
        own_paper_ids = paper_ids
        status = mapping.status
        if commitment_id:
            commitments = [item for item in block.commitments if item.commitment_id == commitment_id]
            judgments = [item for item in mapping.commitment_judgments if item.commitment_id == commitment_id]
            if len(commitments) != 1 or len(judgments) != 1:
                continue
            commitment, judgment = commitments[0], judgments[0]
            if (judgment.status not in {"partially_implemented", "not_found"}
                    or check.get("check_id") not in judgment.core_gap_check_ids or not judgment.gap_impact):
                continue
            if batched:
                batches = [batch for batch in mapping.capability_check.get("batches", [])
                           if isinstance(batch, dict) and commitment_id in batch.get("target_commitment_ids", [])]
                if not batches or check not in batches[-1].get("core_gap_checks", []):
                    continue
            # The parser falls back to the block's paper ids when the commitment
            # carries none, so the summary has to fall back the same way. Using
            # the commitment's own ids unconditionally made re-validation here
            # refuse a certificate the parser had accepted, and the absence was
            # then dropped from the summary and the report.
            own_paper_ids = (set(commitment.evidence_ids) & paper_ids) or paper_ids
            status = judgment.status
        for rows in packets:
            checked, accepted, _refs = _validate_core_gaps(
                {"status": status, "core_gap_checks": [check]}, [check["gap"]], rows, own_paper_ids,
                function_presence=function_presence and bool(commitment_id and commitment.function_id),
            )
            if accepted:
                cited = {(ref["component_id"], ref["evidence_id"]) for ref in check["code_references"]}
                for validated in checked:
                    validated["code_locations"] = list(dict.fromkeys(
                        row["locator"] for row in rows if row.get("locator")
                        and (row["component_id"], row["code_evidence_id"]) in cited))
                confirmed.extend(checked)
                break
    return confirmed


def major_capability_summary(result: Any, *, unfinished_block_ids=(),
                             run_admissible: bool | None = None) -> dict[str, Any]:
    """Keep certified main gaps separate from counts and execution completion."""
    if "fidelity_scoring" in result.run_metadata:
        from fidelity_eva.final_scoring import v5_capability_summary
        return v5_capability_summary(result, unfinished_block_ids=unfinished_block_ids,
                                     run_admissible=run_admissible)
    bind_summary_call_graph(getattr(result, "repository", None))
    applicable = [f.function_id for f in result.paper_system.functions if behavior_review_scope(f)[0] != "excluded"]
    mappings = {m.block_id: m for m in result.block_mappings}
    unfinished = set(unfinished_block_ids)
    gaps, reviewed, unresolved, majority_blocks, function_gaps = [], [], [], [], []
    for block in result.blocks:
        mapping = mappings.get(block.block_id)
        batched = mapping is not None and mapping.capability_check.get("aggregation") == "commitment_batches"
        incomplete = block.block_id in unfinished or mapping is not None and mapping.execution_status != "completed"
        checks = confirmed_block_gaps(result, mapping) if mapping and (not incomplete or batched) else []
        presence = is_function_presence_mapping(mapping, block=block)
        positive = mapping is not None and (presence or block.block_id not in unfinished) and confirmed_block_capability(result, mapping)
        if presence and positive:
            majority_blocks.append(block.block_id)
        if checks or positive:
            reviewed.append(block.block_id)
        if (incomplete and not (presence and positive)) or not (checks or positive):
            unresolved.append(block.block_id)
        for check in checks:
            target = function_gaps if presence and positive else gaps
            target.append({"block_id": block.block_id, "name": block.name, "gap": check["gap"],
                         "capability_loss": check["capability_loss"], "kind": check["kind"],
                         **({"commitment_id": check.get("commitment_id", "")} if presence and positive else {}),
                         "paper_evidence_id": check["paper_evidence_id"], "code_locations": check["code_locations"]})
    covered = {ref for block in result.blocks if block.block_id in reviewed and block.block_id not in unresolved
               for ref in block.function_ids}
    function_states = {name: [] for name in ("found", "partial", "missing", "unconfirmed")}
    not_connected, block_counts = [], {}
    function_blocks = [block for block in result.blocks if any(item.function_id for item in block.commitments)]
    for block in function_blocks:
        covered.difference_update(block.function_ids)
        mapping = mappings.get(block.block_id)
        judgments = {item.commitment_id: item for item in mapping.commitment_judgments} if mapping else {}
        checks = confirmed_block_gaps(result, mapping) if mapping else []
        gap_ids = {check.get("commitment_id") for check in checks}
        counts = {name: 0 for name in ("found", "missing", "not_connected", "partial", "unconfirmed")}
        for item in block.commitments:
            if not item.function_id:
                continue
            judgment = judgments.get(item.commitment_id)
            state = "unconfirmed"
            if mapping and confirmed_commitment_capability(result, mapping, item.commitment_id):
                state = "found"
            elif judgment and item.commitment_id in gap_ids:
                state = "partial" if judgment.status == "partially_implemented" else "missing"
            function_states[state].append(item.function_id)
            disconnected = state == "partial" and any(check.get("commitment_id") == item.commitment_id
                                                       and check.get("kind") == "omission"
                                                       and check.get("impact") == "function_not_called" for check in checks)
            counts["not_connected" if disconnected else state] += 1
            if disconnected:
                not_connected.append(item.function_id)
            if state != "unconfirmed":
                covered.add(item.function_id)
        block_counts[block.block_id] = counts
    unreviewed = [identifier for identifier in applicable if identifier not in covered]
    majority_function_ids = {identifier for block in result.blocks if block.block_id in majority_blocks
                             for identifier in block.function_ids}
    uncovered = [identifier for identifier in unreviewed if identifier not in majority_function_ids]
    status = ("major_gap_present" if gaps else "insufficient_evidence" if unresolved or uncovered else
              "no_confirmed_major_gap" if result.blocks else "not_reviewed")
    summary = {"status": status, "has_confirmed_major_gap": bool(gaps), "confirmed_gap_count": len(gaps),
            "confirmed_gap_block_ids": list(dict.fromkeys(gap["block_id"] for gap in gaps)), "gaps": gaps,
            "reviewed_block_ids": reviewed, "unresolved_block_ids": unresolved,
            "unreviewed_function_ids": unreviewed}
    if majority_blocks:
        summary["majority_confirmed_block_ids"] = majority_blocks
        summary["function_gaps"] = function_gaps
        summary["confirmed_function_gap_count"] = len(function_gaps)
        summary["tolerated_unconfirmed_function_ids"] = [identifier for identifier in unreviewed
                                                         if identifier in majority_function_ids]
    if function_blocks:
        summary.update(presence_granularity="function",
                       found_function_ids=list(dict.fromkeys(function_states["found"])),
                       partially_found_function_ids=list(dict.fromkeys(function_states["partial"])),
                       not_found_function_ids=list(dict.fromkeys(function_states["missing"])),
                       not_connected_function_ids=list(dict.fromkeys(not_connected)),
                       function_counts_by_block=block_counts,
                       unconfirmed_function_ids=list(dict.fromkeys(function_states["unconfirmed"])))
    # A verdict is only as usable as the run that produced it. The status used to
    # be published with no link to whether the run finished or stayed valid, so a
    # reader took `major_gap_present` at face value: measured on a batch of 43
    # runs, 14 ended incomplete and all 14 still carried a status, several with
    # more than twenty confirmed gaps. This marks those without changing a count.
    if run_admissible is not None:
        summary["admissible"] = bool(run_admissible)
        summary["provisional"] = not run_admissible
    return summary
