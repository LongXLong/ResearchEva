"""Review required handoffs between independently certified commitment batches."""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import time

from fidelity_eva.capability_summary import confirmed_batch_connection, confirmed_commitment_capability
from fidelity_eva.execution_state import task_id
from fidelity_eva.models import to_plain
from fidelity_eva.review_scheduler import _review_tasks
from fidelity_eva.system_ir import FlowMapping, COMMITMENT_EVIDENCE_CONTRACT_VERSION
from fidelity_eva.system_review import aggregate_commitment_status
from fidelity_eva.system_behavior import behavior_review_scope


CONNECTION_KINDS = frozenset({"produces", "consumes", "reads", "writes", "routes_to", "calls", "depends_on"})
MAX_BOUNDARY_COMPONENTS = 8
CONNECTION_NOTE = "Required cross-batch connection remains unverified: "
CONNECTION_DETAIL = "Unconfirmed connection outside the block's certified commitment scope: "


def _endpoint(result, function_id):
    function = next((item for item in result.paper_system.functions if item.function_id == function_id), None)
    blocks = [item for item in result.blocks if function_id in item.function_ids]
    if function is None or len(blocks) != 1:
        return {"block_ids": [item.block_id for item in blocks], "reason": "function_block_correspondence_ambiguous"}
    block = blocks[0]
    mapping = next((item for item in result.block_mappings if item.block_id == block.block_id), None)
    owners = [item for item in block.commitments if set(item.evidence_ids) & set(function.evidence_ids)]
    # Frozen paper artifacts created before per-function commitments do not
    # carry this optional binding; their evidence-based owner fallback below
    # remains the compatibility path.
    function_owners = [item for item in block.commitments
                       if getattr(item, "function_id", "") == function_id]
    if function_owners:
        owners = function_owners
    base = {"block_ids": [block.block_id], "block": block, "mapping": mapping, "function": function}
    if mapping is None or mapping.capability_check.get("aggregation") != "commitment_batches":
        return {**base, "reason": "endpoint_has_no_commitment_batch"}
    if len(owners) != 1:
        return {**base, "reason": "commitment_correspondence_ambiguous"}
    owner = owners[0].commitment_id
    judgment = next((item for item in mapping.commitment_judgments if item.commitment_id == owner), None)
    records = [item for item in mapping.capability_check.get("batches", [])
               if owner in item.get("target_commitment_ids", [])]
    batch_id = records[-1].get("batch_id") if records else ""
    if judgment is None or not batch_id:
        return {**base, "reason": "commitment_batch_correspondence_missing"}
    component_ids = list(dict.fromkeys(ref["component_id"]
        for ref in judgment.execution_evidence.get("code_references", [])
        if isinstance(ref, dict) and ref.get("component_id")))
    return {**base, "owner": owner, "judgment": judgment, "batch_id": batch_id, "component_ids": component_ids}


def batch_connection_obligations(result):
    """Identify exact cross-batch edges; ambiguity stays open rather than guessed."""
    batched_blocks = {item.block_id for item in result.block_mappings
                      if item.capability_check.get("aggregation") == "commitment_batches"}
    obligations = []
    for relation in result.paper_system.relations:
        if (not relation.required or relation.kind not in CONNECTION_KINDS
                and not (relation.kind == "precedes" and (relation.data_object or relation.condition))):
            continue
        if any(behavior_review_scope(function)[0] == "excluded" for function in result.paper_system.functions
               if function.function_id in (relation.source_function_id, relation.target_function_id)):
            continue
        source = _endpoint(result, relation.source_function_id)
        target = _endpoint(result, relation.target_function_id)
        involved = list(dict.fromkeys(identifier for endpoint in (source, target)
                                      for identifier in endpoint["block_ids"] if identifier in batched_blocks))
        if not involved:
            continue
        if all(endpoint.get("mapping") is not None
               and endpoint["mapping"].evidence_contract_version == COMMITMENT_EVIDENCE_CONTRACT_VERSION
               for endpoint in (source, target)):
            # New function-presence reviews already verify a call for each
            # function. Cross-batch result handoffs cannot lower that finding.
            continue
        if (source.get("batch_id") and target.get("batch_id")
                and source["batch_id"] == target["batch_id"]):
            continue
        # A single jointly reviewed block needs no extra self-connection even
        # when a shared paper span cannot name its individual commitment owner.
        if source["block_ids"] == target["block_ids"] and len(source["block_ids"]) == 1:
            mapping = source.get("mapping") or target.get("mapping")
            current_by_owner = {}
            for row in mapping.capability_check.get("batches", []):
                for owner in row.get("target_commitment_ids", []):
                    current_by_owner[owner] = row.get("batch_id")
            current_batches = set(current_by_owner.values())
            if len(current_batches) == 1:
                continue
        # Presence of an independent capability does not require proving all
        # inter-module relations. Only an exactly owned, required handoff
        # within the original paper block can gate that block's aggregation.
        affected = (involved if source.get("owner") and target.get("owner")
                    and source["block_ids"] == target["block_ids"] else [])
        obligations.append((relation, source, target, affected))
    return obligations


def _boundary_material(ctx, source, target):
    """Bound endpoint bodies plus direct handoff/caller candidates to eight rows."""
    repository, retriever = ctx.result.repository, ctx.retriever
    sides = [list(source.get("component_ids", [])), list(target.get("component_ids", []))]
    endpoint_ids = set(identifier for side in sides for identifier in side)
    # Shared callers often contain the actual parameter/output handoff. Their
    # graph matches merely nominate source to inspect, never certify a link.
    caller_sides = defaultdict(set)
    for edge in repository.relations:
        if edge.resolution == "static_ambiguous":
            continue
        for index, side in enumerate(sides):
            if edge.target_component_id in side:
                caller_sides[edge.source_component_id].add(index)
    common_callers = sorted(identifier for identifier, matched in caller_sides.items() if len(matched) == 2)
    selected = []
    for position in range(max((len(side) for side in sides), default=0)):
        for side in sides:
            if position < len(side) and side[position] not in selected:
                selected.append(side[position])
    selected = list(dict.fromkeys([*selected[:4], *common_callers[:2], *selected[4:]]))[:MAX_BOUNDARY_COMPONENTS]
    # Include one intermediary when static edges explicitly nominate a two-hop
    # path. A broad graph traversal would recreate the oversized parent packet.
    bridges = []
    for edge in repository.relations:
        if edge.source_component_id in endpoint_ids and edge.target_component_id not in endpoint_ids:
            if any(other.source_component_id == edge.target_component_id and other.target_component_id in endpoint_ids
                   for other in repository.relations):
                bridges.append(edge.target_component_id)
    selected = list(dict.fromkeys([*selected, *bridges]))[:MAX_BOUNDARY_COMPONENTS]
    candidates = []
    for identifier in selected:
        component = retriever.component_by_id.get(identifier)
        if component is None:
            continue
        obtained = retriever.retrieve(identifier, 10_000)
        if obtained is not None:
            candidates.append((component, obtained[0], obtained[1]))
    material_ids = {row[0].component_id for row in candidates}
    edges = [edge for edge in repository.relations
             if edge.source_component_id in material_ids and edge.target_component_id in material_ids]
    evidence = {item.evidence_id: item for item in repository.evidence}
    edge_evidence = [evidence[identifier] for identifier in dict.fromkeys(
        reference for edge in edges for reference in edge.evidence_ids) if identifier in evidence]
    return candidates, edges, edge_evidence


class _ConnectionReviewer:
    def __init__(self, ctx):
        self.ctx = ctx

    def __getattr__(self, name):
        return getattr(self.ctx.service, name)

    def review(self, relation, functions, paper, candidates, edges, edge_evidence, flows, signature):
        context = getattr(self.ctx.service, "request_context", None)
        with (context(batch_connection_signature=signature,
                      input_token_limit=self.ctx.config.commitment_batch_input_tokens) if context else nullcontext()):
            return self.ctx.service.assess_system_flow(
                relation, functions, paper, candidates, edges, edge_evidence, flows)


def _input_signature(ctx, relation, source, target, material):
    payload = {"relation": relation,
               "endpoints": [{"batch_id": endpoint.get("batch_id"), "judgment": endpoint.get("judgment")}
                             for endpoint in (source, target)],
               "functions": ctx.result.paper_system.functions, "paper_evidence": ctx.result.paper_system.evidence,
               "flows": [flow for flow in ctx.result.paper_system.flows if relation.relation_id in flow.relation_ids],
               "material": [[list(row) for row in material[0]], material[1], material[2]],
               "input_token_limit": ctx.config.commitment_batch_input_tokens}
    return hashlib.sha256(json.dumps(to_plain(payload), ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def review_batch_connections(ctx) -> None:
    """Certify only real required handoffs, preserving all local judgments."""
    started = time.perf_counter()
    result, service = ctx.result, ctx.service
    if callable(getattr(service, "source_packet_records", None)):
        result.run_metadata["source_evidence_packets"] = service.source_packet_records()
    obligations = batch_connection_obligations(result)
    per_block = defaultdict(list)
    boundary_details = defaultdict(list)
    latest = {item["relation_id"]: item for item in ctx.batch_connection_records}
    execution = service.execution_tracker
    stage = "paper_batch_connection_review"
    for relation, source, target, affected in obligations:
        record = {"relation_id": relation.relation_id, "source_block_id": source["block_ids"][0] if len(source["block_ids"]) == 1 else "",
                  "target_block_id": target["block_ids"][0] if len(target["block_ids"]) == 1 else "",
                  "source_commitment_ids": [source["owner"]] if source.get("owner") else [],
                  "target_commitment_ids": [target["owner"]] if target.get("owner") else [],
                  "source_batch_ids": [source["batch_id"]] if source.get("batch_id") else [],
                  "target_batch_ids": [target["batch_id"]] if target.get("batch_id") else [],
                  "review_packet_subject_id": relation.relation_id, "affected_block_ids": affected,
                  "involved_block_ids": list(dict.fromkeys([*source["block_ids"], *target["block_ids"]])),
                  "paper_relation": to_plain(relation),
                  "status": "open", "flow_mapping": {}, "execution_status": "completed"}
        dependencies = [task_id("paper_commitment_batch_review", "paper_commitment_batch", endpoint["batch_id"])
                        for endpoint in (source, target) if endpoint.get("batch_id")]
        execution.plan(stage, "paper_batch_connection", relation.relation_id,
                       obligation="conditional" if affected else "optional", depends_on=dependencies)
        reason = source.get("reason") or target.get("reason")
        if not reason and not affected:
            reason = "system_connection_scope_only"
        if not reason and not all(confirmed_commitment_capability(result, endpoint["mapping"], endpoint["owner"])
                                  for endpoint in (source, target)):
            reason = "connection_endpoints_unconfirmed"
        if reason:
            record["reason_code"] = reason
            execution.finish(stage, "paper_batch_connection", relation.relation_id, "completed",
                             reason_code=reason, phase="batch_connection")
        else:
            material = _boundary_material(ctx, source, target)
            signature = _input_signature(ctx, relation, source, target, material)
            record["input_signature"] = signature
            prior = latest.get(relation.relation_id)
            if (prior and prior.get("input_signature") == signature
                    and confirmed_batch_connection(result, prior)):
                record = deepcopy(prior)
            else:
                def on_error(identifier, status, error):
                    return FlowMapping(identifier, execution_status=status, missing_link="Required cross-batch connection review did not complete.",
                                       rationale=str(error)[:500])
                reviewer = _ConnectionReviewer(ctx)
                reviewed = _review_tasks(
                    {relation.relation_id: (relation, result.paper_system.functions, result.paper_system.evidence,
                                           *material, result.paper_system.flows, signature)},
                    reviewer.review, on_error, subject_type="paper_batch_connection", max_workers=1,
                    usages=ctx.usages, task_usages=ctx.task_usages, issues=ctx.issues, review_phase="batch_connection")
                flow = reviewed[relation.relation_id]
                record.update(flow_mapping=to_plain(flow), execution_status=flow.execution_status,
                              reason_code="" if flow.status == "consistent" else "connection_not_closed",
                              boundary_component_ids=[row[0].component_id for row in material[0]])
                if callable(getattr(service, "source_packet_records", None)):
                    result.run_metadata["source_evidence_packets"] = service.source_packet_records()
                if flow.execution_status == "completed" and flow.status == "consistent":
                    record["status"] = "checked"
                    if not confirmed_batch_connection(result, record):
                        record.update(status="open", reason_code="connection_packet_provenance_not_closed")
        for block_id in affected:
            per_block[block_id].append(record)
        if not affected:
            for block_id in record["involved_block_ids"]:
                boundary_details[block_id].append(CONNECTION_DETAIL + relation.relation_id + ": " + record.get("reason_code", "scope_unconfirmed"))
        if record != latest.get(relation.relation_id):
            ctx.batch_connection_records.append(deepcopy(record))
            latest[relation.relation_id] = record
    for block in result.blocks:
        mapping = ctx.reviewed_blocks.get(block.block_id)
        if mapping is None or mapping.capability_check.get("aggregation") != "commitment_batches":
            continue
        function_presence = bool(block.commitments and all(item.function_id for item in block.commitments))
        if function_presence and mapping.evidence_contract_version == COMMITMENT_EVIDENCE_CONTRACT_VERSION:
            # Definition plus activation is sufficient for presence; flow
            # reviews cannot reopen a majority finding in this mode.
            mapping.capability_check.update(connection_status="not_required", connection_checks=[])
            continue
        checks = per_block[block.block_id]
        state = "not_required" if not checks else "checked" if all(item["status"] == "checked" for item in checks) else "open"
        mapping.capability_check.update(connection_status=state, connection_checks=deepcopy(checks))
        mapping.unconfirmed_details = [detail for detail in mapping.unconfirmed_details if not detail.startswith(CONNECTION_DETAIL)]
        mapping.unconfirmed_details.extend(boundary_details[block.block_id])
        mapping.unresolved = [question for question in mapping.unresolved if not question.startswith(CONNECTION_NOTE)]
        if state == "open":
            mapping.unresolved.extend(CONNECTION_NOTE + item["relation_id"] + ": " + str(
                item.get("flow_mapping", {}).get("missing_link") or item.get("reason_code", "connection_not_closed"))
                                      for item in checks if item["status"] != "checked")
            if aggregate_commitment_status(mapping.commitment_judgments,
                                           function_presence=function_presence) == "implemented":
                mapping.status = "insufficient_evidence"
                mapping.capability_check.update(validation_status="pending", validation_reason="batch_connection_not_closed")
        elif all(confirmed_commitment_capability(result, mapping, item.commitment_id) for item in block.commitments):
            mapping.status = aggregate_commitment_status(mapping.commitment_judgments,
                                                         function_presence=function_presence)
            mapping.capability_check.update(validation_status="accepted", validation_reason="")
    result.block_mappings = [ctx.reviewed_blocks[block.block_id] for block in result.blocks if block.block_id in ctx.reviewed_blocks]
    result.run_metadata["batch_connection_reviews"] = deepcopy(ctx.batch_connection_records)
    ctx.stage_seconds[stage] = ctx.stage_seconds.get(stage, 0.0) + time.perf_counter() - started
    if callable(ctx.checkpoint_hook):
        ctx.checkpoint_hook(stage)
