"""Review phases operate on one explicit run context and shared budgets."""
from __future__ import annotations
import time
from datetime import datetime, timezone, timedelta
import hashlib
import json
from typing import Any
from fidelity_eva import system_fidelity
from fidelity_eva.models import to_plain
from fidelity_eva.llm.client import LLMCallError, LLMBudgetError
from fidelity_eva.llm.service import LLMInputTokenBudget
from fidelity_eva.progress import stage
from fidelity_eva.review_scheduler import _request_context, _failed_task_usage, _review_tasks
from fidelity_eva.review_policy import block_followup, function_followup
from fidelity_eva.execution_state import flow_scope, failure_reason
from fidelity_eva.review_context import ReviewContext
from fidelity_eva.corroboration import phase_budget_blocked, retry_blocks, corroborate_blocks, corroborate_functions
CORROBORATION_SOURCE_CHARS = 60_000
CORROBORATION_COMPONENT_CHARS = 6_000
MAX_FLOW_COMPONENTS = 8












def review_flows(ctx, *, relation_ids=None):
    result, service, llm_config = ctx.result, ctx.service, ctx.config
    execution = service.execution_tracker
    paper_system, repository = result.paper_system, result.repository
    progress, worker_count = ctx.progress, ctx.max_workers
    usages, task_usages, issues = ctx.usages, ctx.task_usages, ctx.issues
    stage_seconds, material_selection_records = ctx.stage_seconds, ctx.material_selection_records
    retrieve, execution_rows = ctx.retriever.retrieve, ctx.retriever.execution_rows
    component_by_id, indexed_components = ctx.retriever.component_by_id, len(repository.components)
    function_candidates, mapping_by_function = ctx.function_candidates, ctx.mapping_by_function
    reviewed_functions, function_error = ctx.reviewed_functions, ctx.function_error
    blocks, reviewed_blocks, block_inputs = result.blocks, ctx.reviewed_blocks, ctx.block_inputs
    corroboration_records, behavior_followups = ctx.corroboration_records, ctx.behavior_followups
    dependency_records = ctx.retriever.dependency_records
    proposed_flows = system_fidelity.propose_flow_mappings(
        paper_system,
        repository,
        result.function_mappings,
    )
    proposed_by_relation = {item.relation_id: item for item in proposed_flows}
    code_relations_by_id = {item.relation_id: item for item in repository.relations}
    code_evidence_by_id = {item.evidence_id: item for item in repository.evidence}
    flow_inputs: dict[str, tuple[list[Any], list[Any], list[Any]]] = {}

    for relation in paper_system.relations:
        if relation_ids is not None and relation.relation_id not in relation_ids:
            continue
        if any(system_fidelity.behavior_review_scope(function)[0] == "excluded"
               for function in paper_system.functions
               if function.function_id in (relation.source_function_id, relation.target_function_id)):
            continue
        proposal = proposed_by_relation[relation.relation_id]
        endpoint_ids: list[str] = []
        for function_id in (relation.source_function_id, relation.target_function_id):
            function_mapping = reviewed_functions.get(function_id) or mapping_by_function.get(function_id)
            if function_mapping:
                endpoint_ids.extend(function_mapping.component_ids)
        flow_edges = [
            code_relations_by_id[edge_id]
            for edge_id in proposal.code_relation_ids if edge_id in code_relations_by_id
        ]
        path_ids = [component_id for edge in flow_edges
                    for component_id in (edge.source_component_id, edge.target_component_id)]
        all_ids = list(dict.fromkeys([*path_ids, *endpoint_ids]))
        selected_ids = all_ids[:MAX_FLOW_COMPONENTS]
        if len(all_ids) > len(selected_ids):
            issues.append(f"{relation.relation_id}: flow source budget omitted {len(all_ids) - len(selected_ids)} candidate components")
        flow_candidates = []
        for component_id in selected_ids:
            component = component_by_id.get(component_id)
            if component is None:
                continue
            retrieved = retrieve(component_id)
            if retrieved is not None:
                flow_candidates.append((component, retrieved[0], retrieved[1]))
        flow_edge_evidence = [
            code_evidence_by_id[reference]
            for edge in flow_edges
            for reference in edge.evidence_ids
            if reference in code_evidence_by_id
        ]
        flow_inputs[relation.relation_id] = (flow_candidates, flow_edges, flow_edge_evidence)

    def flow_error(relation_id, status, exc):
        return system_fidelity.FlowMapping(
            relation_id=relation_id,
            missing_link="Workflow review request did not complete.",
            rationale=str(exc)[:500], execution_status=status,
        )

    mark = time.perf_counter()
    reviewed_flows = dict(ctx.reviewed_flows)
    reviewed_flows.update(_review_tasks(
        {relation.relation_id: (relation, paper_system.functions, paper_system.evidence,
                               *flow_inputs[relation.relation_id], paper_system.flows)
         for relation in paper_system.relations if relation.relation_id in flow_inputs},
        service.assess_system_flow, flow_error,
        subject_type="paper_relation", max_workers=worker_count,
        usages=usages, task_usages=task_usages, issues=issues,
        recover_budget=True,
        review_phase="dependency_refresh" if relation_ids is not None else "initial",
    ))
    for relation in paper_system.relations:
        if relation_ids is not None and relation.relation_id not in relation_ids:
            continue
        if relation.relation_id not in flow_inputs:
            reviewed_flows[relation.relation_id] = system_fidelity.FlowMapping(
                relation.relation_id, rationale="The relation has an explicitly excluded experimental endpoint.",
                scope_decision="excluded", scope_reason_code="experimental_endpoint",
            )
            continue
        mapping = reviewed_flows[relation.relation_id]
        mapping.scope_decision, mapping.scope_reason_code = flow_scope(relation, paper_system)
        mapping.dependency_signature = flow_dependency_signature(result, relation, ctx.retriever)
        flow_candidates, flow_edges, flow_edge_evidence = flow_inputs[relation.relation_id]
        if mapping.status == "insufficient_evidence":
            if not mapping.code_relation_ids:
                mapping.code_relation_ids = list(proposed_by_relation[relation.relation_id].code_relation_ids)
            mapping.evidence_ids = list(dict.fromkeys([
                *mapping.evidence_ids,
                *(ref for edge in flow_edges for ref in edge.evidence_ids),
                *(row[2].evidence_id for row in flow_candidates),
            ]))
    stage_seconds["system_flow_review"] = stage_seconds.get("system_flow_review", 0.0) + time.perf_counter() - mark
    ctx.reviewed_flows = reviewed_flows
    result.flow_mappings = [
        reviewed_flows[relation.relation_id]
        for relation in paper_system.relations
    ]



def flow_dependency_signature(result, relation, retriever=None):
    mappings = {m.function_id: m for m in result.function_mappings}
    rows = []
    for identifier in (relation.source_function_id, relation.target_function_id):
        mapping = mappings.get(identifier)
        if mapping is None:
            rows.append([identifier, None])
            continue
        packets = []
        if retriever is not None:
            packets = sorted((c, hashlib.sha256(retriever.retrieved_by_component[c][0].text.encode()).hexdigest())
                             for c in mapping.component_ids if c in retriever.retrieved_by_component)
        references = sorted({ref.packet_sha256 for check in mapping.behavior_checks for ref in check.code_references})
        rows.append([identifier, sorted(mapping.component_ids), references, packets])
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
