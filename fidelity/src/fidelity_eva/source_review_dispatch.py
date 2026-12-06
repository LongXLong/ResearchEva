"""Turn complete-source plans into independently accounted review batches."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import sha256

from fidelity_eva.chain_review_plan import build_chain_review_plans, complete_review_prompt
from fidelity_eva.commitment_batches import CommitmentReviewBatch, build_commitment_batches
from fidelity_eva.retrieval_state import build_commitment_search_states
from fidelity_eva.source_scope import scope_bindings, scope_material_rows, with_scope_rows


@dataclass
class SourceDispatchPlan:
    batches: list = field(default_factory=list)
    bindings_by_batch: dict = field(default_factory=dict)
    blockers_by_batch: dict = field(default_factory=dict)
    records: list = field(default_factory=list)


def review_bindings(block, functions, rows, targets, supplied=None):
    """The planner and reviewer must serialize the same routing metadata."""
    candidate_ids = {row[0].component_id for row in rows}
    if supplied is not None:
        return [deepcopy(binding) for binding in supplied
                if binding.get("block_id") == block.block_id
                and binding.get("commitment_id") in targets
                and binding.get("component_id") in candidate_ids]
    questions = {state.commitment_id: [q.question_id for q in state.open_questions]
                 for state in build_commitment_search_states(block, functions)}
    return [{"block_id": block.block_id, "commitment_id": owner,
             "component_id": row[0].component_id, "role": row[1].review_role or "candidate",
             "candidate_only": True, "question_ids": questions.get(owner, [])}
            for owner in targets for row in rows]


def plan_source_dispatch(block, functions, paper, rows, config, *, targets=None,
                         supplied_bindings=None, prior=None, call_graph=None):
    """Keep shared batches that fit; split overflowing source without cropping.

    Candidate ranking is bounded independently of the transport budget. A
    transport limit must create work, never remove a required source unit.
    """
    result = SourceDispatchPlan()
    bindings = supplied_bindings or ()
    scope_rows = scope_material_rows(rows)
    scope_ids = {row[0].component_id for row in scope_rows}
    function_rows = [row for row in rows if row[0].component_id not in scope_ids]
    grouped = build_commitment_batches(block, functions, function_rows, target_commitment_ids=targets,
        max_commitments=config.commitment_batch_max_commitments,
        max_input_tokens=10**12,
        max_candidates_per_commitment=config.commitment_batch_max_candidates,
        evidence_bindings=bindings)
    for batch in grouped:
        if scope_rows:
            scope_identity = repr([(row[0].component_id, row[1].source_hash,
                                    sha256(row[1].text.encode()).hexdigest()) for row in scope_rows])
            batch = replace(batch, candidates=with_scope_rows(batch.candidates, scope_rows),
                            batch_id=f"{batch.batch_id}::scope::{sha256(scope_identity.encode()).hexdigest()[:12]}")
        task_bindings = review_bindings(block, functions,
                                       [row for row in batch.candidates if row[0].component_id not in scope_ids],
                                       batch.target_commitment_ids, supplied_bindings)
        task_bindings.extend(scope_bindings(block.block_id, batch.target_commitment_ids, scope_rows))
        try:
            complete_review_prompt(block, functions, paper, batch.candidates, batch.target_commitment_ids,
                input_limit=config.commitment_batch_input_tokens, bindings=task_bindings, prior=prior,
                allow_function_windows=False, call_graph=call_graph)
            fits = not batch.deferred_required_component_ids
        except ValueError:
            fits = False
        if fits:
            result.batches.append(batch)
            result.bindings_by_batch[batch.batch_id] = task_bindings
            continue
        # Documentation/configuration acquired as shared responsibility context
        # is deliberately removed from function-source obligations. The initial
        # retriever can bind such a node to a question, but the function planner
        # receives it separately through scope_candidates. Leaving that binding
        # in the required-source set makes a valid scope row look unavailable
        # because it is absent from the callable candidate index.
        function_bindings = [binding for binding in bindings
                             if binding.get("component_id") not in scope_ids]
        plans = build_chain_review_plans(block, functions, paper, function_rows,
            target_commitment_ids=batch.target_commitment_ids,
            evidence_bindings=(function_bindings if supplied_bindings is not None else
                               review_bindings(block, functions, function_rows, batch.target_commitment_ids)),
            max_input_tokens=config.commitment_batch_input_tokens,
            max_candidates=config.commitment_batch_max_candidates, prior=prior, scope_candidates=scope_rows, call_graph=call_graph,
            allow_function_windows=all(
                next((item.function_id for item in block.commitments
                      if item.commitment_id == target), "")
                for target in batch.target_commitment_ids))
        for plan in plans:
            result.records.append(plan.record())
            for task in plan.tasks:
                ids = [row[0].component_id for row in task.candidates if row[0].component_id not in scope_ids]
                child = CommitmentReviewBatch(task.task_id, block.block_id, [plan.commitment_id],
                                              task.candidates, required_component_ids=ids)
                result.batches.append(child)
                result.bindings_by_batch[child.batch_id] = task.evidence_bindings
            for reason, unavailable in (
                ("complete_function_over_budget", plan.unsendable_component_ids),
                ("complete_source_unavailable", plan.unavailable_component_ids),
            ):
                if not unavailable:
                    continue
                identifier = f"{plan.plan_id}::blocked::{reason}"
                result.batches.append(CommitmentReviewBatch(identifier, block.block_id, [plan.commitment_id], [],
                    required_component_ids=list(unavailable), deferred_required_component_ids=list(unavailable)))
                result.bindings_by_batch[identifier] = []
                result.blockers_by_batch[identifier] = {"reason_code": reason, "component_ids": list(unavailable)}
            if plan.reason_code == "review_context_over_budget":
                identifier = f"{plan.plan_id}::blocked::review_context_over_budget"
                result.batches.append(CommitmentReviewBatch(identifier, block.block_id, [plan.commitment_id], []))
                result.bindings_by_batch[identifier] = []
                result.blockers_by_batch[identifier] = {"reason_code": plan.reason_code, "component_ids": []}
    return result
