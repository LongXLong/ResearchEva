"""Dispatch scoped evidence reviews and retain their original block ownership."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256

from fidelity_eva.source_review_dispatch import plan_source_dispatch, review_bindings
from fidelity_eva.source_review_results import merge_source_task_results
from fidelity_eva.llm.client import LLMBudgetError
from fidelity_eva.models import LLMUsage
from fidelity_eva.execution_state import task_id
from fidelity_eva.review_scheduler import _review_tasks
from fidelity_eva.system_ir import BlockMapping, CommitmentJudgment
from fidelity_eva.source_packing import summarize_question_delivery
from fidelity_eva.system_review import _validate_commitment_execution


def batch_enabled(ctx):
    config = ctx.config
    return (getattr(config, "commitment_batch_review", False)
            and getattr(config, "retrieval_mode", "legacy") == "agent"
            and getattr(config, "block_review", True)
            and getattr(config, "require_commitment_execution", True)
            and not getattr(config, "detailed_review", False)
            and callable(getattr(ctx.service, "assess_commitment_batch", None)))


class _BatchReviewer:
    """Keep dispatch context, checkpoint and budgets on the underlying service."""
    def __init__(self, ctx, prior, budget, bindings=None, *, task_bindings=None, blockers=None):
        self.ctx, self.prior, self.budget = ctx, prior, budget
        self.bindings = bindings or {}
        self.task_bindings = task_bindings or {}
        self.blockers = blockers or {}

    def __getattr__(self, name):
        return getattr(self.ctx.service, name)

    @property
    def task_input_token_budget(self):
        return self.budget

    def review(self, block, functions, paper_evidence, rows, targets, batch_id):
        if batch_id in self.blockers:
            blocker = self.blockers[batch_id]
            error = LLMBudgetError(blocker["reason_code"] + ": " + ", ".join(blocker["component_ids"]),
                                   reason_code=blocker["reason_code"])
            error.usage = LLMUsage(stage="system_block_review", calls=0, http_attempts=0)
            raise error
        kwargs = {}
        if self.prior.get(block.block_id):
            kwargs["prior_unresolved"] = self.prior[block.block_id]
        if self.budget is not None:
            kwargs["input_token_budget"] = self.budget
        # Bindings route candidates. They are not execution certificates.
        kwargs["evidence_bindings"] = deepcopy(self.task_bindings[batch_id]) if batch_id in self.task_bindings else (
            review_bindings(block, functions, rows, targets, self.bindings.get(block.block_id)))
        return self.ctx.service.assess_commitment_batch(
            block, functions, paper_evidence, rows, targets, batch_id, **kwargs)


def _apply_delivery_gaps(ctx, batch_id, mapping, candidates, bindings, deferred=()):
    packets = [packet for packet in ctx.service.source_packet_records()
               if packet.get("review_batch_id") == batch_id]
    offered = packets[-1].get("offered", []) if packets else []
    delivery = summarize_question_delivery(candidates, offered, bindings)
    gaps = {}
    for row in delivery:
        if row.get("incomplete_component_ids"):
            gaps.setdefault(row["commitment_id"], set()).update(row["incomplete_component_ids"])
    for binding in bindings:
        if binding.get("required_for_question") and binding.get("component_id") in deferred:
            gaps.setdefault(binding["commitment_id"], set()).add(binding["component_id"])
    mapping.capability_check["required_source_delivery"] = deepcopy(delivery)
    mapping.capability_check["deferred_required_by_commitment"] = {owner: sorted(ids) for owner, ids in gaps.items()}
    for judgment in mapping.commitment_judgments:
        missing = sorted(gaps.get(judgment.commitment_id, ()))
        if not missing:
            continue
        certificate = judgment.execution_evidence
        if (judgment.status == "implemented" and certificate.get("function") and certificate.get("call")
                and certificate.get("validation_status") == "accepted"
                and _validate_commitment_execution(
                    certificate, offered, {certificate.get("paper_evidence_id")},
                    require_function_presence=True,
                    call_graph=getattr(ctx.service, "call_graph", lambda: None)(),
                )[
                    "validation_status"] == "accepted"):
            # Extra consumer/full-body routing wishes cannot erase definition
            # and call evidence already verified inside this offered packet.
            continue
        # The same protection covers a verdict of absence. A not_found or
        # partially_implemented judgment whose gap certificate was already
        # accepted states "this capability is missing, and here is the verified
        # absence": withheld source delivery delays more evidence, it does not
        # refute the proof. Rewriting it to insufficient_evidence and clearing
        # core_gap_check_ids used to demote a confirmed gap into "cannot tell",
        # and the merge chain keeps only gaps whose ids the judgment still
        # lists, so the finding was lost for good. The absence stands; the
        # withheld delivery is recorded beside it.
        if (judgment.status in {"not_found", "partially_implemented"}
                and judgment.core_gap_check_ids
                and any(check.get("validation_status") == "accepted"
                        and check.get("commitment_id") == judgment.commitment_id
                        for check in mapping.core_gap_checks)):
            judgment.unresolved = "; ".join(dict.fromkeys(
                value for value in (judgment.unresolved,
                                    "Confirmed gap stands; required source withheld: " + ", ".join(missing))
                if value))
            continue
        judgment.status = "insufficient_evidence"
        note = "Required source was not submitted: " + ", ".join(missing)
        judgment.unresolved = "; ".join(dict.fromkeys(value for value in (judgment.unresolved, note) if value))
        judgment.execution_evidence = {**judgment.execution_evidence,
            "validation_status": "pending", "validation_reason": "required_source_not_submitted",
            "open_questions": [judgment.unresolved]}
        judgment.core_gap_check_ids = []


def review_commitment_batches(
    ctx, blocks, *, rows_by_block=None, target_ids_by_block=None, phase="initial",
    round_index=0, prior_unresolved_by_block=None, update_parent_tasks=True,
    input_token_budget=None,
    evidence_bindings_by_block=None,
):
    """Review all initial targets, or only explicitly reopened targets.

    The required initial batches determine execution completion. Supplemental
    searches retain their outcomes separately; a failed optional supplement
    cannot erase an earlier completed certificate. Failed initial batches are
    retried under their original task identities by retry_commitment_batches.
    """
    config, execution = ctx.config, ctx.service.execution_tracker
    # Older or test service doubles may not carry the call graph binding.
    binder = getattr(ctx.service, "bind_call_graph", None)
    if callable(binder):
        binder(getattr(ctx.retriever, "repository", None))
    blocks = list(blocks)
    legacy_blocks = [block for block in blocks if not block.commitments]
    legacy_results = {}
    if legacy_blocks and phase == "initial":
        def legacy_error(identifier, status, exc):
            return BlockMapping(identifier, execution_status=status, rationale=str(exc)[:500])
        legacy_results = _review_tasks(
            {block.block_id: ctx.block_inputs[block.block_id] for block in legacy_blocks},
            ctx.service.assess_paper_block, legacy_error, subject_type="paper_block",
            max_workers=ctx.max_workers, usages=ctx.usages, task_usages=ctx.task_usages,
            issues=ctx.issues, review_phase=phase, round_index=round_index,
        )
        ctx.reviewed_blocks.update(legacy_results)
    blocks = [block for block in blocks if block.commitments]
    batches, by_block, task_bindings, blockers = {}, {}, {}, {}
    for block in blocks:
        rows = (rows_by_block or {}).get(block.block_id)
        if rows is None:
            rows = ctx.block_inputs[block.block_id][3]
        source_plan = plan_source_dispatch(block, ctx.result.paper_system.functions,
            ctx.result.paper_system.evidence, rows, config,
            targets=(target_ids_by_block or {}).get(block.block_id),
            supplied_bindings=(evidence_bindings_by_block or {}).get(block.block_id),
            prior=(prior_unresolved_by_block or {}).get(block.block_id),
            call_graph=getattr(ctx.service, "call_graph", lambda: None)())
        planned = source_plan.batches
        for record in source_plan.records:
            ctx.source_review_plans.append({**record, "phase": phase, "round_index": round_index})
        by_block[block.block_id] = planned
        for batch in planned:
            planned_id = batch.batch_id
            if phase != "initial":
                # Optional supplements must never overwrite required initial
                # task states, even when they read exactly the same source.
                batch.batch_id = f"{batch.batch_id}::{phase}::{round_index}"
            task_bindings[batch.batch_id] = source_plan.bindings_by_batch[planned_id]
            if planned_id in source_plan.blockers_by_batch:
                blockers[batch.batch_id] = source_plan.blockers_by_batch[planned_id]
            batches[batch.batch_id] = batch
            task = execution.plan(
                "paper_commitment_batch_review", "paper_commitment_batch", batch.batch_id,
                obligation="required" if phase == "initial" else "optional",
                requirement_refs=list(batch.target_commitment_ids),
                depends_on=[t.task_id for t in execution.tasks if t.stage == "repository_scan_and_index"],
            )
            if phase == "initial":
                task.obligation = "required"
        if phase == "initial" and update_parent_tasks:
            parent = execution.plan("paper_block_review_initial", "paper_block", block.block_id)
            parent.depends_on = [task_id("paper_commitment_batch_review", "paper_commitment_batch", b.batch_id)
                                 for b in planned]
            execution.begin("paper_block_review_initial", "paper_block", block.block_id)
    block_lookup = {block.block_id: block for block in blocks}

    def batch_error(identifier, status, exc):
        batch = batches[identifier]
        return BlockMapping(
            batch.block_id, execution_status=status,
            rationale=f"Commitment batch did not complete: {str(exc)[:500]}",
            commitment_judgments=[CommitmentJudgment(owner, unresolved=str(exc)[:500])
                                  for owner in batch.target_commitment_ids],
            capability_check={"batch_id": identifier, "target_commitment_ids": batch.target_commitment_ids},
        )

    reviewer = _BatchReviewer(ctx, prior_unresolved_by_block or {}, input_token_budget,
                              task_bindings=task_bindings, blockers=blockers)
    reviewed = _review_tasks(
        {identifier: (block_lookup[batch.block_id], ctx.result.paper_system.functions,
                      ctx.result.paper_system.evidence, batch.candidates,
                      batch.target_commitment_ids, identifier)
         for identifier, batch in batches.items()},
        reviewer.review, batch_error, subject_type="paper_commitment_batch",
        max_workers=max(1, min(ctx.max_workers, config.commitment_batch_workers)),
        usages=ctx.usages, task_usages=ctx.task_usages, issues=ctx.issues,
        review_phase=phase, round_index=round_index, recover_budget=phase == "initial",
    )
    ctx.reviewed_batches.update(reviewed)
    for identifier, mapping in reviewed.items():
        batch = batches[identifier]
        bindings = deepcopy(task_bindings[identifier])
        _apply_delivery_gaps(ctx, identifier, mapping, batch.candidates, bindings,
                             batch.deferred_required_component_ids)
        ctx.batch_review_records.append({
            "batch_id": identifier, "block_id": batch.block_id,
            "source_plan_id": identifier.split("::part::", 1)[0].split("::blocked::", 1)[0]
                              if "::source_plan::" in identifier else identifier,
            "target_commitment_ids": list(batch.target_commitment_ids),
            "candidate_component_ids": [row[0].component_id for row in batch.candidates],
            "required_component_ids": list(batch.required_component_ids),
            "deferred_required_component_ids": list(batch.deferred_required_component_ids),
            "evidence_bindings": deepcopy(bindings),
            "source_hashes": {row[0].component_id: row[1].source_hash for row in batch.candidates},
            "body_hashes": {row[0].component_id: sha256(row[1].text.encode()).hexdigest() for row in batch.candidates},
            "source_blocker": deepcopy(blockers.get(identifier)),
            "phase": phase, "round_index": round_index,
            "execution_status": mapping.execution_status,
            "mapping": deepcopy(mapping),
        })
    merged = dict(legacy_results)
    for block in blocks:
        previous = ctx.reviewed_blocks.get(block.block_id)
        mappings = [reviewed[b.batch_id] for b in by_block[block.block_id]]
        if phase != "initial" and previous is not None:
            mappings = [mapping for mapping in mappings if mapping.execution_status == "completed"]
        mapping = merge_source_task_results(ctx, block, mappings, previous=previous)
        # The connection phase will replace this with checked/open when needed.
        mapping.capability_check["connection_status"] = "not_required"
        if previous is not None and phase != "initial":
            mapping.capability_check["connection_status"] = previous.capability_check.get("connection_status", "not_required")
        ctx.reviewed_blocks[block.block_id] = merged[block.block_id] = mapping
        if phase == "initial" and update_parent_tasks:
            # The reason code used to be one fixed string for every non-completed
            # parent, so a block invalidated by an exhausted budget and one
            # invalidated by a transport failure recorded the same reason and the
            # result could not say which happened. Name the underlying batch
            # outcomes instead, keeping the aggregation prefix.
            unfinished = [identifier for identifier in
                          (b.batch_id for b in by_block[block.block_id])
                          if reviewed[identifier].execution_status != "completed"]
            reason_code = "commitment_batch_aggregation"
            if mapping.execution_status != "completed" and unfinished:
                statuses = sorted({reviewed[identifier].execution_status
                                   for identifier in unfinished})
                reason_code = "commitment_batch_aggregation:" + "_".join(statuses)
            execution.finish("paper_block_review_initial", "paper_block", block.block_id,
                             mapping.execution_status, reason_code=reason_code)
    ctx.result.block_mappings = [ctx.reviewed_blocks[b.block_id] for b in ctx.result.blocks
                                 if b.block_id in ctx.reviewed_blocks]
    return merged


def retry_commitment_batches(ctx):
    """Retry only failed initial batches, preserving their required task IDs."""
    checkpoint = getattr(ctx.service, "checkpoint_store", None)
    unresolved = {r["context"].get("subject_id") for r in checkpoint.records()
                  if r["state"] == "started"} if checkpoint is not None else set()
    initial_ids = {record["batch_id"] for record in ctx.batch_review_records if record["phase"] == "initial"}
    permanent = {record["batch_id"] for record in ctx.batch_review_records if record.get("source_blocker")}
    failed = {identifier: mapping for identifier, mapping in ctx.reviewed_batches.items()
              if identifier in initial_ids and mapping.execution_status != "completed"
              and identifier not in unresolved and identifier not in permanent}
    if not failed or (ctx.service.run_budget_blocked() and not (checkpoint is not None and any(
            checkpoint.can_replay("paper_commitment_batch", identifier, {"retry"}) for identifier in failed))):
        return
    block_lookup = {b.block_id: b for b in ctx.result.blocks}
    records = {r["batch_id"]: r for r in ctx.batch_review_records if r["phase"] == "initial"}
    tasks, blockers = {}, {}
    for identifier, mapping in failed.items():
        record = records[identifier]
        rows = {row[0].component_id: row for row in ctx.block_inputs[mapping.block_id][3]}
        selected = [rows[cid] for cid in record["candidate_component_ids"] if cid in rows]
        changed = [cid for cid in record["candidate_component_ids"] if cid not in rows
                   or record.get("source_hashes", {}).get(cid, rows[cid][1].source_hash) != rows[cid][1].source_hash
                   or record.get("body_hashes", {}).get(cid, sha256(rows[cid][1].text.encode()).hexdigest())
                   != sha256(rows[cid][1].text.encode()).hexdigest()]
        if changed:
            blockers[identifier] = {"reason_code": "complete_source_changed", "component_ids": changed}
        tasks[identifier] = (block_lookup[mapping.block_id], ctx.result.paper_system.functions,
                             ctx.result.paper_system.evidence, selected,
                             record["target_commitment_ids"], identifier)

    def on_error(identifier, status, exc):
        mapping = deepcopy(failed[identifier])
        mapping.execution_status = status
        mapping.rationale = str(exc)[:500]
        return mapping

    task_bindings = {identifier: deepcopy(records[identifier].get("evidence_bindings", [])) for identifier in tasks}
    reviewer = _BatchReviewer(ctx, {}, None, task_bindings=task_bindings, blockers=blockers)
    retried = _review_tasks(tasks, reviewer.review, on_error,
                            subject_type="paper_commitment_batch", max_workers=1,
                            usages=ctx.usages, task_usages=ctx.task_usages, issues=ctx.issues,
                            review_phase="retry", round_index=1)
    ctx.reviewed_batches.update(retried)
    for identifier, mapping in retried.items():
        _apply_delivery_gaps(ctx, identifier, mapping, tasks[identifier][3],
                             records[identifier].get("evidence_bindings", []),
                             records[identifier].get("deferred_required_component_ids", []))
        record = deepcopy(records[identifier])
        record.update(phase="retry", round_index=1, execution_status=mapping.execution_status,
                      mapping=deepcopy(mapping), source_blocker=deepcopy(blockers.get(identifier)))
        ctx.batch_review_records.append(record)
    for block in ctx.result.blocks:
        changed = [m for m in retried.values() if m.block_id == block.block_id]
        if not changed:
            continue
        merged = merge_source_task_results(ctx, block, changed, previous=ctx.reviewed_blocks[block.block_id])
        merged.capability_check["connection_status"] = "not_required"
        ctx.reviewed_blocks[block.block_id] = merged
        execution = ctx.service.execution_tracker
        # Same reason as the initial pass: name the retried batch outcomes rather
        # than one fixed string, so the result says whether the retry hit a budget
        # limit or a transport failure.
        retry_unfinished = sorted({m.execution_status for m in changed
                                   if m.execution_status != "completed"})
        retry_reason = ("commitment_batch_aggregation:" + "_".join(retry_unfinished)
                        if merged.execution_status != "completed" and retry_unfinished
                        else "commitment_batch_aggregation")
        execution.finish("paper_block_review_initial", "paper_block", block.block_id,
                         merged.execution_status, phase="retry", round_index=1,
                         reason_code=retry_reason)
    ctx.result.block_mappings = [ctx.reviewed_blocks[b.block_id] for b in ctx.result.blocks]
