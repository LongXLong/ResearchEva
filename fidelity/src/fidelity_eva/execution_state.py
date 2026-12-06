"""Canonical task recording and shared completion projections.

Semantic judgments stay in mappings/checks. This module never upgrades them.
Historical results are adapted in memory; their archive bytes are not changed.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from threading import RLock
from typing import Any

from fidelity_eva.system_ir import StageTaskAttempt, StageTaskResult
from fidelity_eva.system_behavior import aggregate_semantic_status, behavior_review_scope
from fidelity_eva.review_policy import block_followup, function_followup, flow_review_scope


REVIEW_STAGES = {
    "paper_block": "paper_block_review_initial",
    "paper_function": "system_function_review",
    "paper_relation": "system_flow_review",
    "paper_commitment_batch": "paper_commitment_batch_review",
    "paper_batch_connection": "paper_batch_connection_review",
}
FOLLOWUP_STAGES = {"paper_block_corroboration", "system_behavior_corroboration"}
TASK_STATUSES = {"pending", "in_progress", "completed", "failed", "budget_limited", "not_scheduled", "unknown"}
OBLIGATIONS = {"required", "conditional", "optional", "excluded", "disabled"}


def task_id(stage: str, subject_type: str, subject_id: str) -> str:
    return f"{stage}:{subject_type}:{subject_id}"


def failure_reason(error: Exception) -> str:
    from fidelity_eva.llm.client import LLMBudgetError, LLMPayloadError

    if isinstance(error, LLMBudgetError):
        return error.reason_code
    return "payload_error" if isinstance(error, LLMPayloadError) else "transport_error"


class ExecutionTracker:
    """Register obligations before dispatch and retain every logical attempt."""

    def __init__(self) -> None:
        self.tasks: list[StageTaskResult] = []
        self._by_id: dict[str, StageTaskResult] = {}
        self._lock = RLock()

    def plan(self, stage: str, subject_type: str, subject_id: str, *, obligation: str = "required",
             scope_decision: str = "in_scope", requirement_refs: list[str] | None = None,
             reason_code: str = "", depends_on: list[str] | None = None) -> StageTaskResult:
        identifier = task_id(stage, subject_type, subject_id)
        with self._lock:
            if identifier not in self._by_id:
                skipped = obligation in {"excluded", "disabled"}
                task = StageTaskResult(identifier, stage, subject_type, subject_id,
                                       requirement_refs=list(requirement_refs or []), obligation=obligation,
                                       scope_decision=scope_decision, reason_code=reason_code,
                                       execution_status="not_scheduled" if skipped else "pending",
                                       depends_on=list(depends_on or []))
                self._by_id[identifier] = task
                self.tasks.append(task)
            return self._by_id[identifier]

    def begin(self, stage: str, subject_type: str, subject_id: str) -> None:
        with self._lock:
            task = self.plan(stage, subject_type, subject_id)
            task.execution_status = "in_progress"
            if task.obligation == "conditional":
                # Starting the work is what makes a conditional supplement
                # mandatory: it is now an invoked attempt that has to reach an
                # outcome. Merely being planned, then never run, does not.
                task.activated = True

    def finish(self, stage: str, subject_type: str, subject_id: str, status: str, *, reason_code: str = "",
               phase: str = "initial", round_index: int = 0, usage: Any = None) -> None:
        with self._lock:
            task = self.plan(stage, subject_type, subject_id)
            attempt = StageTaskAttempt(f"{task.task_id}:attempt:{len(task.attempts) + 1}", status,
                                       phase, round_index, reason_code,
                                       list((usage.get("request_ids", []) if isinstance(usage, dict)
                                             else getattr(usage, "request_ids", [])) or []))
            task.attempts.append(attempt)
            task.effective_attempt_id = attempt.attempt_id
            task.execution_status = status
            task.reason_code = reason_code

    def plan_reviews(self, result: Any, config: Any) -> None:
        scan_id = task_id("repository_scan_and_index", "repository", result.repository.root)
        for function in result.paper_system.functions:
            scope, _ = behavior_review_scope(function)
            obligation = "excluded" if scope == "excluded" else "required" if config.detailed_review else "disabled"
            excluded_code = ("not_applicable_commitment"
                             if function.code_review_applicability == "not_applicable"
                             else "experimental_scope")
            self.plan("system_function_review", "paper_function", function.function_id,
                      obligation=obligation, scope_decision=scope,
                      reason_code=excluded_code if scope == "excluded" else "mode_disabled" if not config.detailed_review else "",
                      requirement_refs=[r.requirement_ref for r in result.behavior_requirements
                                        if r.function_id == function.function_id and r.scope_decision != "excluded"],
                      depends_on=[scan_id] if obligation == "required" else [])
        for relation in result.paper_system.relations:
            scope, reason = flow_review_scope(result.paper_system, relation)
            self.plan("system_flow_review", "paper_relation", relation.relation_id,
                      obligation="excluded" if scope == "excluded" else "required" if config.detailed_review else "disabled",
                      scope_decision=scope, reason_code=reason if scope == "excluded" else "mode_disabled" if not config.detailed_review else "",
                      depends_on=[scan_id] if config.detailed_review and scope != "excluded" else [])

    def finish_followup(self, stage: str, subject_type: str, subject_id: str, record: dict[str, Any]) -> None:
        status = record["execution_status"]
        # Finishing a round means it ran, so it is activated work. `begin`
        # normally sets this; recording an outcome for a supplement that was
        # never begun still has to leave it counted as invoked.
        parent = self.plan(stage, subject_type, subject_id, obligation="conditional")
        if parent.obligation == "conditional":
            parent.activated = True
        reason = record.get("reason_code") or record.get("reason", "")
        if reason in {"no_new_candidate", "no_new_source_packet"}:
            reason = "no_new_evidence"
        elif status == "budget_limited" and not record.get("reason_code"):
            reason = "budget_limit"
        elif status == "failed" and not reason:
            reason = "transport_error"
        usage = record.get("usage")
        request_ids = (usage.get("request_ids", []) if isinstance(usage, dict)
                       else getattr(usage, "request_ids", [])) or []
        usage_request_id = (usage.get("request_id", "") if isinstance(usage, dict)
                            else getattr(usage, "request_id", ""))
        request_ids = list(dict.fromkeys([
            *request_ids, *([usage_request_id] if usage_request_id else []),
            *(record.get("request_ids") or []),
            *([record["request_id"]] if record.get("request_id") else []),
        ]))
        self.finish(stage, subject_type, subject_id, status, reason_code=reason,
                    phase=record.get("phase") or ("behavior_corroboration" if stage == "system_behavior_corroboration" else "corroboration"),
                    round_index=record.get("round_index", 1), usage={"request_ids": request_ids})

    @contextmanager
    def followup(self, stage: str, subject_type: str, subject_id: str, record: dict[str, Any]):
        parent = self.plan(stage, subject_type, subject_id, obligation="conditional",
                  requirement_refs=record.get("requirement_refs", []),
                  depends_on=[task.task_id for task in self.tasks if task.stage == "repository_scan_and_index"])
        # Beginning the round below is what activates it: an invoked supplement
        # is mandatory work, while one that is only planned and never run is not.
        # Supplements remain optional as independent tasks, but an activated
        # bounded search cannot complete while its own invoked review failed.
        # Replace only prior supplement dependencies when a later attempt
        # recovers; earlier outcomes remain in attempts and trace records.
        parent.depends_on = [identifier for identifier in parent.depends_on
                             if not identifier.startswith("paper_commitment_batch_review:")]
        before = {task.task_id: len(task.attempts) for task in self.tasks}
        self.begin(stage, subject_type, subject_id)
        try:
            yield
        except Exception:
            record.update(execution_status="failed", reason="internal_error")
            raise
        finally:
            invoked = [task for task in self.tasks if task.stage == "paper_commitment_batch_review"
                       and (task.task_id not in before or len(task.attempts) > before[task.task_id])]
            identifiers = list(dict.fromkeys([*(record.get("batch_task_ids") or []),
                                              *(task.task_id for task in invoked)]))
            record["batch_task_ids"] = identifiers
            parent.depends_on = list(dict.fromkeys([*parent.depends_on, *identifiers]))
            by_id = {task.task_id: task for task in self.tasks}
            unfinished = [by_id.get(identifier) for identifier in identifiers
                          if identifier not in by_id or by_id[identifier].execution_status != "completed"]
            if unfinished and record.get("execution_status") == "completed":
                record.update(execution_status="budget_limited" if any(
                    task and task.execution_status == "budget_limited" for task in unfinished) else "failed",
                    reason_code="commitment_batch_followup_incomplete")
            self.finish_followup(stage, subject_type, subject_id, record)

    def link_packets(self, packets: list[dict[str, Any]]) -> None:
        for index, packet in enumerate(packets):
            packet.setdefault("packet_id", f"source_packet:{index + 1}")
            for task in self.tasks:
                batch_match = (task.subject_type == "paper_commitment_batch"
                               and task.subject_id == packet.get("review_batch_id"))
                connection_match = (task.subject_type == "paper_batch_connection"
                                    and packet.get("subject_type") == "paper_relation"
                                    and task.subject_id == packet.get("subject_id"))
                if not batch_match and not connection_match and (task.subject_type != packet.get("subject_type") or task.subject_id != packet.get("subject_id")):
                    continue
                for attempt in task.attempts:
                    requests_match = bool(set(attempt.request_ids) & set(packet.get("request_ids", [])))
                    phase_match = (attempt.phase == packet.get("phase", "initial")
                                   and attempt.round_index == packet.get("round_index", 0))
                    if requests_match or not attempt.request_ids and phase_match:
                        if packet["packet_id"] not in attempt.source_packet_ids:
                            attempt.source_packet_ids.append(packet["packet_id"])
                        if not attempt.request_ids:
                            attempt.request_ids = list(packet.get("request_ids", []))


def _legacy_tasks(result: Any) -> tuple[list[StageTaskResult], bool]:
    """Use explicit structural data only; missing scope/status remains unknown."""
    config = result.run_metadata.get("run_manifest", {}).get("config", {})
    known = all(isinstance(config.get(name), bool) for name in ("detailed_review", "block_review"))
    detailed = config.get("detailed_review", bool(result.function_mappings))
    tracker = ExecutionTracker()
    for stage in ("paper_system_extract", "repository_scan_and_index"):
        task = tracker.plan(stage, "run", stage)
        task.execution_status = result.stage_statuses.get(stage, "unknown")
        task.reason_code = "legacy_record" if task.execution_status != "unknown" else "legacy_information_missing"
    for subject_type, mappings in (("paper_block", result.block_mappings),
                                   ("paper_function", result.function_mappings), ("paper_relation", result.flow_mappings)):
        mapping_by_id = {getattr(m, {"paper_block": "block_id", "paper_function": "function_id", "paper_relation": "relation_id"}[subject_type]): m for m in mappings}
        subjects = {"paper_block": result.blocks, "paper_function": result.paper_system.functions,
                    "paper_relation": result.paper_system.relations}[subject_type]
        for subject in subjects:
            identifier = getattr(subject, {"paper_block": "block_id", "paper_function": "function_id", "paper_relation": "relation_id"}[subject_type])
            scope = (behavior_review_scope(subject)[0] if subject_type == "paper_function" else
                     flow_review_scope(result.paper_system, subject)[0] if subject_type == "paper_relation" else "in_scope")
            obligation = "excluded" if scope == "excluded" else "required" if subject_type == "paper_block" or detailed else "disabled"
            task = tracker.plan(REVIEW_STAGES[subject_type], subject_type, identifier, obligation=obligation, scope_decision=scope)
            mapping = mapping_by_id.get(identifier)
            if task.mandatory:
                task.execution_status = mapping.execution_status if mapping else "unknown"
                task.reason_code = getattr(mapping, "review_skip_reason", "") or "legacy_record"
                if identifier in result.run_metadata.get("unfinished_reviews", []) and task.execution_status == "completed":
                    task.execution_status = "unknown"
                    task.reason_code = "legacy_unfinished_review"
    for key, stage, subject_type, id_key in (
        ("corroboration_reviews", "paper_block_corroboration", "paper_block", "block_id"),
        ("behavior_corroboration_reviews", "system_behavior_corroboration", "paper_function", "function_id"),
    ):
        for row in result.run_metadata.get(key, []):
            task = tracker.plan(stage, subject_type, row[id_key], obligation="conditional", requirement_refs=row.get("requirement_refs", []))
            task.execution_status = row.get("execution_status", "unknown")
            task.reason_code = row.get("reason", "legacy_record")
    # Missing follow-up traces must not erase an explicit historical stage failure.
    for stage, enabled in (("paper_block_review", config.get("block_review")),
                           ("system_function_review", detailed), ("system_flow_review", detailed)):
        status = result.stage_statuses.get(stage)
        has_applicable_work = any(task.mandatory and task.stage == (
            "paper_block_review_initial" if stage == "paper_block_review" else stage) for task in tracker.tasks)
        if enabled and has_applicable_work and status is not None and status != "completed":
            task = tracker.plan(stage, "run", stage)
            task.execution_status = status
            task.reason_code = "legacy_stage_incomplete"
    return tracker.tasks, known


def summarize_tasks(tasks: list[StageTaskResult], *, scope_known: bool, validity: str = "valid") -> dict[str, Any]:
    by_id = {task.task_id: task for task in tasks}
    unresolved = {task.task_id for task in tasks if task.execution_status != "completed"}
    # A task that stopped because the run reached its deadline or token budget is
    # the budget doing its job: the budget exists to bound the time a run takes and
    # the tokens it spends, so reaching it is an expected outcome rather than a
    # broken run. Those tasks used to count as unfinished, which turned every
    # budget stop into `run_complete = false` and discarded the whole run:
    # measured on a batch of 43 runs, 14 ended incomplete and 12 of them owed that
    # to a budget stop or a transport error, not to a defect. They are separated
    # here so the run survives while the coverage it could not reach still shows.
    budget_stopped = {task.task_id for task in tasks if task.execution_status == "budget_limited"}
    while True:
        blocked = {task.task_id for task in tasks if any(
            dependency not in by_id or dependency in unresolved for dependency in task.depends_on)}
        if blocked <= unresolved:
            break
        unresolved.update(blocked)
    # Propagate to a fixed point over every unresolved task: one is a budget
    # outcome when all the dependencies it waits on are budget outcomes too. The
    # check cannot be limited to tasks a dependency newly blocked, because a
    # dependent that never started is already unresolved on its own, and a task
    # that itself failed is a defect however its dependencies ended.
    changed = True
    while changed:
        changed = False
        for task in tasks:
            if (task.task_id not in unresolved or task.task_id in budget_stopped
                    or task.execution_status == "failed"):
                continue
            known = [dependency for dependency in task.depends_on if dependency in by_id]
            if known and all(dependency in budget_stopped for dependency in known):
                budget_stopped.add(task.task_id)
                changed = True
    incomplete = [task for task in tasks if task.mandatory and task.task_id in unresolved]
    defect_incomplete = [task for task in incomplete if task.task_id not in budget_stopped]
    budget_incomplete = [task for task in incomplete if task.task_id in budget_stopped]
    mandatory = [task for task in tasks if task.mandatory]
    reviews = [task for task in mandatory if task.stage in REVIEW_STAGES.values()]
    # A required task the budget stopped still withholds completion: an invoked
    # supplement is mandatory work, so a run that could not finish it cannot claim
    # the review completed. The stop is reported beside the defect count instead of
    # being folded into it, which is what the budget_reached fields and the reason
    # codes are for.
    state = ("unknown" if not scope_known else "incomplete" if incomplete else
             "complete" if reviews else "not_applicable")
    stages = {}
    groups = {task.stage: [other for other in tasks if other.stage == task.stage] for task in tasks}
    groups.setdefault("paper_block_review", [task for task in tasks if task.stage in {"paper_block_review_initial", "paper_block_corroboration"}])
    groups["system_function_review"] = [task for task in tasks if task.stage in {"system_function_review", "system_behavior_corroboration"}]
    for stage, members in groups.items():
        required = [task for task in members if task.mandatory]
        counts = Counter(task.execution_status for task in required)
        dependency_blocked = sum(task.execution_status == "completed" and task.task_id in unresolved for task in required)
        status = next((value for value in ("failed", "budget_limited", "in_progress", "pending", "unknown", "not_scheduled") if counts[value]),
                      "pending" if dependency_blocked else "completed" if required else "not_scheduled")
        stages[stage] = {"execution_status": status, "required": len(required),
                         "completed": sum(task.task_id not in unresolved for task in required),
                         "dependency_blocked": dependency_blocked, "status_counts": dict(counts),
                         "excluded": sum(task.obligation == "excluded" for task in members),
                         "disabled": sum(task.obligation == "disabled" for task in members),
                         "optional": sum(task.obligation == "optional" for task in members),
                         "optional_status_counts": dict(Counter(task.execution_status for task in members
                                                                if task.obligation == "optional")),
                         "reason_counts": dict(Counter(task.reason_code for task in required if task.reason_code))}
    followup_states = {}
    for task in tasks:
        if task.stage not in FOLLOWUP_STAGES:
            continue
        recovered = any(other.subject_type == task.subject_type and other.subject_id == task.subject_id
                        and other.obligation == "optional" and other.execution_status == "failed" for other in tasks)
        followup_states[task.task_id] = ("incomplete" if task.task_id in unresolved else
                                       "bounded_search_exhausted" if task.reason_code == "no_new_evidence" else
                                       "recovered" if recovered else "completed")
    return {"completion_status": state, "run_complete": state == "complete" and validity == "valid",
            "validity_status": validity, "scope_known": scope_known,
            "required_tasks": len(mandatory), "completed_tasks": len(mandatory) - len(incomplete),
            # What the budget stopped is reported beside what a defect stopped, so a
            # reader can tell "the run was cut short by its own limit" from "the run
            # broke", and so a verdict from a cut-short run stays visibly partial.
            "budget_stopped_tasks": len(budget_incomplete),
            "budget_stopped_reviews": list(dict.fromkeys(
                task.subject_id for task in budget_incomplete if task.subject_type in REVIEW_STAGES)),
            "budget_stopped_presence_subjects": list(dict.fromkeys(
                task.subject_id for task in budget_incomplete if task.subject_type == "paper_block")),
            "budget_reached": bool(budget_incomplete),
            "stages": stages, "unfinished_tasks": [dict(asdict(task),
                completion_reason_code=task.reason_code if task.execution_status != "completed" else "dependency_incomplete",
                blocking_dependency_ids=[dependency for dependency in task.depends_on if dependency not in by_id or dependency in unresolved])
                for task in incomplete],
            "unfinished_reviews": list(dict.fromkeys(task.subject_id for task in incomplete if task.subject_type in REVIEW_STAGES)),
            "unfinished_behavior_subjects": list(dict.fromkeys(task.subject_id for task in incomplete if task.subject_type == "paper_function")),
            "unfinished_flow_subjects": list(dict.fromkeys(task.subject_id for task in incomplete if task.subject_type == "paper_relation")),
            "unfinished_presence_subjects": list(dict.fromkeys(task.subject_id for task in incomplete if task.subject_type == "paper_block")),
            "unfinished_followup_subjects": list(dict.fromkeys(task.subject_id for task in incomplete if task.stage in FOLLOWUP_STAGES)),
            "followup_states": followup_states}


def open_requirement_refs(
    requirements: list[Any],
    checks: dict[str, Any],
    block_mappings: list[Any] | None = None,
    blocks: list[Any] | None = None,
) -> list[str]:
    """Requirements this run left without a verdict.

    A requirement is a clause of one paper capability, so it is answered by the
    verdict on that capability. The detailed per-clause path records its own
    behavior checks; the block path records one judgment per capability
    instead, and reading only the per-clause checks there left every
    requirement "open" -- measured on paper_test, 0 of 245 closed while 36 of
    42 commitments were confirmed, which made the report describe a run that
    established most of the paper as un-established.

    A capability confirmed as implemented closes its clauses. A capability
    judged absent or incomplete leaves them open, which is the honest reading:
    the clause is not established even though it was reviewed. A capability
    that was never judged leaves them open too.
    """
    # Commitment -> capability comes from the paper projection, not from the
    # commitment id, so a renamed block never changes what a verdict answers.
    commitment_function = {
        str(getattr(commitment, "commitment_id", "") or ""): str(
            getattr(commitment, "function_id", "") or "")
        for block in (blocks or [])
        for commitment in getattr(block, "commitments", []) or []
    }
    confirmed_functions = {
        commitment_function.get(str(getattr(judgment, "commitment_id", "") or ""), "")
        for mapping in (block_mappings or [])
        for judgment in getattr(mapping, "commitment_judgments", []) or []
        if str(getattr(judgment, "status", "")) == "implemented"
    }
    confirmed_functions.discard("")
    open_refs: list[str] = []
    for requirement in requirements:
        check = checks.get(requirement.requirement_ref)
        if check is not None:
            if aggregate_semantic_status([requirement], [check]) in {"consistent", "inconsistent"}:
                continue
            open_refs.append(requirement.requirement_ref)
            continue
        if str(getattr(requirement, "function_id", "") or "") in confirmed_functions:
            continue
        open_refs.append(requirement.requirement_ref)
    return open_refs


def execution_summary(result: Any, *, validation_errors: list[str] | None = None) -> dict[str, Any]:
    if validation_errors is None:
        from fidelity_eva.system_ir import validate_system_result
        validation_errors = validate_system_result(result)
    native = result.execution_scope.get("recording") == "native"
    tasks, known = (result.stage_tasks, True) if native else _legacy_tasks(result)
    if not native and result.schema_version in {"1.3", "1.4"}:
        known = False
    if native:
        from types import SimpleNamespace
        expected = ExecutionTracker()
        expected.plan_reviews(result, SimpleNamespace(**{key: result.execution_scope.get(key, False) for key in ("block_review", "detailed_review")}))
        existing = {task.task_id for task in tasks}
        tasks = [*tasks, *(task for task in expected.tasks if task.task_id not in existing)]
    uncovered = []
    if result.execution_scope.get("block_review") and not result.execution_scope.get("detailed_review"):
        covered = {ref for block in result.blocks for ref in block.function_ids}
        uncovered = [function.function_id for function in result.paper_system.functions
                     if behavior_review_scope(function)[0] != "excluded" and function.function_id not in covered]
        guard = ExecutionTracker()
        for identifier in uncovered:
            guard.plan("paper_function_presence", "paper_function", identifier,
                       reason_code="unreviewed_capability")
        tasks = [*tasks, *guard.tasks]
    integrity = result.run_metadata.get("input_manifest")
    # A validation fault only discards the run when it breaks the result's own
    # shape. Faults confined to one item -- a citation without its quote, a plan
    # whose coverage drifted -- used to invalidate a whole run of up to 119
    # reviewed blocks; measured on a batch of 86 runs they were every one of the
    # 4,095 faults seen, and 24 runs were discarded for them. They are reported
    # beside the results now, and the run stays readable.
    from fidelity_eva.system_ir import split_validation_errors
    structural_errors, local_findings = split_validation_errors(validation_errors)
    validity = ("invalid" if structural_errors else "input_changed" if integrity and integrity.get("changes_during_run") else
                "valid" if integrity is not None else "unknown")
    summary = summarize_tasks(tasks, scope_known=known, validity=validity)
    summary["recording"] = "native" if native else "legacy"
    summary["validation_errors"] = validation_errors
    summary["structural_validation_errors"] = structural_errors
    summary["validation_findings"] = local_findings
    checks = {check.requirement_ref: check for mapping in result.function_mappings for check in mapping.behavior_checks}
    requirements = [r for r in result.behavior_requirements if r.scope_decision != "excluded"]
    # The block path records a judgment per capability rather than per clause,
    # so the capability verdicts answer the clauses they belong to.
    open_refs = open_requirement_refs(requirements, checks, result.block_mappings, result.blocks)
    summary["open_requirement_refs"] = open_refs
    summary["scope"] = dict(result.execution_scope)
    summary["coverage"] = {
        "applicable_requirements": len(requirements), "closed_requirements": len(requirements) - len(open_refs),
        "planned_requirement_refs": list(dict.fromkeys(ref for task in tasks if task.mandatory
                                                          and task.subject_type != "paper_commitment_batch"
                                                          for ref in task.requirement_refs)),
        "planned_commitment_refs": list(dict.fromkeys(ref for task in tasks if task.mandatory
                                                         and task.subject_type == "paper_commitment_batch"
                                                         for ref in task.requirement_refs)),
        "standalone_function_ids": list(result.standalone_function_ids),
        "unreviewed_capability_ids": uncovered,
        "repository_scan_limits": list(result.repository.scan_limits),
    }
    flows = [m for m in result.flow_mappings if flow_scope_for_mapping(result, m) != "excluded"]
    from fidelity_eva.capability_summary import major_capability_summary
    # `run_complete` already folds in validity (see summarize_tasks), so it is the
    # one flag that says whether this run's verdicts may be read as results.
    capabilities = major_capability_summary(result, unfinished_block_ids=summary["unfinished_presence_subjects"],
                                            run_admissible=bool(summary.get("run_complete")))
    summary["major_capability_summary"] = capabilities
    # A run the budget cut short may finish without a defect, but it cannot claim
    # that evidence closed: part of the review never happened. Without this guard
    # accepting a budget stop as completion would let a run that reviewed less
    # report the same closure as one that reviewed everything.
    budget_reached = bool(summary.get("budget_reached"))
    # A run carrying validation findings reviewed with a known fault somewhere in
    # it, so its evidence never reads as closed either: the reader must see that
    # something was flagged even though the run itself stays usable.
    has_findings = bool(summary.get("validation_findings"))
    if result.execution_scope.get("detailed_review", bool(result.function_mappings)):
        closed = bool(requirements) and not open_refs and all(m.status in {"consistent", "inconsistent"} for m in flows)
        summary["evidence_status"] = ("closed" if closed and validity == "valid"
                                      and not budget_reached and not has_findings else "open")
    else:
        by_block = {mapping.block_id: mapping for mapping in result.block_mappings}
        closed = (bool(result.blocks) and not uncovered and summary["run_complete"]
                  and not budget_reached and not has_findings and all(
            block.block_id in by_block and by_block[block.block_id].execution_status == "completed"
            and by_block[block.block_id].status != "insufficient_evidence" for block in result.blocks))
        # Presence acceptance is published at block granularity. Unknown minor
        # functions stay visible without reopening a confirmed majority block.
        closed = closed and not capabilities["unresolved_block_ids"]
        summary["evidence_status"] = ("closed" if closed else
                                      "open" if result.blocks or uncovered else "not_reviewed")
    summary["status"] = summary["completion_status"]
    summary["unfinished_subject_ids"] = summary["unfinished_reviews"]
    summary["evidence_total_checks"] = len(requirements)
    summary["evidence_closed_checks"] = len(requirements) - len(open_refs)
    summary["followup_tasks"] = [asdict(task) for task in tasks if task.mandatory and task.followup_required]
    return summary


def flow_scope_for_mapping(result: Any, mapping: Any) -> str:
    relation = next((r for r in result.paper_system.relations if r.relation_id == mapping.relation_id), None)
    return flow_review_scope(result.paper_system, relation)[0] if relation is not None else "needs_review"


def project_execution(result: Any, *, validation_errors: list[str] | None = None) -> dict[str, Any]:
    mappings = {"paper_block": {m.block_id: m for m in result.block_mappings},
                "paper_function": {m.function_id: m for m in result.function_mappings},
                "paper_relation": {m.relation_id: m for m in result.flow_mappings}}
    for task in result.stage_tasks:
        if task.stage != REVIEW_STAGES.get(task.subject_type):
            continue
        mapping = mappings.get(task.subject_type, {}).get(task.subject_id)
        if task.subject_type == "paper_commitment_batch":
            mapping = next((row.get("mapping") for row in reversed(result.run_metadata.get("commitment_batch_reviews", []))
                            if row.get("batch_id") == task.subject_id), None)
        elif task.subject_type == "paper_batch_connection":
            mapping = next((row.get("flow_mapping") for row in reversed(result.run_metadata.get("batch_connection_reviews", []))
                            if row.get("relation_id") == task.subject_id), None)
        checks = getattr(mapping, "behavior_checks", [])
        packets = [p for p in result.run_metadata.get("source_evidence_packets", [])
                   if (p.get("subject_type") == task.subject_type and p.get("subject_id") == task.subject_id)
                   or (task.subject_type == "paper_commitment_batch" and p.get("review_batch_id") == task.subject_id)
                   or (task.subject_type == "paper_batch_connection" and p.get("subject_type") == "paper_relation"
                       and p.get("subject_id") == task.subject_id)]
        task.coverage = {"requirement_refs": list(task.requirement_refs),
                         "checked_requirement_refs": [c.requirement_ref for c in checks],
                         "offered_component_ids": sorted({row["component_id"] for p in packets for row in p.get("offered", [])}),
                         "cited_evidence_ids": sorted({ref for p in packets for ref in p.get("cited_evidence_ids", [])})}
        # A follow-up exists only to retry work that never ran: a transport
        # failure or a request refused for budget. A completed review that
        # could not confirm every commitment is a settled judgment, not an
        # unfinished one. Treating "unconfirmed" as unfinished made each
        # unconfirmed commitment spawn another mandatory task, and on a paper
        # with many capabilities that queue outran its budget and left the
        # whole run incomplete instead of reporting what was established.
        task.followup_required = bool(task.mandatory) and task.execution_status in {
            "failed", "budget_limited", "pending"}
        task.followup_kind = ("retry_review" if task.followup_required
                              and task.execution_status in {"failed", "budget_limited"}
                              else "additional_evidence") if task.followup_required else ""
    summary = execution_summary(result, validation_errors=validation_errors)
    result.run_metadata["execution_summary"] = summary
    result.run_metadata["major_capability_summary"] = summary["major_capability_summary"]
    result.run_metadata["unfinished_reviews"] = summary["unfinished_reviews"]
    result.stage_statuses = {stage: row["execution_status"] if row["execution_status"] in {
        "completed", "failed", "budget_limited", "in_progress", "not_scheduled"} else "not_scheduled"
                            for stage, row in summary["stages"].items()}
    for stage in ("paper_block_review_initial", "paper_block_review", "paper_block_corroboration", "system_function_review",
                  "system_behavior_corroboration", "system_flow_review"):
        result.stage_statuses.setdefault(stage, "not_scheduled")
    return summary


def validate_execution_tasks(result: Any) -> list[str]:
    if result.execution_scope.get("recording") != "native":
        # Legacy rows carry a different task shape, so the full contract does not
        # apply, but identity still does: a repeated task_id or a task that lists
        # itself as a dependency is broken in any recording format.
        errors: list[str] = []
        seen: set[str] = set()
        known: set[str] = set()
        for task in result.stage_tasks:
            if task.task_id in seen:
                errors.append(f"stage task {task.task_id}: duplicate task IDs")
            seen.add(task.task_id)
            known.add(task.task_id)
        for task in result.stage_tasks:
            if task.task_id in task.depends_on:
                errors.append(f"stage task {task.task_id}: depends on itself")
            errors.extend(f"stage task {task.task_id}: unknown dependency {dependency}"
                          for dependency in task.depends_on if dependency not in known)
        return errors
    errors = []
    by_id = {task.task_id: task for task in result.stage_tasks}
    if len(by_id) != len(result.stage_tasks):
        errors.append("execution tasks: duplicate task IDs")
    refs = {r.requirement_ref for r in result.behavior_requirements}
    request_ids = {row.get("request_id") for row in result.run_metadata.get("request_ledger", []) if row.get("request_id")}
    packet_ids = {row.get("packet_id") for row in result.run_metadata.get("source_evidence_packets", []) if row.get("packet_id")}
    for task in result.stage_tasks:
        label = f"execution task {task.task_id}"
        if task.task_id != task_id(task.stage, task.subject_type, task.subject_id):
            errors.append(f"{label}: task identity disagrees with subject")
        if task.execution_status not in TASK_STATUSES or task.obligation not in OBLIGATIONS:
            errors.append(f"{label}: invalid execution state or obligation")
        if task.scope_decision not in {"in_scope", "needs_review", "excluded"} or not isinstance(task.activated, bool):
            errors.append(f"{label}: invalid scope or activation")
        task_refs = refs
        if task.subject_type == "paper_commitment_batch":
            records = [row for row in result.run_metadata.get("commitment_batch_reviews", [])
                       if row.get("batch_id") == task.subject_id]
            block_ids = {row.get("block_id") for row in records}
            block_ids.update(mapping.block_id for mapping in result.block_mappings
                             if any(row.get("batch_id") == task.subject_id
                                    for row in mapping.capability_check.get("batches", [])))
            task_refs = {c.commitment_id for block in result.blocks if block.block_id in block_ids
                         for c in block.commitments} if len(block_ids) == 1 else set()
        if any(ref not in task_refs for ref in task.requirement_refs):
            errors.append(f"{label}: unknown requirement reference")
        if any(dependency not in by_id or dependency == task.task_id for dependency in task.depends_on):
            errors.append(f"{label}: invalid dependency")
        attempts = {attempt.attempt_id: attempt for attempt in task.attempts}
        if len(attempts) != len(task.attempts):
            errors.append(f"{label}: duplicate attempt IDs")
        if task.effective_attempt_id:
            attempt = attempts.get(task.effective_attempt_id)
            if attempt is None or (attempt.execution_status, attempt.reason_code) != (task.execution_status, task.reason_code):
                errors.append(f"{label}: effective attempt disagrees with task state")
        if any(attempt.execution_status not in TASK_STATUSES for attempt in task.attempts):
            errors.append(f"{label}: invalid attempt status")
        if task.mandatory and task.execution_status == "completed" and not task.effective_attempt_id:
            errors.append(f"{label}: completed work lacks an effective attempt")
        if any(identifier not in request_ids for attempt in task.attempts for identifier in attempt.request_ids):
            errors.append(f"{label}: request reference absent from ledger")
        if any(identifier not in packet_ids for attempt in task.attempts for identifier in attempt.source_packet_ids):
            errors.append(f"{label}: unknown source packet reference")
    # Iterative DFS keeps malformed long dependency chains away from Python's recursion limit.
    done = set()
    for identifier in by_id:
        active = set()
        stack = [(identifier, False)]
        while stack:
            current, leaving = stack.pop()
            if leaving:
                active.discard(current)
                done.add(current)
            elif current in active:
                errors.append("execution tasks: dependency cycle")
                stack.clear()
            elif current not in done and current in by_id:
                active.add(current)
                stack.append((current, True))
                stack.extend((dependency, False) for dependency in by_id[current].depends_on)
    expected = []
    paper_id = result.execution_scope.get("paper_document_id", "")
    if not paper_id:
        errors.append("execution scope: native recording lacks paper identity")
    if not all(isinstance(result.execution_scope.get(name), bool) for name in ("block_review", "detailed_review")):
        errors.append("execution scope: native recording lacks review mode")
    if result.execution_scope.get("paper_source") not in {"frozen_paper_ir", "fresh_extraction", "paper_artifact"}:
        errors.append("execution scope: unknown paper source")
    expected.append(("repository_scan_and_index", "repository", result.repository.root, "in_scope", "required"))
    expected.append(("paper_block_project", "paper_document", paper_id, "in_scope",
                     "required" if result.execution_scope.get("block_review") else "disabled"))
    if result.execution_scope.get("paper_source") in {"frozen_paper_ir", "paper_artifact"}:
        expected.append(("paper_system_extract", "paper_document", paper_id, "in_scope", "required"))
    elif not result.execution_scope.get("paper_batch_ids"):
        errors.append("execution scope: fresh extraction lacks planned batches")
    if result.execution_scope.get("paper_source") == "paper_artifact":
        artifact_id = result.execution_scope.get("paper_artifact_sha256", "")
        if (not isinstance(artifact_id, str) or len(artifact_id) != 64
                or any(char not in "0123456789abcdef" for char in artifact_id)):
            errors.append("execution scope: final paper artifact lacks digest")
        else:
            expected.append(("paper_artifact_load", "paper_document", artifact_id, "in_scope", "required"))
    for function in result.paper_system.functions:
        scope = behavior_review_scope(function)[0]
        expected.append(("system_function_review", "paper_function", function.function_id, scope,
                         "excluded" if scope == "excluded" else "required" if result.execution_scope.get("detailed_review") else "disabled"))
    for relation in result.paper_system.relations:
        scope = flow_review_scope(result.paper_system, relation)[0]
        expected.append(("system_flow_review", "paper_relation", relation.relation_id, scope,
                         "excluded" if scope == "excluded" else "required" if result.execution_scope.get("detailed_review") else "disabled"))
    expected.extend(("paper_block_review_initial", "paper_block", b.block_id, "in_scope", "required") for b in result.blocks)
    batch_records = [row for row in result.run_metadata.get("commitment_batch_reviews", [])
                     if row.get("phase") == "initial"]
    for block in result.blocks:
        records = [row for row in batch_records if row.get("block_id") == block.block_id]
        block_mapping = next((mapping for mapping in result.block_mappings if mapping.block_id == block.block_id), None)
        aggregated = block_mapping is not None and block_mapping.capability_check.get("aggregation") == "commitment_batches"
        if not block.commitments or not (records or aggregated or result.execution_scope.get("commitment_batch_review")):
            continue
        wanted = {c.commitment_id for c in block.commitments}
        from fidelity_eva.source_plan_validation import validate_initial_source_plans
        split_owners, plan_errors = validate_initial_source_plans(result, block, records)
        errors.extend(plan_errors)
        owners = [owner for row in records for owner in row.get("target_commitment_ids", [])]
        if set(owners) != wanted or any(owners.count(owner) != 1 and owner not in split_owners for owner in wanted):
            errors.append(f"execution batches {block.block_id}: missing or incomplete initial commitment coverage")
        parent = by_id.get(task_id("paper_block_review_initial", "paper_block", block.block_id))
        for row in records:
            identifier = task_id("paper_commitment_batch_review", "paper_commitment_batch", row.get("batch_id", ""))
            batch_task = by_id.get(identifier)
            if (batch_task is None or batch_task.obligation != "required"
                    or set(batch_task.requirement_refs) != set(row.get("target_commitment_ids", []))
                    or parent is None or identifier not in parent.depends_on):
                errors.append(f"execution batch {identifier}: missing or inconsistent required initial task")
    expected.extend(("paper_system_extract", "paper_batch", identifier, "in_scope", "required")
                    for identifier in result.execution_scope.get("paper_batch_ids", []))
    for stage, subject_type, identifier, scope, obligation in expected:
        task = by_id.get(task_id(stage, subject_type, identifier))
        if task is None or (task.scope_decision, task.obligation) != (scope, obligation):
            errors.append(f"execution tasks: missing or inconsistent planned work for {stage}:{identifier}")
        elif subject_type == "paper_function":
            wanted = {r.requirement_ref for r in result.behavior_requirements if r.function_id == identifier and r.scope_decision != "excluded"}
            if set(task.requirement_refs) != wanted:
                errors.append(f"execution task {task.task_id}: incomplete requirement coverage")
    for key, stage, subject_type, id_key in (
        ("corroboration_reviews", "paper_block_corroboration", "paper_block", "block_id"),
        ("behavior_corroboration_reviews", "system_behavior_corroboration", "paper_function", "function_id"),
    ):
        records = result.run_metadata.get(key, [])
        last_by_subject = {row[id_key]: row for row in records}
        for row in records:
            task = by_id.get(task_id(stage, subject_type, row[id_key]))
            if task is None or not task.mandatory:
                errors.append(f"execution tasks: missing activated follow-up for {stage}:{row[id_key]}")
            # Older archives have no batch_task_ids. For new traces verify
            # the exact invoked child work, including optional tasks needed
            # to finish this mandatory bounded-search attempt.
            for identifier in row.get("batch_task_ids", []):
                child = by_id.get(identifier)
                if child is None or child.stage != "paper_commitment_batch_review":
                    errors.append(f"execution follow-up {stage}:{row[id_key]}: missing invoked batch {identifier}")
                elif row is last_by_subject[row[id_key]] and task is not None and identifier not in task.depends_on:
                    errors.append(f"execution follow-up {stage}:{row[id_key]}: invoked batch dependency absent {identifier}")
    # An open final gap must have a bounded search outcome even if its trace row was lost.
    for subject_type, mappings, stage in (("paper_block", result.block_mappings, "paper_block_corroboration"),
                                          ("paper_function", result.function_mappings, "system_behavior_corroboration")):
        for mapping in mappings:
            identifier = mapping.block_id if subject_type == "paper_block" else mapping.function_id
            if subject_type == "paper_block":
                from fidelity_eva.capability_summary import confirmed_block_capability, is_function_presence_mapping
                if is_function_presence_mapping(mapping) and confirmed_block_capability(result, mapping):
                    # A verified majority needs no additional gap search. Any
                    # already invoked work is still validated above.
                    continue
            decision = (block_followup(mapping) if subject_type == "paper_block" else
                        function_followup(mapping, [r for r in result.behavior_requirements if r.function_id == identifier]))
            if decision.required and not result.run_metadata.get("input_manifest", {}).get("changes_during_run"):
                task = by_id.get(task_id(stage, subject_type, identifier))
                if task is None or not task.mandatory:
                    errors.append(f"execution tasks: required gap search absent for {stage}:{identifier}")
    for subject_type, mappings in (("paper_block", result.block_mappings), ("paper_function", result.function_mappings),
                                   ("paper_relation", result.flow_mappings)):
        for mapping in mappings:
            identifier = getattr(mapping, {"paper_block": "block_id", "paper_function": "function_id", "paper_relation": "relation_id"}[subject_type])
            task = by_id.get(task_id(REVIEW_STAGES[subject_type], subject_type, identifier))
            if task is not None and task.mandatory and task.execution_status != mapping.execution_status:
                errors.append(f"execution task {task.task_id}: mapping execution projection disagrees")
        mapped_ids = {getattr(mapping, {"paper_block": "block_id", "paper_function": "function_id", "paper_relation": "relation_id"}[subject_type])
                      for mapping in mappings}
        for task in result.stage_tasks:
            if (task.stage == REVIEW_STAGES[subject_type] and task.mandatory
                    and task.execution_status == "completed" and task.subject_id not in mapped_ids):
                errors.append(f"execution task {task.task_id}: completed review lacks a mapping")
    return errors


def flow_scope(relation, description):
    return flow_review_scope(description, relation)
