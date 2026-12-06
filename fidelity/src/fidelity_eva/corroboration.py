"""Review phases operate on one explicit run context and shared budgets."""
from __future__ import annotations
import time
from datetime import datetime, timezone, timedelta
import hashlib
from typing import Any
from fidelity_eva import system_fidelity
from fidelity_eva.system_materials import MAX_SELECTED_COMPONENTS
from fidelity_eva.models import to_plain
from fidelity_eva.llm.client import LLMCallError, LLMBudgetError
from fidelity_eva.llm.service import LLMInputTokenBudget
from fidelity_eva.progress import stage
from fidelity_eva.review_scheduler import _request_context, _failed_task_usage, _review_tasks
from fidelity_eva.review_policy import block_followup, function_followup
from fidelity_eva.execution_state import flow_scope, failure_reason
from fidelity_eva.evidence_followup import (
    block_evidence_plan, corroboration_packet_rows, restore_block_sources, retain_offered_windows,
)
CORROBORATION_SOURCE_CHARS = 120_000
CORROBORATION_COMPONENT_CHARS = 10_000
MAX_FLOW_COMPONENTS = 8
#: How many of the block's paper functions name their own search branch in a
#: re-review. Bounded so the stage list stays near the missing_stages cap.
MAIN_GAP_PAPER_FUNCTIONS = 4


def _search_terms(search: dict[str, Any]) -> set[str]:
    """The gap vocabulary a search ran on, for file rows' topic windows."""
    return (set(search.get("terms") or ()) | set(search.get("statement_terms") or ())
            | set(search.get("block_terms") or ()))


def _revisit_commitments(mapping: Any) -> list[str]:
    """Carry the initial review's open commitments into its re-review.

    A corroboration re-review sees new material and a fresh verdict slot; the
    follow-up must answer the original questions instead of quietly switching
    to whichever capability the new material confirms most easily. Both
    accepted and rejected candidate gaps stay listed: new source may prove a
    rejected candidate wrong, or prove an accepted one actually provided.
    """
    commitments: list[str] = []
    for check in mapping.core_gap_checks or []:
        if not isinstance(check, dict):
            continue
        gap = check.get("gap")
        if not isinstance(gap, str) or not gap.strip():
            continue
        loss = check.get("capability_loss") or check.get("explanation") or ""
        paper = check.get("paper_evidence_id") or ""
        note = "" if check.get("validation_status") == "accepted" else " (initial validation failed; candidate only)"
        text = f"[{paper}] {gap.strip()}" + (f" — {str(loss).strip()}" if str(loss).strip() else "") + note
        commitments.append(text[:320])
    for stage_name in mapping.missing_stages or []:
        if isinstance(stage_name, str) and stage_name.strip():
            commitments.append(stage_name.strip()[:320])
    questions = (mapping.capability_check or {}).get("open_questions") if isinstance(mapping.capability_check, dict) else None
    for question in questions or []:
        if isinstance(question, str) and question.strip():
            commitments.append(f"Unresolved question: {question.strip()[:240]}")
    # The structured links an unconfirmed verdict could not establish travel
    # the same way: the re-review must answer these specific questions instead
    # of the block's broad vocabulary.
    for question in mapping.unresolved or []:
        if isinstance(question, str) and question.strip():
            commitments.append(f"Unresolved question: {question.strip()[:240]}")
    unique = list(dict.fromkeys(commitments))
    return unique[:8]


def _main_gap_statements(mapping: Any, functions: list[Any]) -> list[str]:
    """Direct the search at the block's one main gap, in paper terms.

    The verdict's own unresolved links and the main execution questions lead:
    they are the most specific account of the missing connection, and the cap
    below must never be spent on paper wording while a named link goes
    unsought. A rejected claim's observed behavior follows -- the operations
    it names are the rows whose implementations the review could not read.
    The structured operation follows -- it names the missing behavior -- and
    the block's paper functions come after, each with its own branch so no
    single capability's wording spends the shortlist while another's producer
    stays unsought. The paper-worded statements keep the lexical search in
    the paper's vocabulary; detail notes stay out, since they name side
    questions and a shortlist spent on them leaves the main capability's
    producer unfound.
    """
    if mapping.status != "insufficient_evidence":
        return []
    check = mapping.capability_check if isinstance(mapping.capability_check, dict) else {}
    statements: list[str] = []
    for question in (mapping.unresolved or [])[:3]:
        if isinstance(question, str) and question.strip():
            statements.append(question.strip()[:400])
    # A rejected claim is never published, but it still describes the
    # operations the review saw and could not connect. Its observed behavior
    # is the search's own lead: the rows it names are the ones whose
    # implementations the review could not read.
    for item in (mapping.core_gap_checks or [])[:2]:
        if not isinstance(item, dict) or item.get("validation_status") != "rejected":
            continue
        if item.get("responsibility") == "external":
            continue
        observed = item.get("observed_behavior")
        if isinstance(observed, str) and observed.strip():
            statements.append(observed.strip()[:400])
    questions = check.get("open_questions")
    for question in (questions if isinstance(questions, list) else [])[:2]:
        if isinstance(question, str) and question.strip():
            statements.append(question.strip()[:400])
    operation = check.get("operation")
    if isinstance(operation, str) and operation.strip():
        statements.append(operation.strip()[:400])
    paper_id = check.get("paper_evidence_id")
    tagged = [item for item in functions
              if isinstance(paper_id, str) and paper_id
              and paper_id in (getattr(item, "evidence_ids", None) or [])]
    for item in (tagged or functions)[:MAIN_GAP_PAPER_FUNCTIONS]:
        parts = [getattr(item, "name", ""),
                 *(getattr(item, "main_behavior", None) or [])[:1],
                 *(getattr(item, "outputs", None) or [])[:2]]
        text = "; ".join(part for part in parts if isinstance(part, str) and part.strip())
        if text:
            statements.append(text[:400])
    return statements[:7]


def _trace_starts(mapping: Any, offered: list[dict[str, Any]]) -> list[str]:
    """Order the reviewed rows a search may continue tracing from.

    The verdict's own citations and execution locations are the rows the
    disputed behavior was last seen in, so they lead; rows whose locator
    matches a cited location follow, then every other delivered row in
    delivery order. Constructors keep their place as context but sink below
    the rows that carry the behavior: an initializer is often the only
    same-module neighbour in the packet, and when it leads, the tracing
    budget is spent re-reading the wrapper instead of following the
    implementation behind it. The order is what the search consumes first,
    not a filter -- an already delivered row is still a starting point for
    its own call relations.
    """
    refs = [*((mapping.capability_check or {}).get("code_references") or [])]
    refs.extend(ref for check in mapping.core_gap_checks or [] for ref in check.get("code_references", []))
    cited = [ref.get("component_id") for ref in refs if isinstance(ref, dict)
             and isinstance(ref.get("component_id"), str)]
    labels = [*(mapping.entry_points or []), *(mapping.code_locations or [])]
    located = [row["component_id"] for row in offered
               if any(row["locator"] in label for label in labels)]
    ordered = list(dict.fromkeys([*cited, *located, *(row["component_id"] for row in offered)]))
    by_id = {row["component_id"]: row for row in offered}

    def constructor(identifier: str) -> bool:
        leaf = str((by_id.get(identifier) or {}).get("symbol") or "").rsplit(".", 1)[-1]
        return leaf in {"__init__", "constructor", "__new__"}

    return [identifier for identifier in ordered if not constructor(identifier)] + [
        identifier for identifier in ordered if constructor(identifier)
    ]


def _prior_evidence_components(mapping: Any, offered: list[dict[str, Any]]) -> list[str]:
    """Rows a verdict's claims rested on, structured refs first.

    The entry points, execution locations and evidence references a review
    cited are the components its verdict stands on; a later verdict that
    overturns it must account for the same rows.
    """
    identifiers: list[str] = []
    refs = list((mapping.capability_check or {}).get("code_references", []))
    refs.extend(ref for check in mapping.core_gap_checks or []
                for ref in check.get("code_references", []))
    identifiers.extend(ref.get("component_id") for ref in refs if isinstance(ref, dict))
    labels = [*(mapping.entry_points or []), *(mapping.code_locations or [])]
    identifiers.extend(row["component_id"] for row in offered
                       if any(row["locator"] in label for label in labels))
    return [identifier for identifier in dict.fromkeys(identifiers)
            if isinstance(identifier, str) and identifier]


def _cross_check_components(mapping: Any, revisited: Any, prior_rows: list[dict[str, Any]],
                            current_rows: list[dict[str, Any]]) -> list[str]:
    """Prior evidence a revised verdict never addressed.

    A re-review may correct the earlier verdict with new evidence, but it may
    not silently discard the evidence that verdict relied on. When the revised
    verdict cites none of those rows -- the material loss or an unnoticed
    elsewhere-passer once flipped a read capability to missing this way -- one
    directed round brings them back for the cross-check. `prior_rows` is the
    material the original verdict read; `current_rows` is the latest delivered
    packet, the only witness for what the revised verdict could cite.
    """
    if revisited.execution_status != "completed":
        return []
    if revisited.status not in {"partially_implemented", "not_found", "insufficient_evidence"}:
        return []
    prior = _prior_evidence_components(mapping, prior_rows)
    if not prior:
        return []
    addressed = set(_prior_evidence_components(revisited, current_rows))
    return [identifier for identifier in prior if identifier not in addressed]



def phase_budget_blocked(ctx, subject_type, subject_id, phases):
    checkpoint = getattr(ctx.service, "checkpoint_store", None)
    if checkpoint is not None and checkpoint.can_replay(subject_type, subject_id, phases):
        return False
    return bool(ctx.service.run_budget_blocked())

def retry_blocks(ctx):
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
    block_error = ctx.block_error
    retry_seconds = stage_seconds.get("paper_block_review_retry", 0.0)
    # A gateway hiccup must not decide a verdict: retry the blocks that
    # did not complete, with a pause so a throttled channel recovers.
    for pass_index, pause in enumerate(ctx.retry_pauses, start=1):
        if pass_index in ctx.retry_log:
            continue
        unfinished = [
            block for block in blocks
            if reviewed_blocks[block.block_id].execution_status != "completed"
        ]
        checkpoint = getattr(service, "checkpoint_store", None)
        if checkpoint is not None:
            unresolved = {row["context"].get("subject_id") for row in checkpoint.records() if row["state"] == "started"}
            unfinished = [block for block in unfinished if block.block_id not in unresolved]
        if not unfinished:
            break
        if service.run_budget_blocked() and not (checkpoint is not None and any(
            checkpoint.can_replay("paper_block", block.block_id, {"retry"}) for block in unfinished)):
            issues.append("block review retries stopped by the shared run budget")
            break
        issues.append(
            f"block review pass {pass_index} left {len(unfinished)} block(s) "
            f"unfinished; retrying after {pause:g}s: "
            + ", ".join(block.block_id for block in unfinished)
        )
        retry_started = time.perf_counter()
        delay = max(0.0, ctx.retry_ready_at - time.monotonic()) if ctx.retry_ready_at is not None else pause
        if delay:
            time.sleep(delay)
        with stage(f"paper_block_review.retry{pass_index}", progress):
            retried = _review_tasks(
                {block.block_id: block_inputs[block.block_id] for block in unfinished},
                service.assess_paper_block, block_error,
                subject_type="paper_block", max_workers=worker_count,
                usages=usages, task_usages=task_usages, issues=issues,
                review_phase="retry", round_index=pass_index,
            )
        reviewed_blocks.update(retried)
        ctx.retry_log.append(pass_index)
        next_pause = ctx.retry_pauses[pass_index] if pass_index < len(ctx.retry_pauses) else 0.0
        ctx.retry_ready_at = time.monotonic() + next_pause
        ctx.retry_ready_utc = (datetime.now(timezone.utc) + timedelta(seconds=next_pause)).isoformat()
        retry_seconds += time.perf_counter() - retry_started
        stage_seconds["paper_block_review_retry"] = retry_seconds
        result.block_mappings = [reviewed_blocks[block.block_id] for block in blocks]
        if ctx.checkpoint_hook is not None:
            ctx.checkpoint_hook(f"block_retry_pass{pass_index}")
    stage_seconds["paper_block_review_retry"] = retry_seconds

def corroborate_blocks(ctx):
    if getattr(ctx.config, "retrieval_mode", "legacy") == "agent":
        from fidelity_eva.retrieval_agent import corroborate_agent_blocks
        return corroborate_agent_blocks(ctx)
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
    # A missing or unconfirmed capability must not rest on the
    # first shortlist: retrieval ranks candidates by the paper's words, so
    # an implementation whose names differ from them never reaches the
    # review, and a partial verdict would call existing code absent. Before
    # the verdict stands, search the whole repository for the behaviors the
    # review named missing and review the block again with any source the
    # search surfaces.
    reopened = [
        block for block in blocks
        if block_followup(reviewed_blocks[block.block_id]).required
    ]
    if reopened:
        mark = time.perf_counter()
        with stage("paper_block_review.corroboration", progress):
            for block in reopened:
                mapping = reviewed_blocks[block.block_id]
                followup = {
                    "block_id": block.block_id, "phase": "corroboration",
                    "initial_mapping": to_plain(mapping),
                    "initial_verdict": mapping.status,
                    "execution_status": "in_progress", "review_state": "incomplete",
                }
                corroboration_records.append(followup)
                with execution.followup("paper_block_corroboration", "paper_block", block.block_id, followup):
                    followup_started = time.perf_counter()
                    if phase_budget_blocked(ctx, "paper_block", block.block_id, {"material_selection", "corroboration"}):
                        followup.update(execution_status="budget_limited", reason="run_budget_blocked", reason_code=service.run_budget_reason_code(),
                                        elapsed_seconds=time.perf_counter() - followup_started)
                        continue
                    # Rejected claims remain retrieval hints, never published gaps.
                    search_gaps = list(dict.fromkeys([*mapping.missing_stages, *(
                        check["gap"] for check in mapping.core_gap_checks
                        if check.get("validation_status") == "rejected"
                        and check.get("responsibility") != "external"
                        and isinstance(check.get("gap"), str)
                    )]))
                    revisit_commitments = _revisit_commitments(mapping)
                    block_functions = [item for item in paper_system.functions
                                       if item.function_id in block.function_ids]
                    open_statements = _main_gap_statements(mapping, block_functions)
                    named = "; ".join([*search_gaps, *open_statements][:4]) or (
                        "the unconfirmed block capability"
                        if mapping.status == "insufficient_evidence" else "the missing behavior"
                    )
                    block_rows = block_inputs[block.block_id][3]
                    packets = [packet for packet in service.source_packet_records()
                               if packet["subject_type"] == "paper_block" and packet["subject_id"] == block.block_id]
                    offered = packets[-1]["offered"] if packets else []
                    evidence_plan = block_evidence_plan(mapping, offered, block_rows)
                    followup["evidence_plan"] = evidence_plan
                    followup["revisit_commitments"] = revisit_commitments
                    # The record keeps everything the search was told: the
                    # complete gap list it works on -- display may shorten it,
                    # the diagnostic record may not -- and the ordered tracing
                    # starts the call-relation passes will consume first.
                    followup["main_gap"] = [*search_gaps, *open_statements]
                    trace_starts = _trace_starts(mapping, offered)
                    followup["trace_starts"] = [
                        next((f"{row['path']}:{row['symbol'] or row['locator']}"
                              for row in offered if row["component_id"] == identifier), identifier)
                        for identifier in trace_starts
                    ]
                    followup["seen_components"] = [
                        str(row.get("locator") or row.get("path", "")) for row in offered
                    ]
                    restore_existing = evidence_plan["action"] in {"restore_source", "repair_quote"}
                    search_needed = evidence_plan["action"] != "repair_quote"
                    candidates, search = ([], {"searched": 0, "strategy": evidence_plan["action"]}) if not search_needed else system_fidelity.corroborate_missing_behavior(
                        repository,
                        block_functions,
                        search_gaps,
                        {row[0].component_id for row in block_rows},
                        max_candidates=system_fidelity.corroboration_candidate_limit(
                            indexed_components,
                        ),
                        extra_statements=open_statements,
                        anchor_component_ids=trace_starts,
                    )
                    followup["search"] = search
                    if llm_config.llm_corroboration and search_needed:
                        execution.plan("corroboration_material_selection", "paper_block", block.block_id, obligation="optional")
                        execution.begin("corroboration_material_selection", "paper_block", block.block_id)
                        with _request_context(service, "paper_block", block.block_id, "material_selection"):
                            selected, selection_usage, selection_record, selection_issues = (
                                service.select_corroboration_materials(
                                    block, paper_system.functions, mapping, repository,
                                    {row[0].component_id for row in block_rows},
                                )
                            )
                        execution.finish("corroboration_material_selection", "paper_block", block.block_id, selection_record.get("execution_status", "unknown"), phase="material_selection", round_index=1)
                        followup["material_selection_status"] = selection_record.get("execution_status")
                        usages.extend(selection_usage)
                        task_usages.extend({
                            "subject_type": "paper_block_material_selection",
                            "subject_id": block.block_id, "usage": to_plain(item),
                        } for item in selection_usage)
                        issues.extend(f"{block.block_id}: {item}" for item in selection_issues)
                        selection_record["lexical_component_ids"] = [c.component_id for c in candidates]
                        # Alternate the two discovery branches so model picks
                        # have room even when lexical retrieval filled its cap.
                        merged = []
                        merged_ids: set[str] = set()
                        for index in range(max(len(selected), len(candidates))):
                            for branch in (selected, candidates):
                                if index < len(branch) and branch[index].component_id not in merged_ids:
                                    merged.append(branch[index])
                                    merged_ids.add(branch[index].component_id)
                        candidates = merged[:system_fidelity.corroboration_candidate_limit(indexed_components)]
                        selection_record["merged_component_ids"] = [c.component_id for c in candidates]
                        material_selection_records.append(selection_record)
                    if not candidates and not restore_existing:
                        followup.update(execution_status="completed", review_state="bounded_search_exhausted",
                                        reason="no_new_candidate", search=search,
                                        elapsed_seconds=time.perf_counter() - followup_started)
                        issues.append(
                            f"{block.block_id}: the {mapping.status} verdict named {named}; a search "
                            f"of {search['searched']} source components surfaced no candidate for it, "
                            "so the verdict stands"
                        )
                        continue
                    rows = execution_rows([component.component_id for component in candidates],
                                          "paper_block_corroboration", block.block_id,
                                          CORROBORATION_COMPONENT_CHARS,
                                          topic_terms=_search_terms(search)) if candidates else []
                    if restore_existing:
                        restored = restore_block_sources(ctx.retriever, block_rows, evidence_plan)
                        restored_by_id = {row[0].component_id: row for row in restored}
                        selected_ids = {row[0].component_id for row in rows}
                        rows = [restored_by_id.get(row[0].component_id, row) for row in rows]
                        rows.extend(row for row in restored if row[0].component_id not in selected_ids)
                    if not rows:
                        followup.update(execution_status="failed", reason="source_unreadable",
                                        elapsed_seconds=time.perf_counter() - followup_started)
                        issues.append(
                            f"{block.block_id}: corroboration candidates could not be read; "
                            "the verdict stands"
                        )
                        continue
                    round_one_packet: list[tuple[Any, Any, Any]] = []
                    try:
                        with _request_context(service, "paper_block", block.block_id, "corroboration", 1):
                            packet_rows, packet_preferred = corroboration_packet_rows(
                                rows, block_rows, evidence_plan,
                            )
                            # The newly read gap-directed source leads the
                            # packet; previously offered rows keep a claim
                            # only through the plan's context list.
                            round_one_packet = retain_offered_windows(
                                packet_rows, offered,
                                [*evidence_plan["restore_component_ids"],
                                 *(evidence_plan.get("file_topic_ids") or ())]
                                if restore_existing else (),
                            )
                            revisited, usage, revisit_issues = service.assess_paper_block(
                                block, paper_system.functions, paper_system.evidence,
                                round_one_packet,
                                max_source_chars=CORROBORATION_SOURCE_CHARS,
                                preferred_component_ids=packet_preferred,
                                prior_unresolved=revisit_commitments,
                            )
                    except LLMCallError as exc:
                        followup.update(execution_status="budget_limited" if isinstance(exc, LLMBudgetError) else "failed",
                                        error=str(exc)[:500], reason_code=failure_reason(exc), reason="review_failed",
                                        elapsed_seconds=time.perf_counter() - followup_started)
                        failed_record = {"subject_type": "paper_block_corroboration",
                                         "subject_id": block.block_id, "phase": "corroboration",
                                         "execution_status": followup["execution_status"], "error": str(exc)[:500]}
                        _failed_task_usage(exc, usages, failed_record)
                        task_usages.append(failed_record)
                        issues.append(
                            f"{block.block_id}: corroboration review failed ({str(exc)[:300]}); "
                            "the first verdict stands"
                        )
                        continue
                    usages.append(usage)
                    task_usages.append({
                        "subject_type": "paper_block_corroboration",
                        "subject_id": block.block_id,
                        "usage": to_plain(usage),
                    })
                    issues.extend(f"{block.block_id}: {item}" for item in revisit_issues)
                    if revisited.execution_status != "completed":
                        followup.update(execution_status=revisited.execution_status, reason="review_incomplete",
                                        elapsed_seconds=time.perf_counter() - followup_started)
                        issues.append(
                            f"{block.block_id}: corroboration review did not complete; "
                            "the first verdict stands"
                        )
                        continue
                    reviewed_blocks[block.block_id] = revisited
                    followup.update(execution_status="completed", final_verdict=revisited.status,
                                    evidence_ids=list(revisited.evidence_ids),
                                    elapsed_seconds=time.perf_counter() - followup_started,
                                    review_state="recovered" if followup.get("material_selection_status") == "failed" else "completed")
                    added = ", ".join(component.symbol for component, _, _ in rows)
                    if revisited.status == mapping.status:
                        issues.append(
                            f"{block.block_id}: bounded corroboration for {named} supplied "
                            f"{len(rows)} component(s) ({added}); the verdict still reads "
                            f"{revisited.status}"
                        )
                    else:
                        issues.append(
                            f"{block.block_id}: bounded corroboration for {named} supplied "
                            f"{len(rows)} component(s) ({added}) and the verdict was revised "
                            f"from {mapping.status} to {revisited.status}"
                        )
                    # A revised verdict may correct the earlier reading with new
                    # evidence, but it may not silently drop the evidence that
                    # reading rested on: one directed round leads with the rows
                    # the revised verdict never addressed, together with the
                    # rows its verdict still rests on, and asks what they do.
                    # The latest delivered packet is the witness for both: a
                    # restored body must not regress to the first packet's
                    # truncation, and citations to newly discovered entries
                    # only resolve against the material the revised round read.
                    latest_packets = [packet for packet in service.source_packet_records()
                                      if packet["subject_type"] == "paper_block"
                                      and packet["subject_id"] == block.block_id]
                    round_one_offered = latest_packets[-1]["offered"] if latest_packets else offered
                    cross_ids = _cross_check_components(mapping, revisited, offered, round_one_offered)
                    if cross_ids and not phase_budget_blocked(ctx, "paper_block", block.block_id, {"cross_check"}):
                        round_one_rows = {component.component_id: (component, source, evidence)
                                          for component, source, evidence in round_one_packet}
                        # The previous round's own proof keeps its place: a
                        # packet that reconciles one row while losing the
                        # path the standing verdict depends on just moves the
                        # unconfirmed question around. Restored windows are
                        # kept as delivered, not regressed to the first packet.
                        relied_ids = _prior_evidence_components(revisited, round_one_offered)
                        lead_ids = list(dict.fromkeys([*cross_ids, *relied_ids]))
                        lead_rows = []
                        for identifier in lead_ids:
                            row = round_one_rows.get(identifier)
                            if row is None:
                                row = next((item for item in block_rows
                                            if item[0].component_id == identifier), None)
                            if row is not None:
                                lead_rows.append(row)
                        missing_leads = [identifier for identifier in cross_ids
                                         if identifier not in {row[0].component_id for row in lead_rows}]
                        if missing_leads:
                            lead_rows.extend(execution_rows(missing_leads, "paper_block_cross_check",
                                                            block.block_id, CORROBORATION_COMPONENT_CHARS,
                                                            topic_terms=_search_terms(search)))
                        cross_starts = _trace_starts(revisited, round_one_offered)
                        fresh, cross_search = system_fidelity.corroborate_missing_behavior(
                            repository, block_functions, revisited.missing_stages,
                            {row[0].component_id for row in [*block_rows, *rows]},
                            max_candidates=system_fidelity.corroboration_candidate_limit(indexed_components),
                            extra_statements=[*revisited.missing_stages,
                                              *_main_gap_statements(revisited, block_functions)],
                            anchor_component_ids=cross_starts,
                        )
                        fresh_rows = execution_rows([component.component_id for component in fresh],
                                                    "paper_block_cross_check", block.block_id,
                                                    CORROBORATION_COMPONENT_CHARS,
                                                    topic_terms=_search_terms(cross_search))
                        labels = [next((f"{row['path']}:{row['symbol'] or row['locator']}"
                                        for row in offered if row["component_id"] == identifier),
                                       identifier) for identifier in cross_ids]
                        commitments = [
                            *_revisit_commitments(revisited),
                            "Evidence the earlier verdict relied on that this verdict does not cite: "
                            + "; ".join(labels)
                            + ". Show what it does for the disputed capability, or show the promised "
                              "capability executes elsewhere; the denial cannot rest on its absence "
                              "from the cited rows alone.",
                        ]
                        lead_row_ids = {row[0].component_id for row in lead_rows}
                        packet = retain_offered_windows(
                            [*lead_rows, *fresh_rows,
                             *(row for row in round_one_packet
                               if row[0].component_id not in lead_row_ids)],
                            round_one_offered, (),
                        )
                        try:
                            with _request_context(service, "paper_block", block.block_id, "cross_check", 1):
                                crossed, cross_usage, cross_issues = service.assess_paper_block(
                                    block, paper_system.functions, paper_system.evidence, packet,
                                    max_source_chars=CORROBORATION_SOURCE_CHARS,
                                    preferred_component_ids=[*lead_ids,
                                                             *(component.component_id for component in fresh)],
                                    prior_unresolved=commitments,
                                )
                        except LLMCallError as exc:
                            followup["cross_check"] = {"component_ids": cross_ids, "labels": labels,
                                                       "execution_status": "failed", "error": str(exc)[:300]}
                            issues.append(
                                f"{block.block_id}: the cross-check round failed ({str(exc)[:200]}); "
                                "the revised verdict stands"
                            )
                        else:
                            usages.append(cross_usage)
                            task_usages.append({
                                "subject_type": "paper_block_cross_check",
                                "subject_id": block.block_id, "usage": to_plain(cross_usage),
                            })
                            issues.extend(f"{block.block_id}: {item}" for item in cross_issues)
                            followup["cross_check"] = {
                                "component_ids": cross_ids, "labels": labels,
                                "search": cross_search, "outcome": crossed.status,
                                "execution_status": crossed.execution_status,
                                "trace_starts": [
                                    next((f"{row['path']}:{row['symbol'] or row['locator']}"
                                          for row in round_one_offered if row["component_id"] == identifier),
                                         identifier)
                                    for identifier in cross_starts
                                ],
                            }
                            if crossed.execution_status == "completed":
                                reviewed_blocks[block.block_id] = crossed
                                followup.update(final_verdict=crossed.status,
                                                evidence_ids=list(crossed.evidence_ids))
                                if crossed.status != revisited.status:
                                    issues.append(
                                        f"{block.block_id}: the cross-check round led with evidence the revised "
                                        f"verdict had not cited ({', '.join(labels)}) and the verdict was revised "
                                        f"from {revisited.status} to {crossed.status}"
                                    )
                                else:
                                    issues.append(
                                        f"{block.block_id}: the cross-check round led with evidence the revised "
                                        f"verdict had not cited ({', '.join(labels)}) and the verdict still reads "
                                        f"{crossed.status}"
                                    )
                            else:
                                issues.append(
                                    f"{block.block_id}: the cross-check review did not complete; "
                                    "the revised verdict stands"
                                )
        stage_seconds["paper_block_review_corroboration"] = time.perf_counter() - mark
    result.block_mappings = [reviewed_blocks[block.block_id] for block in blocks]
    stage_seconds["paper_block_review"] = stage_seconds.get("paper_block_review_initial", 0.0) + stage_seconds.get("paper_block_review_retry", 0.0) + stage_seconds.get("paper_block_review_corroboration", 0.0)
    if ctx.retry_log:
        stage_seconds.setdefault("paper_block_review_retry", 0.0)

def corroborate_functions(ctx, *, first_only=False):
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
    followup_started = time.perf_counter()
    followup_budget = ctx.followup_budget
    for function in sorted(paper_system.functions, key=lambda function: system_fidelity.behavior_review_scope(function)[0] != "in_scope"):
        initial = reviewed_functions[function.function_id]
        requirements = system_fidelity.requirements_for_function(result.behavior_requirements, function.function_id)
        decision = function_followup(initial, requirements)
        gaps = [item for item in initial.behavior_checks if item.requirement_ref in decision.requirement_refs]
        source_search_deferred = decision.first_review
        if source_search_deferred != first_only:
            continue
        if decision.action == "stop":
            continue
        material_phase = "first_source_material_selection" if source_search_deferred else "behavior_material_selection"
        review_phase = "first_source_review" if source_search_deferred else "behavior_corroboration"
        questions = list(dict.fromkeys(question for item in gaps for question in item.open_questions))
        rows = function_candidates[function.function_id]
        existing = {row[0].component_id for row in rows}
        candidates, search = system_fidelity.corroborate_missing_behavior(
            repository, [function], questions, existing, max_candidates=8,
        )
        runtime_ids = list(dict.fromkeys(path["target_component_id"]
                      for dependency in dependency_records
                      if dependency["subject_type"] == "paper_function" and dependency["subject_id"] == function.function_id
                      for path in dependency.get("omitted_paths", [])
                      if path["reason"] == "literal_runtime_source_reference" and path["target_component_id"] not in existing))[:8]
        reopened = [component_by_id[identifier] for identifier in runtime_ids if identifier in component_by_id]
        candidates = list({component.component_id: component for component in [*reopened, *candidates]}.values())[:8]
        search["reopened_runtime_component_ids"] = runtime_ids
        record = {"function_id": function.function_id, "initial_mapping": to_plain(initial),
                  "requirement_refs": list(decision.requirement_refs), "search": search,
                  "phase": review_phase, "first_review": source_search_deferred,
                  "execution_status": "completed", "review_state": "bounded_search_exhausted"}
        behavior_followups.append(record)
        with execution.followup("system_behavior_corroboration", "paper_function", function.function_id, record):
            if phase_budget_blocked(ctx, "paper_function", function.function_id, {material_phase, review_phase}):
                record.update(execution_status="budget_limited", review_state="incomplete", reason="run_budget_blocked", reason_code=service.run_budget_reason_code())
                continue
            if llm_config.llm_corroboration:
                execution.plan("corroboration_material_selection", "paper_function", function.function_id, obligation="optional")
                execution.begin("corroboration_material_selection", "paper_function", function.function_id)
                with _request_context(service, "paper_function", function.function_id, material_phase, 1):
                    selected, selection_usage, selection_record, selection_issues = service.select_function_corroboration_materials(
                        function, requirements, gaps, initial, repository, existing,
                    )
                execution.finish("corroboration_material_selection", "paper_function", function.function_id, selection_record.get("execution_status", "unknown"), phase=material_phase, round_index=1)
                record["material_selection_status"] = selection_record["execution_status"]
                usages.extend(selection_usage)
                task_usages.extend({"subject_type": "paper_function_material_selection", "subject_id": function.function_id,
                                    "phase": material_phase, "usage": to_plain(item)} for item in selection_usage)
                issues.extend(f"{function.function_id}: {item}" for item in selection_issues)
                selection_record["lexical_component_ids"] = [item.component_id for item in candidates if item not in reopened]
                merged = list(reopened)
                for index in range(max(len(selected), len(candidates))):
                    for branch in (selected, candidates):
                        if index < len(branch):
                            merged.append(branch[index])
                # The ceiling follows the selection cap rather than a private 8,
                # so raising what the model may choose cannot leave this path
                # truncating to a number nothing documents.
                candidates = list({item.component_id: item for item in merged}.values())[
                    :MAX_SELECTED_COMPONENTS]
                selection_record["merged_component_ids"] = [item.component_id for item in candidates]
                material_selection_records.append(selection_record)
                search["llm_selected_component_ids"] = [item.component_id for item in selected]
            additions = execution_rows([item.component_id for item in candidates], "paper_function_corroboration", function.function_id,
                                       CORROBORATION_COMPONENT_CHARS, topic_terms=_search_terms(search)) if candidates else []
            offered_before = [row for packet in service.source_packet_records()
                              if packet["subject_type"] == "paper_function"
                              and packet["subject_id"] == function.function_id
                              and packet["execution_status"] == "completed"
                              for row in packet["offered"] if not row.get("truncated")]
            # A whole-file view can be identical to an already read callable.
            # Its new component ID alone is not new source evidence.
            new_rows = [row for row in additions if row[0].component_id not in existing
                        and not any(old["path"] == row[0].path
                                    and old["source_hash"] == row[1].source_hash
                                    and old["source"].replace("\r\n", "\n").strip()
                                        == row[1].text.replace("\r\n", "\n").strip()
                                    for old in offered_before)]
            # Upgrade truncated root windows; a changed packet is new evidence, even with the same CS ID.
            upgraded = []
            for component, source, evidence in rows:
                obtained = retrieve(component.component_id, 24_000, set(source.focus_lines))
                if obtained and obtained[0].text != source.text:
                    upgraded.append((component, obtained[0], obtained[1]))
            if not new_rows and not upgraded:
                record["reason"] = "no_new_source_packet"
                continue
            replacements = {row[0].component_id: row for row in upgraded}
            combined = [*new_rows, *upgraded, *(row for row in rows if row[0].component_id not in replacements)]
            record.update(review_state="incomplete", added_component_ids=[row[0].component_id for row in new_rows],
                          upgraded_component_ids=list(replacements))
            round_started = time.perf_counter()
            try:
                with _request_context(service, "paper_function", function.function_id, review_phase, 1):
                    # Two faults lived in this one hardcoded pool. It was 24,000
                    # tokens — smaller than a single revisit prompt of any real
                    # function, so the batch was refused by admission before it
                    # started (measured: a baseline run spent only 12% of its
                    # follow-up budget yet BLK005's revisit was refused here). And
                    # when the source search was deferred its parent was None,
                    # which detached the pool from the run-wide accounting
                    # entirely. Size it from the retrieval allowance and always
                    # keep it under the run-wide budget.
                    revisit_budget = LLMInputTokenBudget(
                        max(24_000, int(llm_config.retrieval_input_tokens)),
                        parent=followup_budget,
                    )
                    revisited, revisit_usage, revisit_issues = service.assess_system_function(
                        function, paper_system.evidence, combined, requirements,
                        max_source_chars=40_000, input_token_budget=revisit_budget,
                    )
            except LLMCallError as exc:
                record.update(execution_status="budget_limited" if isinstance(exc, LLMBudgetError) else "failed", error=str(exc)[:500], reason_code=failure_reason(exc))
                failed = {"subject_type": "paper_function", "subject_id": function.function_id,
                          "phase": review_phase, "execution_status": record["execution_status"]}
                _failed_task_usage(exc, usages, failed)
                task_usages.append(failed)
                if source_search_deferred:
                    failed_mapping = function_error(function.function_id, record["execution_status"], exc)
                    failed_mapping.component_ids = [row[0].component_id for row in combined]
                    failed_mapping.evidence_ids = [row[2].evidence_id for row in combined]
                    reviewed_functions[function.function_id] = failed_mapping
                    execution.finish("system_function_review", "paper_function", function.function_id, record["execution_status"], reason_code=failure_reason(exc), phase=review_phase, round_index=1, usage=getattr(exc, "usage", None))
                # Keep already grounded checks; only still-open requirements depend on this failure.
            else:
                usages.append(revisit_usage)
                task_usages.append({"subject_type": "paper_function", "subject_id": function.function_id,
                                    "phase": review_phase, "usage": to_plain(revisit_usage),
                                    "execution_status": revisited.execution_status})
                issues.extend(f"{function.function_id}: {item}" for item in revisit_issues)
                if source_search_deferred:
                    # This is the first actual review, so keep its mapping and
                    # execution status as well as its per-requirement checks.
                    initial = revisited
                    reviewed_functions[function.function_id] = initial
                    function_candidates[function.function_id] = combined
                    execution.finish("system_function_review", "paper_function", function.function_id, revisited.execution_status, phase=review_phase, round_index=1, usage=revisit_usage)
                else:
                    allowed = {item.requirement_ref for item in gaps}
                    current = {item.requirement_ref: item for item in initial.behavior_checks}
                    current.update({item.requirement_ref: item for item in revisited.behavior_checks if item.requirement_ref in allowed})
                    initial.behavior_checks = list(current.values())
                    initial.component_ids = list(dict.fromkeys([
                        *initial.component_ids, *revisited.component_ids,
                        *(ref.component_id for check in initial.behavior_checks for ref in check.code_references),
                    ]))
                    initial.evidence_ids = list(dict.fromkeys([
                        *initial.evidence_ids, *revisited.evidence_ids,
                        *(ref.evidence_id for check in initial.behavior_checks for ref in check.code_references),
                    ]))
                    initial.semantic_status = system_fidelity.aggregate_semantic_status(requirements, initial.behavior_checks)
                record.update(execution_status=revisited.execution_status,
                              review_state="completed" if revisited.execution_status == "completed" else "incomplete",
                              final_semantic_status=initial.semantic_status)
            record["elapsed_seconds"] = time.perf_counter() - round_started
    stage_seconds["system_function_review_corroboration"] = stage_seconds.get("system_function_review_corroboration", 0.0) + time.perf_counter() - followup_started
    stage_seconds["system_function_review"] = stage_seconds.get("system_function_review_initial", 0.0) + stage_seconds["system_function_review_corroboration"]
    result.function_mappings = [
        reviewed_functions[function.function_id]
        for function in paper_system.functions
    ]
