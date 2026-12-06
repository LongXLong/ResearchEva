"""One bounded block search session, with explicit commitment ownership."""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import replace
import hashlib
import time

from fidelity_eva import system_fidelity
from fidelity_eva.evidence_followup import block_evidence_plan, retain_offered_windows
from fidelity_eva.llm.client import LLMCallError, LLMBudgetError
from fidelity_eva.llm.service import LLMInputTokenBudget
from fidelity_eva.models import to_plain
from fidelity_eva.progress import stage
from fidelity_eva.retrieval_state import (
    build_commitment_search_states, collect_review_references,
    record_question_progress, update_question_delivery,
    restore_search_states, serialize_search_states, update_commitment_search_states,
)
from fidelity_eva.retrieval_routing import (
    action_key as _action_key, candidate_bindings, deterministic_actions as _deterministic_actions,
    linked_components, normalized_visited, questions_payload as _questions,
)
from fidelity_eva.source_packing import pack_source_rows, summarize_question_delivery
from fidelity_eva.review_scheduler import _request_context
from fidelity_eva.system_repository import _semantic_tokens, is_file_component


SEARCH_POLICY_VERSION = "2026-10-10.function-presence-search.v5"
ACTION_KINDS = frozenset({"read_source", "file_window", "follow_callers", "follow_callees",
                          "trace_input", "trace_consumer", "search_text", "rescan_file"})




def _signature(rows):
    return {c.component_id: hashlib.sha256(s.text.encode("utf-8")).hexdigest() for c, s, _e in rows}


def _offered(ctx, block_id):
    packets = [p for p in ctx.service.source_packet_records()
               if p.get("subject_type") == "paper_block" and p.get("subject_id") == block_id]
    if any(packet.get("review_batch_id") for packet in packets):
        # Preserve the latest actual submission per target. Shared components
        # must keep each owner's ranges; another batch's lines are not delivery.
        records = {record["batch_id"]: record for record in getattr(ctx, "batch_review_records", [])}
        def family(packet):
            identifier = packet.get("review_batch_id", "")
            record = records.get(identifier, {})
            phase = record.get("phase", packet.get("phase", "initial"))
            return (record.get("source_plan_id", identifier), "initial" if phase == "retry" else phase,
                    0 if phase == "retry" else record.get("round_index", packet.get("round_index", 0)))
        latest, physical = {}, {}
        for packet in packets:
            if packet.get("execution_status", "completed") != "completed":
                continue
            for owner in packet.get("target_commitment_ids", []):
                latest[owner] = family(packet)
            physical[packet.get("review_batch_id", "")] = packet
        chosen = []
        for packet in packets:
            if physical.get(packet.get("review_batch_id", "")) is not packet:
                continue
            owners = [owner for owner, current in latest.items() if current == family(packet)]
            if not owners:
                continue
            chosen.extend({**row, "packet_id": packet.get("packet_id", ""),
                           "target_commitment_ids": [owner],
                           "evidence_bindings": [binding for binding in row.get("evidence_bindings", [])
                                                 if binding.get("commitment_id") == owner],
                           "review_batch_id": packet.get("review_batch_id", "")}
                          for owner in owners for row in packet.get("offered", []))
        from fidelity_eva.source_evidence import source_line_numbers, _line_ranges
        by_component = {}
        for row in chosen:
            key = (tuple(row["target_commitment_ids"]), row["component_id"], row.get("source_hash"))
            old = by_component.get(key)
            if old is not None and old["source"] == row["source"] and old.get("offered_line_ranges") == row.get("offered_line_ranges"):
                # Duplicate full callers retain their original text, including
                # the trailing newline used by the actual packet fingerprint.
                continue
            if old is not None:
                numbers = {}
                for item in (old, row):
                    ranges = item.get("offered_line_ranges") or []
                    start = ranges[0][0] if ranges else 1
                    for number, line in zip(source_line_numbers(item["source"], start, ranges or None),
                                            item["source"].splitlines()):
                        if number is not None:
                            numbers[number] = line
                text, previous = [], None
                for number in sorted(numbers):
                    if previous is not None and number != previous + 1:
                        text.append("[intervening source lines omitted]")
                    text.append(numbers[number])
                    previous = number
                row = {**row, "source": "\n".join(text), "offered_line_ranges": _line_ranges(sorted(numbers)),
                       "target_commitment_ids": list(dict.fromkeys([
                           *old["target_commitment_ids"], *row["target_commitment_ids"]])),
                       "evidence_bindings": [*old.get("evidence_bindings", []), *row.get("evidence_bindings", [])],
                       "truncated": old.get("truncated", False) and row.get("truncated", False)}
            by_component[key] = row
        return list(by_component.values())
    return [{**row, "packet_id": packets[-1].get("packet_id", "")}
            for row in packets[-1]["offered"]] if packets else []


def _batch_enabled(ctx):
    from fidelity_eva.batch_review_execution import batch_enabled
    return batch_enabled(ctx)


def _target_ids(states):
    return [state.commitment_id for state in states if state.commitment_id and state.open_questions]


def _offered_signature(rows, *, targets=None):
    if targets is None:
        return {row["component_id"]: hashlib.sha256(row["source"].encode("utf-8")).hexdigest()
                for row in rows}
    wanted = set(targets)
    return {(owner, row["component_id"]): hashlib.sha256(row["source"].encode("utf-8")).hexdigest()
            for row in rows for owner in row.get("target_commitment_ids", []) if owner in wanted}


def _changed_target_ids(states, before, preview, targets):
    """Only a target's acquired/anchored source can justify its next review.

    Preview shortlists may include another owner's new lexical candidate.
    Transport novelty alone must not reopen every unresolved target.
    """
    old = _offered_signature(before, targets=targets)
    new = _offered_signature(preview, targets=targets)
    changed = []
    for state in states:
        if state.commitment_id not in targets or not state.open_questions:
            continue
        relevant = {binding["component_id"] for binding in state.evidence_bindings
                    if binding.get("read") or binding.get("offered")}
        relevant.update(identifier for question in state.open_questions
                        for identifier in [*question.related_component_ids, *question.required_component_ids,
                                           *(identifier for ids in question.anchor_roles.values() for identifier in ids)])
        if any(owner == state.commitment_id and component in relevant and old.get(key) != fingerprint
               for key, fingerprint in new.items() for owner, component in [key]):
            changed.append(state.commitment_id)
    return changed


def _presence_majority_confirmed(ctx, block, mapping):
    """Use the same actually submitted evidence as the published block rule."""
    from fidelity_eva.capability_summary import confirmed_block_capability
    from fidelity_eva.system_ir import COMMITMENT_EVIDENCE_CONTRACT_VERSION
    if (mapping.evidence_contract_version != COMMITMENT_EVIDENCE_CONTRACT_VERSION
            or not block.commitments or not all(item.function_id for item in block.commitments)):
        return False
    live_result = copy(ctx.result)
    live_result.run_metadata = {**getattr(ctx.result, "run_metadata", {}),
                               "source_evidence_packets": ctx.service.source_packet_records()}
    return confirmed_block_capability(live_result, mapping)


def _focused_actions(block, functions, mapping, rows, plan, states, visited, config):
    """Bound restoration to unresolved responsibilities and trace their links."""
    from fidelity_eva.commitment_batches import build_commitment_batches
    targets = _target_ids(states)
    batches = build_commitment_batches(
        block, functions, rows, target_commitment_ids=targets,
        evidence_bindings=candidate_bindings(block, functions, states, rows, mapping),
        max_commitments=config.commitment_batch_max_commitments,
        # Focus retrieval by relevance, not by a source-only transport estimate.
        # Exact dispatch splits required rows which do not fit one request.
        max_input_tokens=10**12,
        max_candidates_per_commitment=config.commitment_batch_max_candidates)
    selected = {owner: [*dict.fromkeys([*(row[0].component_id for row in batch.candidates),
                                      *batch.required_component_ids])]
                for batch in batches for owner in batch.target_commitment_ids}
    focused = {identifier for identifiers in selected.values() for identifier in identifiers}
    plan = {**plan,
            "restore_component_ids": [identifier for identifier in plan["restore_component_ids"] if identifier in focused],
            "file_topic_ids": [identifier for identifier in plan["file_topic_ids"] if identifier in focused],
            "preferred_component_ids": [identifier for identifier in plan["preferred_component_ids"] if identifier in focused]}
    # The shortlist supplies anchors only when the reviewer has none.
    # Typed evidence needs select tools; prose keywords do not select verdicts.
    for state in states:
        for question in state.open_questions:
            if not question.related_component_ids:
                question.related_component_ids = selected.get(state.commitment_id, [])[:2]
    return plan, _deterministic_actions(plan, states, visited)



def _batch_preview(block, functions, states, candidates, mapping, config, *, paper=(), call_graph=None):
    from fidelity_eva.source_review_dispatch import plan_source_dispatch
    from fidelity_eva.chain_review_plan import complete_review_prompt
    result = []
    targets = _target_ids(states)
    all_bindings = candidate_bindings(block, functions, states, candidates, mapping)
    prior = [question["text"] for question in _questions(states)]
    dispatch = plan_source_dispatch(block, functions, list(paper), candidates, config, targets=targets,
                                    supplied_bindings=all_bindings, prior=prior, call_graph=call_graph)
    for batch in dispatch.batches:
        if batch.batch_id in dispatch.blockers_by_batch:
            continue
        _prompt, offered, _ids = complete_review_prompt(block, functions, list(paper), batch.candidates,
            batch.target_commitment_ids, input_limit=config.commitment_batch_input_tokens,
            bindings=dispatch.bindings_by_batch[batch.batch_id], prior=prior, call_graph=call_graph)
        result.extend({**row, "target_commitment_ids": batch.target_commitment_ids} for row in offered)
    return result


def _save(ctx, block_id, session, states, budget):
    session["states"] = serialize_search_states(states)
    session["budget"] = budget.snapshot()
    ctx.search_sessions[block_id] = deepcopy(session)
    if ctx.checkpoint_hook:
        ctx.checkpoint_hook("search_progress")


def _merge_rows(old_rows, new_rows):
    new = {row[0].component_id: row for row in new_rows}
    return [*new_rows, *(row for row in old_rows if row[0].component_id not in new)]


def _execute(ctx, action, block, functions, rows, mapping):
    retriever = ctx.retriever
    identifier = action.get("component_id")
    kind = action["kind"]
    component = retriever.component_by_id.get(identifier)
    if kind == "search_text":
        candidates, search = system_fidelity.corroborate_missing_behavior(
            ctx.result.repository, functions, [action["query"]], {r[0].component_id for r in rows},
            extra_statements=[action["query"]],
            anchor_component_ids=[r["component_id"] for r in collect_review_references(mapping)
                                  if r.get("component_id")],
            max_candidates=system_fidelity.corroboration_candidate_limit(len(retriever.component_by_id)))
        retriever.sync_components()
        return retriever.execution_rows([c.component_id for c in candidates], "paper_block_corroboration",
                                       block.block_id, expand_dependencies=True,
                                       topic_terms=set(search.get("terms") or ()))
    if component is None:
        return []
    if kind == "rescan_file":
        scan = retriever.rescan_file(identifier, subject_id=block.block_id)
        if scan.get("execution_status") != "completed":
            raise OSError(scan.get("error") or "targeted source rescan did not complete")
        return retriever.execution_rows(scan.get("component_ids", []), "paper_block_corroboration",
                                       block.block_id, expand_dependencies=True)
    if kind == "trace_input":
        return retriever.trace_input(identifier, block.block_id, query=action.get("query", ""))
    if kind == "trace_consumer":
        return retriever.trace_consumer(identifier, block.block_id, query=action.get("query", ""))
    if kind == "follow_callers":
        return retriever.follow_callers([identifier], block.block_id)
    if kind == "follow_callees":
        return retriever.execution_rows([identifier], "paper_block_corroboration", block.block_id,
                                       expand_dependencies=True)
    obtained = (retriever.file_topic_window(identifier, _semantic_tokens(action.get("query", "")))
                if kind == "file_window" or is_file_component(component)
                else retriever.retrieve(identifier, complete=True))
    if obtained is None:
        raise OSError(f"source could not be read for indexed component {identifier}")
    return [(component, *obtained)]




def run_block_search(ctx, block, initial_mapping, *, round_budget=None):
    """Continue one session. No new material means an open verdict can stand."""
    service, config = ctx.service, ctx.config
    batched = _batch_enabled(ctx) and bool(block.commitments)
    execution = service.execution_tracker
    functions = [f for f in ctx.result.paper_system.functions if f.function_id in block.function_ids]
    session = deepcopy(ctx.search_sessions.get(block.block_id) or {
        "policy_version": SEARCH_POLICY_VERSION, "round": 0, "visited_actions": [],
        "stop_reason": "", "execution_status": "in_progress"})
    states = (restore_search_states(session["states"]) if session.get("states") else
              build_commitment_search_states(block, functions, initial_mapping))
    mapping = ctx.reviewed_blocks.get(block.block_id, initial_mapping)
    if session.get("active_round", {}).get("review_complete"):
        mapping = session["active_round"]["review_mapping"]
        ctx.reviewed_blocks[block.block_id] = mapping
    if session.get("execution_status") in {"completed", "failed", "budget_limited"}:
        return mapping
    update_commitment_search_states(states, mapping=mapping, reviewer_validated=True)
    if session["round"] == 0:
        # A negative certificate for a known path still calls for discovery of
        # equivalent paths. Positive accepted certificates need no extra round.
        negative_ids = {item.commitment_id for item in mapping.commitment_judgments
                        if item.status in {"not_found", "partially_implemented"}}
        for state in states:
            if state.commitment_id in negative_ids or (not state.commitment_id and not block.commitments
                                                       and mapping.status in {"not_found", "partially_implemented"}):
                for question in state.questions:
                    question.reviewer_resolution = {}
    budget = LLMInputTokenBudget(config.retrieval_input_tokens)
    if session.get("budget"):
        budget.restore(session["budget"])
    rows = ctx.block_inputs[block.block_id][3]
    if session.get("rows"):
        rows = session["rows"]
    # Let the model name material the lexical shortlist never offered. Candidate
    # discovery in this path was lexical only, so measured across the paper corpus
    # the review saw about four percent of a repository's indexed symbols, and a
    # capability whose implementation shares no spelling with the claim came back
    # recorded as missing. The picks join the rows the search already carries, so
    # this can only add material; the reason is asked once per block, and a
    # selection failure leaves the lexical rows exactly as they were.
    if config.llm_corroboration and _questions(states) and not session.get("material_selection_done"):
        session["material_selection_done"] = True
        offered_ids = {row[0].component_id for row in rows}
        try:
            selected, selection_usage, selection_record, selection_issues = (
                service.select_corroboration_materials(
                    block, functions, mapping, ctx.result.repository, offered_ids,
                )
            )
        except Exception as error:  # selection is optional; never abort the search
            selected, selection_usage, selection_record = [], [], {
                "block_id": block.block_id, "execution_status": "failed",
                "steps": [], "component_ids": [],
            }
            selection_issues = [f"{block.block_id}: material selection failed: "
                                f"{type(error).__name__}: {str(error)[:200]}"]
        ctx.usages.extend(selection_usage)
        ctx.material_selection_records.append(selection_record)
        ctx.issues.extend(f"{block.block_id}: {item}" for item in selection_issues)
        # Hand the picks to the planner. Without this the selection ran, the record
        # showed a hundred chosen components, and the search plan still rebuilt its
        # own catalogue from scratch and offered about 88 of 663 rows -- so the work
        # cost two model calls per block and changed nothing the planner could see.
        session["material_selected_ids"] = [component.component_id for component in selected]
        read_ids = [component.component_id for component in selected
                    if component.component_id not in offered_ids]
        if read_ids:
            # `ctx.retriever` is the reader this path uses everywhere else; there is
            # no local `retriever` in this function, and referencing one aborted
            # every run the moment the model actually selected material.
            additions = ctx.retriever.execution_rows(read_ids, "paper_block_corroboration",
                                                     block.block_id, expand_dependencies=True)
            known = {row[0].component_id for row in rows}
            rows = [*rows, *(row for row in additions if row[0].component_id not in known)]
        session["rows"] = rows
    if mapping.execution_status != "completed":
        session.update(stop_reason="initial_review_incomplete", execution_status="failed")
        update_commitment_search_states(states, stop_reason=session["stop_reason"])
        _save(ctx, block.block_id, session, states, budget)
        return mapping
    if _presence_majority_confirmed(ctx, block, mapping):
        # A policy stop closes search only. Unknown siblings retain their
        # questions and execution tasks keep their actual outcomes.
        session.update(stop_reason="questions_resolved" if not _questions(states) else "block_majority_confirmed",
                       execution_status="completed")
        update_commitment_search_states(states, stop_reason=session["stop_reason"])
        _save(ctx, block.block_id, session, states, budget)
        return mapping
    last_round = config.retrieval_max_rounds
    if round_budget is not None:
        last_round = min(last_round, session["round"] + round_budget)
    for round_index in range(session["round"] + 1, last_round + 1):
        pending_review = session.get("active_round", {}).get("review_complete")
        if not _questions(states) and not pending_review:
            session.update(stop_reason="questions_resolved", execution_status="completed")
            break
        if batched and not _target_ids(states) and not pending_review:
            session.update(stop_reason="needs_integration_review", execution_status="completed")
            break
        active = session.get("active_round", {})
        record = next((row for row in ctx.corroboration_records if row.get("block_id") == block.block_id
                       and row.get("round_index") == round_index and row.get("policy_version") == SEARCH_POLICY_VERSION), None)
        if record is None:
            record = {"block_id": block.block_id, "phase": "corroboration", "round_index": round_index,
                      "execution_status": "in_progress", "initial_verdict": mapping.status,
                      "initial_mapping": to_plain(mapping), "actions": [], "policy_version": SEARCH_POLICY_VERSION}
            ctx.corroboration_records.append(record)
        targets = _target_ids(states) if batched else None
        if active.get("round_index") != round_index:
            active = {"round_index": round_index, "new_rows": [], "plan_complete": False,
                      "before_offered": deepcopy(_offered(ctx, block.block_id)), "targets": targets}
            session["active_round"] = active
            _save(ctx, block.block_id, session, states, budget)
        active.setdefault("before_offered", deepcopy(_offered(ctx, block.block_id)))
        before = active["before_offered"]
        targets = active.get("targets", targets)
        before_signature = _offered_signature(before, targets=targets)
        with execution.followup("paper_block_corroboration", "paper_block", block.block_id, record):
            started = time.perf_counter()
            plan = block_evidence_plan(mapping, before, rows)
            plan["file_component_ids"] = [component.component_id for component in ctx.result.repository.components
                                          if is_file_component(component)]
            plan["cached_complete_ids"] = [component.component_id for component, source, _evidence in rows
                                          if not source.truncated and source.text and not source.error]
            plan["component_symbols"] = {component.component_id: component.symbol
                                         for component in ctx.result.repository.components
                                         if component.source_role == "source" and not component.vendored_root}
            initial_bindings = candidate_bindings(block, functions, states, rows, mapping)
            update_question_delivery(states, summarize_question_delivery(rows, before, initial_bindings))
            new_rows = active["new_rows"]
            def perform(action):
                nonlocal new_rows
                action = dict(action)
                owners = {state.commitment_id for state in states for question in state.questions
                          if question.question_id in action.get("question_ids", [])}
                if "commitment_id" not in action and len(owners) == 1:
                    action["commitment_id"] = next(iter(owners))
                key = _action_key(action)
                if (record["execution_status"] != "in_progress" or
                        key in normalized_visited(session["visited_actions"]) or
                        len(record["actions"]) >= config.retrieval_max_actions or active.get("review_complete")):
                    return
                action_id = f"{block.block_id}:r{round_index}:a{len(record['actions']) + 1}"
                execution.plan("paper_block_search_action", "paper_block", action_id,
                               obligation="conditional")
                execution.begin("paper_block_search_action", "paper_block", action_id)
                found = []
                dependency_records = getattr(ctx.retriever, "dependency_records", [])
                dependency_start = len(dependency_records)
                try:
                    found = _execute(ctx, action, block, functions, _merge_rows(rows, new_rows), mapping)
                except (OSError, ValueError, RuntimeError) as exc:
                    record.update(execution_status="failed", reason_code="source_action_failed", error=str(exc)[:300])
                    entry = {**action, "execution_status": "failed", "error": str(exc)[:300], "read_component_ids": []}
                    execution.finish("paper_block_search_action", "paper_block", action_id, "failed",
                                     reason_code="source_action_failed", phase="retrieval", round_index=round_index)
                else:
                    if batched and action["kind"] in {
                            "read_source", "file_window", "follow_callers", "follow_callees",
                            "trace_input", "trace_consumer", "rescan_file"}:
                        # The selected question's directed read should remain
                        # eligible when its identifier differs from the paper.
                        # This is retrieval priority, never a positive judgment.
                        found = [(component, replace(source, review_priority=min(0, source.review_priority)), evidence)
                                 for component, source, evidence in found]
                    new_rows = _merge_rows(new_rows, found)
                    entry = {**action, "execution_status": "completed",
                             "read_component_ids": [r[0].component_id for r in found],
                             "unavailable_component_ids": [action["component_id"]] if not found and action.get("component_id") else []}
                    execution.finish("paper_block_search_action", "paper_block", action_id, "completed",
                                     reason_code="no_source" if not found else "", phase="retrieval", round_index=round_index)
                session["visited_actions"].append(key)
                record["actions"].append(entry)
                active["new_rows"] = new_rows
                read_rows = [{"component_id": c.component_id, "code_evidence_id": e.evidence_id,
                              "commitment_ids": [s.commitment_id for s in states if any(
                                  q.question_id in action.get("question_ids", []) for q in s.questions)]}
                             for c, _source, e in found]
                update_commitment_search_states(states, read_rows=read_rows)
                linked = linked_components(ctx.result.repository, action, found, dependency_records[dependency_start:])
                entry["linked_component_ids"] = linked
                entry["ambiguous_paths"] = [path for dependency in dependency_records[dependency_start:]
                                            for path in dependency.get("ambiguous_paths", [])][:8]
                entry["unresolved_routing_notes"] = [note for dependency in dependency_records[dependency_start:]
                                                     for note in dependency.get("analysis_notes", [])][:8]
                record_question_progress(states, action, component_ids=[row[0].component_id for row in found],
                                         linked_component_ids=linked)
                active["routing_progress"] = bool(active.get("routing_progress") or linked)
                _save(ctx, block.block_id, session, states, budget)
            if batched:
                plan, deterministic = _focused_actions(block, functions, mapping, rows, plan, states,
                                                        session["visited_actions"], config)
            else:
                deterministic = _deterministic_actions(plan, states, session["visited_actions"])
            def category(action):
                return action.get("routing_category") or (
                    "discovery" if action["kind"] in {"search_text", "rescan_file"} else "chain")

            restore_quota = min(2, config.retrieval_max_actions // 4)
            discovery_quota = min(2, max(1, config.retrieval_max_actions // 4))
            chain_quota = min(4, config.retrieval_max_actions - restore_quota - discovery_quota)
            if not active.get("plan_complete") and not active.get("review_complete"):
                for group, quota in (("restore", restore_quota), ("chain", chain_quota)):
                    for action in deterministic:
                        if sum(category(row) == group for row in record["actions"]) >= quota:
                            break
                        if category(action) == group:
                            perform(action)
                # Empty restore/chain slots can support discovery while a
                # joint planner retains at least one source-action slot.
                for action in deterministic:
                    if len(record["actions"]) >= max(1, config.retrieval_max_actions // 2):
                        break
                    if category(action) == "discovery":
                        perform(action)
            acquired = _merge_rows(rows, new_rows)
            routing_bindings = candidate_bindings(block, functions, states, acquired, mapping)
            routing_preview = (_batch_preview(block, functions, states, acquired, mapping, config,
                                               paper=ctx.result.paper_system.evidence, call_graph=getattr(ctx.service, "call_graph", lambda: None)()) if batched else
                               pack_source_rows(acquired, 120_000, evidence_bindings=routing_bindings))
            before_delivery = summarize_question_delivery(acquired, before, routing_bindings)
            preview_delivery = summarize_question_delivery(acquired, routing_preview, routing_bindings)
            delivered_by_question = {row["question_id"]: set(row["delivered_required_component_ids"])
                                     for row in preview_delivery}
            old_delivered = {(row["question_id"], identifier) for row in before_delivery
                             for identifier in row["delivered_required_component_ids"]}
            open_questions = {question.question_id: question for state in states for question in state.open_questions}
            progressed = {row["question_id"] for row in preview_delivery
                          if open_questions.get(row["question_id"]) is not None and
                          open_questions[row["question_id"]].evidence_need in {"function_body", "source_delivery"}
                          and any((row["question_id"], identifier) not in old_delivered
                                  for identifier in row["delivered_required_component_ids"])}
            for action in record["actions"]:
                if not action.get("linked_component_ids"):
                    continue
                needs = {"follow_callers": {"activation", "responsibility", "function_body"},
                         "trace_input": {"input_producer", "responsibility", "function_body"},
                         "trace_consumer": {"result_consumer", "responsibility", "function_body"},
                         "follow_callees": {"function_body", "responsibility"}}.get(action["kind"], set())
                progressed.update(identifier for identifier in action.get("question_ids", [])
                                  if identifier in open_questions and open_questions[identifier].evidence_need in needs
                                  and set(action["linked_component_ids"]) & delivered_by_question.get(identifier, set()))
            unanchored = any(not question["related_component_ids"] for question in _questions(states))
            ambiguous = any(action.get("ambiguous_paths") or action.get("unresolved_routing_notes")
                            for action in record["actions"])
            stalled = sorted(set(open_questions) - progressed)
            record["progressed_question_ids"] = sorted(progressed)
            record["stalled_question_ids"] = stalled
            planner_needed = unanchored or ambiguous or bool(stalled)
            record["planner_reason"] = ("unanchored_question" if unanchored else "ambiguous_connection" if ambiguous
                                        else "no_question_progress" if planner_needed else "question_progress")
            # New unrelated bytes have no power to suppress the joint planner.
            if (record["execution_status"] == "in_progress" and not active["plan_complete"]
                    and not active.get("review_complete")
                    and len(record["actions"]) < config.retrieval_max_actions
                    and planner_needed):
                tracker = execution.plan("paper_block_search_plan", "paper_block", block.block_id,
                                         obligation="optional")
                execution.begin(tracker.stage, tracker.subject_type, tracker.subject_id)
                try:
                    with service.search_budget(budget), _request_context(
                            service, "paper_block", block.block_id, "search_plan", round_index):
                        proposed, usage, planning_issues = service.plan_block_search(
                            block, functions, mapping, ctx.result.repository,
                            [{**question, "round_actions": [{key: action[key] for key in (
                                "kind", "component_id", "query", "read_component_ids", "linked_component_ids") if key in action}
                                for action in record["actions"] if question["question_id"] in action.get("question_ids", [])][-4:]}
                             for question in _questions(states)],
                            max_actions=max(0, config.retrieval_max_actions - len(record["actions"])),
                            selected_component_ids=session.get("material_selected_ids") or ())
                except LLMCallError as exc:
                    usage = service.take_failed_usage(exc)
                    execution.finish(tracker.stage, tracker.subject_type, tracker.subject_id,
                                     "budget_limited" if isinstance(exc, LLMBudgetError) else "failed",
                                     phase="search_plan", round_index=round_index,
                                     reason_code=getattr(exc, "reason_code", "transport_error"), usage=usage)
                    record["planning_error"] = str(exc)[:300]
                    if isinstance(exc, LLMBudgetError):
                        record.update(execution_status="budget_limited", reason_code=exc.reason_code)
                    if usage is not None:
                        ctx.usages.append(usage)
                    proposed = []
                else:
                    execution.finish(tracker.stage, tracker.subject_type, tracker.subject_id, "completed",
                                     phase="search_plan", round_index=round_index, usage=usage)
                    ctx.usages.append(usage)
                    ctx.issues.extend(planning_issues)
                active.update(plan_complete=True, proposed=proposed)
                _save(ctx, block.block_id, session, states, budget)
            for action in active.get("proposed", []):
                if record["execution_status"] != "in_progress":
                    break
                if (action.get("kind") == "follow_callers" and action.get("question_ids")
                        and set(action["question_ids"]) <= plan.get("definition_question_ids", set())):
                    continue
                # Keep optional planner suggestions within the explicitly
                # requested level; legacy typed flow questions remain usable.
                typed_need = {"trace_input": "input_producer", "trace_consumer": "result_consumer"}.get(action.get("kind"))
                if typed_need and not any(question.evidence_need == typed_need
                                          and question.question_id in action.get("question_ids", [])
                                          for state in states for question in state.open_questions):
                    continue
                perform(action)
            if record["execution_status"] == "in_progress" and not active.get("review_complete"):
                remaining = [action for action in deterministic if _action_key(action) not in normalized_visited(session["visited_actions"])]
                for action in sorted(remaining, key=lambda row: category(row) == "restore"):
                    if category(action) == "restore" and sum(category(row) == "restore" for row in record["actions"]) >= restore_quota:
                        if any(category(other) != "restore" and _action_key(other) not in normalized_visited(session["visited_actions"])
                               for other in remaining):
                            continue
                    perform(action)
            merged = _merge_rows(rows, new_rows)
            bindings = candidate_bindings(block, functions, states, merged, mapping)
            # Restore source delivery defects and retain still-relevant prior
            # evidence in the same union. No second cross-check loop is run.
            packet_rows = retain_offered_windows(merged, before,
                                                expanding_ids=[*plan["restore_component_ids"], *plan["file_topic_ids"],
                                                               *(row[0].component_id for row in new_rows)],
                                                required_component_ids=[binding["component_id"] for binding in bindings
                                                                        if binding.get("required_for_question")],
                                                union_expanded=True)
            preview = (_batch_preview(block, functions, states, packet_rows, mapping, config,
                                      paper=ctx.result.paper_system.evidence, call_graph=getattr(ctx.service, "call_graph", lambda: None)()) if batched else
                       pack_source_rows(packet_rows, 120_000, evidence_bindings=bindings,
                                        preferred_ids=plan["preferred_component_ids"]))
            preview_signature = _offered_signature(preview, targets=targets)
            changed_targets = _changed_target_ids(states, before, preview, targets) if batched else None
            record["changed_target_commitment_ids"] = changed_targets
            record["question_delivery"] = summarize_question_delivery(merged, preview, bindings)
            update_question_delivery(states, record["question_delivery"])
            if record["execution_status"] in {"failed", "budget_limited"}:
                session.update(stop_reason=record["execution_status"], execution_status=record["execution_status"])
            elif active.get("review_complete"):
                mapping = active["review_mapping"]
                ctx.reviewed_blocks[block.block_id] = mapping
                rows = active["review_rows"]
                session["rows"] = rows
            elif (batched and not changed_targets) or not any(
                    before_signature.get(cid) != hashed for cid, hashed in preview_signature.items()):
                # A read that did not fit the current packet remains available
                # for later delivery repair, without becoming reviewed proof.
                rows = merged
                session["rows"] = merged
                record.update(execution_status="completed", reason="no_new_source_packet",
                              review_state="bounded_search_exhausted")
                if not _deterministic_actions(plan, states, session["visited_actions"]):
                    session.update(stop_reason="no_new_evidence", execution_status="completed")
            else:
                try:
                    if batched:
                        from fidelity_eva.batch_review_execution import review_commitment_batches
                        first_record = len(ctx.batch_review_records)
                        revisited = review_commitment_batches(
                            ctx, [block], rows_by_block={block.block_id: packet_rows},
                            target_ids_by_block={block.block_id: changed_targets}, phase="corroboration",
                            round_index=round_index, update_parent_tasks=False, input_token_budget=budget,
                            evidence_bindings_by_block={block.block_id: bindings},
                            prior_unresolved_by_block={block.block_id: [q["text"] for q in _questions(states)]})[block.block_id]
                        batch_records = ctx.batch_review_records[first_record:]
                        incomplete = [entry for entry in batch_records if entry["execution_status"] != "completed"]
                        if incomplete:
                            record.update(execution_status=("budget_limited" if any(
                                entry["execution_status"] == "budget_limited" for entry in incomplete) else "failed"),
                                reason_code="commitment_batch_followup_incomplete",
                                failed_batch_ids=[entry["batch_id"] for entry in incomplete])
                            session.update(stop_reason=record["execution_status"], execution_status=record["execution_status"])
                        usage, review_issues = None, []
                    else:
                        with service.search_budget(budget), _request_context(
                                service, "paper_block", block.block_id, "corroboration", round_index):
                            revisited, usage, review_issues = service.assess_paper_block(
                                block, functions, ctx.result.paper_system.evidence, packet_rows,
                                max_source_chars=120_000, preferred_component_ids=plan["preferred_component_ids"],
                                evidence_bindings=bindings, prior_unresolved=[q["text"] for q in _questions(states)])
                except LLMCallError as exc:
                    usage = service.take_failed_usage(exc)
                    record.update(execution_status="budget_limited" if isinstance(exc, LLMBudgetError) else "failed",
                                  reason_code=getattr(exc, "reason_code", "transport_error"),
                                  error=str(exc)[:300], usage=to_plain(usage))
                    if usage is not None:
                        ctx.usages.append(usage)
                    session.update(stop_reason=record["execution_status"], execution_status=record["execution_status"])
                else:
                    mapping = revisited
                    ctx.reviewed_blocks[block.block_id] = mapping
                    if usage is not None:
                        ctx.usages.append(usage)
                        ctx.task_usages.append({"subject_type": "paper_block_corroboration",
                                               "subject_id": block.block_id, "usage": to_plain(usage)})
                    ctx.issues.extend(review_issues)
                    update_commitment_search_states(states, mapping=mapping, reviewer_validated=True)
                    record.update(review_state="reviewed", usage=to_plain(usage), revised_verdict=mapping.status)
                    if record["execution_status"] == "in_progress":
                        record["execution_status"] = "completed"
                    session["rows"] = packet_rows
                    rows = packet_rows
                    active.update(review_complete=True, review_mapping=mapping, review_rows=packet_rows)
                    _save(ctx, block.block_id, session, states, budget)
            record["elapsed_seconds"] = time.perf_counter() - started
            update_commitment_search_states(states, mapping=mapping, offered_rows=_offered(ctx, block.block_id),
                                            attempt={"round_index": round_index, "actions": record["actions"]})
            if batched:
                update_question_delivery(states, summarize_question_delivery(packet_rows,
                                         _offered(ctx, block.block_id), bindings))
            session["round"] = round_index
            session.pop("active_round", None)
        _save(ctx, block.block_id, session, states, budget)
        if not session.get("stop_reason") and _presence_majority_confirmed(ctx, block, mapping):
            session.update(stop_reason="questions_resolved" if not _questions(states) else "block_majority_confirmed",
                           execution_status="completed")
        if session.get("stop_reason"):
            break
    if not session.get("stop_reason") and (not _questions(states) or session["round"] >= config.retrieval_max_rounds):
        session.update(stop_reason="questions_resolved" if not _questions(states) else "round_limit_reached",
                       execution_status="completed")
    update_commitment_search_states(states, stop_reason=session.get("stop_reason", ""))
    _save(ctx, block.block_id, session, states, budget)
    return mapping


def corroborate_agent_blocks(ctx):
    started = time.perf_counter()
    with stage("paper_block_review_corroboration", ctx.progress):
        # Each block receives its next bounded round before any block receives
        # another. Persisted sessions retain their own input budgets and reads.
        for _round in range(ctx.config.retrieval_max_rounds):
            pending = [block for block in ctx.result.blocks if ctx.search_sessions.get(
                block.block_id, {}).get("execution_status") not in {"completed", "failed", "budget_limited"}]
            if not pending:
                break
            for block in pending:
                run_block_search(ctx, block, ctx.reviewed_blocks[block.block_id], round_budget=1)
    ctx.result.block_mappings = [ctx.reviewed_blocks[b.block_id] for b in ctx.result.blocks]
    ctx.stage_seconds["paper_block_review_corroboration"] = time.perf_counter() - started
