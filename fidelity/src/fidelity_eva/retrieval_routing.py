"""Question-owned action routing; static progress is never a semantic verdict."""
from __future__ import annotations

import json
import re

from fidelity_eva.retrieval_state import collect_review_references
from fidelity_eva.system_repository import _semantic_tokens, is_file_component


def action_key(action):
    """Identity ignores explanations/feedback and normalizes shared ownership."""
    fields = {key: action[key] for key in ("kind", "component_id", "query", "commitment_id")
              if key in action and action[key] not in (None, "")}
    for key in ("question_ids", "commitment_ids"):
        if action.get(key):
            fields[key] = sorted(set(action[key]))
    return json.dumps(fields, sort_keys=True, ensure_ascii=False)


def normalized_visited(visited):
    result = set()
    for key in visited:
        try:
            result.add(action_key(json.loads(key)))
        except (TypeError, ValueError):
            continue
    return result


def question_anchors(question):
    # Explicit reviewer roles select a small frontier. A long historical
    # citation list cannot turn every acquired component into required source.
    identifiers = []
    for role in ("function", "call", "operation", "execution", "result", "consumer", "input", "entry", "activation"):
        identifiers.extend(question.anchor_roles.get(role, [])[:2])
    identifiers.extend(question.related_component_ids[:4])
    return list(dict.fromkeys(identifiers))[:4]


def questions_payload(states):
    result = []
    for state in states:
        for question in state.open_questions:
            actions = [action for attempt in state.attempts[-2:] for action in attempt.get("actions", [])
                       if question.question_id in action.get("question_ids", [])]
            result.append({"block_id": state.block_id, "commitment_id": state.commitment_id,
                "question_id": question.question_id, "text": question.text, "evidence_need": question.evidence_need,
                "related_component_ids": question_anchors(question),
                "anchor_roles": {role: ids[:4] for role, ids in question.anchor_roles.items()},
                "required_component_ids": question.required_component_ids,
                "delivery_gaps": question.delivery_gaps[:12], "routing_progress": question.routing_progress[-4:],
                "attempts": [{key: action[key] for key in ("kind", "component_id", "query", "read_component_ids")
                              if key in action} for action in actions[-4:]], "candidate_only": True})
    return result


def candidate_bindings(block, functions, states, candidates, mapping=None):
    """Keep required chain groups, then a bounded tentative shortlist per owner."""
    references = collect_review_references(mapping) if mapping is not None else []
    commitments = {item.commitment_id: item for item in block.commitments}
    by_id = {component.component_id: (component, source) for component, source, _evidence in candidates}
    bindings = []
    for state in states:
        required = set()
        for question in state.open_questions:
            targets = list(dict.fromkeys([*question.required_component_ids, *question_anchors(question)]))
            for identifier in targets:
                required.add(identifier)
                component, source = by_id.get(identifier, (None, None))
                roles = [role for role, ids in question.anchor_roles.items() if identifier in ids]
                role = (source.review_role if source else "") or (roles[0] if roles else "execution")
                binding = {"block_id": block.block_id, "commitment_id": state.commitment_id,
                    "question_ids": [question.question_id], "component_id": identifier, "role": role,
                    "required_for_question": True, "candidate_only": True}
                # A bounded file window is useful evidence of the named link;
                # claiming the entire omitted file has been read would be false.
                if component is not None and is_file_component(component) and source.line_ranges:
                    binding["required_line_ranges"] = [list(pair) for pair in source.line_ranges]
                bindings.append(binding)
        commitment = commitments.get(state.commitment_id)
        terms = _semantic_tokens(commitment.statement if commitment else block.purpose)
        ranked = []
        for component, source, _evidence in candidates:
            identifier = component.component_id
            if identifier in required:
                continue
            owned = any(ref.get("commitment_id") == state.commitment_id and ref.get("component_id") == identifier
                        for ref in references)
            acquired = any(binding.get("component_id") == identifier for binding in state.evidence_bindings)
            tokens = _semantic_tokens(" ".join([component.symbol, component.path, component.summary, source.text]))
            score = (100 if owned else 10 if acquired else 0) + len(terms & tokens)
            ranked.append((score, component, source))
        ranked.sort(key=lambda row: -row[0])
        selected = [row for row in ranked if row[0] > 0][:4] or ranked[:1]
        for _score, component, source in selected:
            # Only actual acquisition ownership routes tentative rows to its
            # requesting questions; lexical ranking must not broadcast SQ IDs.
            owned_questions = [question.question_id for question in state.open_questions if any(
                component.component_id in progress.get("read_component_ids", []) for progress in question.routing_progress)]
            bindings.append({"block_id": block.block_id, "commitment_id": state.commitment_id,
                "question_ids": owned_questions, "component_id": component.component_id,
                "role": source.review_role or "candidate", "candidate_only": True})
    gaps_by_owner = {state.commitment_id: list(dict.fromkeys(
        gap.get("component_id") for question in state.open_questions for gap in question.delivery_gaps
        if gap.get("component_id"))) for state in states}
    # Repair the actual missing delivery before selecting the same successful
    # reads again. All retained bindings still remain tentative routing hints.
    bindings.sort(key=lambda binding: (
        0 if binding["required_for_question"] is True and binding["component_id"] in
        gaps_by_owner.get(binding["commitment_id"], []) else 1)
        if "required_for_question" in binding else 2)
    return bindings


def deterministic_actions(plan, states, visited):
    """Rotate commitments/questions and keep restoration separate from tracing."""
    seen = normalized_visited(visited)
    visited_values = [json.loads(key) for key in seen]
    queues = []
    for state in states:
        state_ids = {question.question_id for question in state.questions}
        attempted = sum(bool(state_ids & set(action.get("question_ids", []))) for action in visited_values)
        question_queues = []
        ordered = sorted(enumerate(state.open_questions), key=lambda item: (
            sum(item[1].question_id in action.get("question_ids", []) for action in visited_values), item[0]))
        for _index, question in ordered:
            queue = []
            base = {"commitment_id": state.commitment_id, "question_ids": [question.question_id]}
            anchors = question_anchors(question)
            # A named callee's missing definition is an outgoing lookup, not
            # a reason to walk the known caller's own incoming edges. Require
            # code syntax or an identifier-like name; never turn prose words
            # into speculative symbol matches.
            definition_symbols = []
            if question.evidence_need in {"responsibility", "function_body"}:
                symbol_pattern = r"[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*"
                explicit = [*re.findall(r"`(" + symbol_pattern + r")`", question.text),
                            *re.findall(r"\b(" + symbol_pattern + r")\s*\(", question.text),
                            *re.findall(r"\b[A-Za-z_$][A-Za-z0-9_$]*_[A-Za-z0-9_$]+\b", question.text)]
                anchor_symbols = {plan.get("component_symbols", {}).get(identifier) for identifier in anchors}
                definition_symbols = [symbol for symbol in dict.fromkeys(explicit)
                                      if symbol not in anchor_symbols][:2]
                if definition_symbols:
                    plan.setdefault("definition_question_ids", set()).add(question.question_id)
                for symbol in definition_symbols:
                    matches = [identifier for identifier, name in plan.get("component_symbols", {}).items()
                               if name == symbol]
                    # A cached definition still needs delivery. Pin the exact
                    # named candidates without turning this routing hint into
                    # a semantic match or rereading complete source.
                    question.required_component_ids = list(dict.fromkeys([
                        *question.required_component_ids, *matches[:2]]))
                    for identifier in matches[:2]:
                        if identifier not in plan.get("cached_complete_ids", []):
                            queue.append({**base, "kind": "read_source", "component_id": identifier,
                                          "routing_category": "chain"})
                    if not matches:
                        queue.append({**base, "kind": "search_text", "query": symbol,
                                      "routing_category": "discovery"})
            for identifier in anchors:
                if identifier in plan.get("restore_component_ids", []) and identifier not in plan.get("cached_complete_ids", []):
                    queue.append({**base, "kind": "read_source", "component_id": identifier, "routing_category": "restore"})
                if identifier in plan.get("file_topic_ids", []):
                    queue.append({**base, "kind": "file_window", "component_id": identifier,
                                  "query": question.text, "routing_category": "restore"})
            need = question.evidence_need
            kinds = ({"activation": ["follow_callers"], "input_producer": ["trace_input"],
                      "result_consumer": ["trace_consumer"], "source_delivery": []}
                     .get(need, ["read_source", "follow_callers"]))
            if definition_symbols:
                kinds = []
            # Untyped prose and function-presence questions ask for the
            # definition and a direct use. Legacy explicitly typed flow
            # questions retain their tools; prose never starts a full chain.
            # Walk one anchor per question before opening another frontier.
            for kind in kinds:
                for identifier in anchors[:2]:
                    if identifier in plan.get("file_component_ids", []):
                        # Templates/files have no callable caller edges. Keep
                        # them as discovery context instead of spending no-op
                        # callable traversals on an historical file citation.
                        if kind != "trace_consumer" or need != "result_consumer":
                            continue
                    if kind == "read_source" and identifier in plan.get("cached_complete_ids", []):
                        continue
                    queue.append({**base, "kind": kind, "component_id": identifier, "routing_category": "chain"})
            if need != "source_delivery" and not definition_symbols:
                queue.append({**base, "kind": "search_text", "query": question.text, "routing_category": "discovery"})
            question_queues.append(queue)
        queue = [actions[position] for position in range(max(map(len, question_queues), default=0))
                 for actions in question_queues if position < len(actions)]
        queues.append((attempted, [action for action in queue if action_key(action) not in seen]))
    queues.sort(key=lambda row: row[0])
    result = []
    for position in range(max((len(queue) for _attempted, queue in queues), default=0)):
        for _attempted, queue in queues:
            if position < len(queue):
                action = queue[position]
                if action_key(action) not in {action_key(row) for row in result}:
                    result.append(action)
    grouped = {}
    for action in result:
        physical = action_key({key: value for key, value in action.items()
                               if key not in {"question_ids", "commitment_id", "commitment_ids"}})
        if physical not in grouped:
            grouped[physical] = dict(action)
            continue
        shared = grouped[physical]
        owners = list(dict.fromkeys([*shared.get("commitment_ids", []),
                                    *([shared["commitment_id"]] if "commitment_id" in shared else []),
                                    *([action["commitment_id"]] if "commitment_id" in action else [])]))
        shared["question_ids"] = list(dict.fromkeys([*shared.get("question_ids", []), *action.get("question_ids", [])]))
        if len(owners) > 1:
            shared.pop("commitment_id", None)
            shared["commitment_ids"] = owners
    return list(grouped.values())


def linked_components(repository, action, found, records):
    """Only resolved static edges/trace paths make discovered rows necessary."""
    if action.get("kind") not in {"follow_callers", "follow_callees", "trace_input", "trace_consumer"}:
        return []
    available = {row[0].component_id for row in found}
    root = action.get("component_id")
    links = []
    for record in records:
        for path in record.get("paths", []):
            if (path.get("resolution") not in {"static_ambiguous", "unknown"}
                    and path.get("delivery_role") != "peripheral_context"):
                links.append((path.get("source_component_id"), path.get("target_component_id")))
    if not records or action["kind"] in {"follow_callers", "follow_callees"}:
        for edge in getattr(repository, "relations", []):
            if edge.kind != "calls" or edge.resolution == "static_ambiguous":
                continue
            if root in {edge.source_component_id, edge.target_component_id}:
                links.append((edge.source_component_id, edge.target_component_id))
    linked = {root}
    for _step in range(len(links)):
        added = {identifier for pair in links if linked.intersection(pair) for identifier in pair if identifier}
        if added <= linked:
            break
        linked.update(added)
    return sorted((linked & available) - {root})
