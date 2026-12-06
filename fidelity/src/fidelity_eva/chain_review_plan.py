"""Budget complete source units before transport; overflow creates real tasks.

Plans route evidence, never prove a paper function. Every task has its own
source packet and verdict. Function-level presence needs an implemented body
and its call evidence, not closure of an unrelated end-to-end business flow.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import json
import textwrap

from fidelity_eva.commitment_batches import _select_candidates, _row_cost, _readable
from fidelity_eva.source_packing import _normalized_bindings
from fidelity_eva.source_scope import scope_bindings, scope_material_rows, with_scope_rows
from fidelity_eva.system_review import build_block_assessment_prompt
from fidelity_eva.token_estimate import estimate_llm_input_tokens


PLAN_VERSION = "2026-10-10.complete-function-tasks.function-windows.v3"
FUNCTION_REVIEW_SYSTEM = (
    "Review each supplied paper function against repository source. A corresponding "
    "definition and a real call or executable registration suffice for implemented. "
    "A name hit alone is not evidence. Report definition and call locations and follow "
    "the JSON contract. Each function's own function/call evidence replaces a duplicate "
    "block capability_check. Behavioral correctness and result consumption are separate."
)
BATCH_REVIEW_SYSTEM = (FUNCTION_REVIEW_SYSTEM +
    " This is a scoped commitment batch under the original parent block ID. "
    "Judge exactly the supplied small functions, their definitions and calls. "
    "The parent's name and purpose are context only; do not certify the whole parent, "
    "add judgments for unassigned commitments, or infer cross-batch connections."
)


@dataclass
class SourceReviewTask:
    task_id: str
    candidates: list[tuple] = field(default_factory=list)
    evidence_bindings: list[dict] = field(default_factory=list)
    estimated_input_tokens: int = 0
    kind: str = "function_review"


@dataclass
class ChainReviewPlan:
    plan_id: str
    block_id: str
    commitment_id: str
    required_component_ids: list[str] = field(default_factory=list)
    tasks: list[SourceReviewTask] = field(default_factory=list)
    connections: list[dict] = field(default_factory=list)
    unavailable_component_ids: list[str] = field(default_factory=list)
    unsendable_component_ids: list[str] = field(default_factory=list)
    reason_code: str = ""
    version: str = PLAN_VERSION

    def record(self):
        return {"plan_id": self.plan_id, "block_id": self.block_id,
                "commitment_id": self.commitment_id, "version": self.version,
                "required_component_ids": self.required_component_ids,
                "unavailable_component_ids": self.unavailable_component_ids,
                "unsendable_component_ids": self.unsendable_component_ids,
                "reason_code": self.reason_code, "connections": self.connections,
                "tasks": [{"task_id": task.task_id, "kind": task.kind,
                           "component_ids": [row[0].component_id for row in task.candidates],
                           "source_hashes": {row[0].component_id: row[1].source_hash for row in task.candidates},
                           "body_hashes": {row[0].component_id: sha256(row[1].text.encode()).hexdigest()
                                           for row in task.candidates},
                           "estimated_input_tokens": task.estimated_input_tokens,
                           "evidence_bindings": deepcopy(task.evidence_bindings)} for task in self.tasks]}


def scoped_review_inputs(block, functions, evidence, targets):
    """Use exactly the same paper scope for planning and provider dispatch."""
    scoped = deepcopy(block)
    scoped.commitments = [deepcopy(item) for item in block.commitments if item.commitment_id in targets]
    ids = {identifier for item in scoped.commitments for identifier in item.evidence_ids}
    function_ids = {getattr(item, "function_id", "") for item in scoped.commitments} - {""}
    members = [deepcopy(item) for item in functions if item.function_id in block.function_ids
               and (item.function_id in function_ids if function_ids else bool(ids.intersection(item.evidence_ids)))]
    scoped.function_ids = [item.function_id for item in members]
    scoped.evidence_ids = sorted(ids)
    ids.update(identifier for item in members
               for identifier in (*item.evidence_ids, *item.context_evidence_ids,
                                  *item.applicability_evidence_ids))
    return scoped, members, [item for item in evidence if item.evidence_id in ids]


def complete_review_prompt(block, functions, evidence, candidates, targets, *, input_limit, bindings=(), prior=None,
                           allow_function_windows=None, call_graph=None):
    scoped, members, paper = scoped_review_inputs(block, functions, evidence, targets)
    if allow_function_windows is None:
        allow_function_windows = bool(scoped.commitments) and all(item.function_id for item in scoped.commitments)
    prompt, rows, paper_ids = build_block_assessment_prompt(
        scoped, members, paper, candidates, evidence_bindings=bindings,
        prior_unresolved=prior, require_commitment_execution=True, call_graph=call_graph,
        preserve_functions=True,
        allow_function_windows=allow_function_windows,
        max_input_tokens=max(0, input_limit - estimate_llm_input_tokens(BATCH_REVIEW_SYSTEM + "\n")))
    return prompt, rows, paper_ids


def _source_calls(row):
    component, source, _ = row
    prefix = component.symbol.rsplit(".", 1)[0] if "." in component.symbol else ""
    names, calls = {component.symbol}, set(component.calls)
    try:
        tree = ast.parse(textwrap.dedent(source.text))
    except (SyntaxError, ValueError):
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(f"{prefix}.{node.name}" if prefix else node.name)
            elif isinstance(node, ast.Call):
                calls.add(ast.unparse(node.func))
    calls = {f"{prefix}.{name.split('.', 1)[1]}" if prefix and name.startswith(("self.", "cls."))
             else name for name in calls}
    return names - {""}, calls


def _connections(rows):
    names = {}
    calls = {}
    for row in rows:
        identity = row[0].component_id
        declared, called = _source_calls(row)
        calls[identity] = called
        for name in declared:
            names.setdefault(name, set()).add(identity)
    links = []
    for caller, called in calls.items():
        for name in sorted(called):
            targets = names.get(name, set())
            if len(targets) == 1 and caller not in targets:
                links.append({"source_component_id": caller, "target_component_id": next(iter(targets)),
                              "call_name": name, "candidate_only": True})
    return links


def build_chain_review_plans(block, functions, evidence, candidates, *, target_commitment_ids=None,
                             evidence_bindings=(), max_input_tokens=40_000, max_candidates=16, prior=None,
                             scope_candidates=(), allow_function_windows=False, call_graph=None):
    if type(max_input_tokens) is not int or max_input_tokens <= 0 or type(max_candidates) is not int or max_candidates <= 0:
        raise ValueError("complete source task budgets must be positive integers")
    known = {item.commitment_id for item in block.commitments}
    targets = known if target_commitment_ids is None else set(target_commitment_ids)
    if targets - known:
        raise ValueError("unknown target commitment IDs")
    by_id = {}
    for row in candidates:
        if _readable(row):
            old = by_id.get(row[0].component_id)
            if old is None or (not row[1].truncated, len(row[1].text)) > (not old[1].truncated, len(old[1].text)):
                by_id[row[0].component_id] = row
    bindings = _normalized_bindings(evidence_bindings)
    scope_rows = scope_material_rows(scope_candidates)
    results = []
    for commitment in block.commitments:
        owner = commitment.commitment_id
        if owner not in targets:
            continue
        own = [item for item in bindings if item["block_id"] == block.block_id and item["commitment_id"] == owner]
        own.extend(scope_bindings(block.block_id, [owner], scope_rows))
        required = list(dict.fromkeys(item["component_id"] for item in own if item.get("required_for_question")))
        if not required:
            members = [item for item in functions if item.function_id in block.function_ids]
            ranked, _anchors = _select_candidates(commitment, members, list(by_id.values()),
                {key: _row_cost(row) for key, row in by_id.items()}, max_candidates, 10**12)
            required = [row[0].component_id for row in ranked]
        selected = [by_id[identifier] for identifier in required if identifier in by_id]
        identity = {"version": PLAN_VERSION, "block": block.block_id, "claim": commitment,
                    "sources": [(row[0].component_id, row[1].source_hash, sha256(row[1].text.encode()).hexdigest())
                                for row in selected], "required": required, "bindings": own,
                    "input_limit": max_input_tokens, "candidate_limit": max_candidates, "prior": prior,
                    "allow_function_windows": allow_function_windows}
        if scope_rows:
            identity["scope_sources"] = [(row[0].component_id, row[1].source_hash,
                                           sha256(row[1].text.encode()).hexdigest()) for row in scope_rows]
        from fidelity_eva.models import to_plain
        digest = sha256(json.dumps(to_plain(identity), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
        plan = ChainReviewPlan(f"{block.block_id}::{owner}::source_plan::{digest}", block.block_id, owner,
                               required_component_ids=required)
        usable = []
        for identifier in required:
            row = by_id.get(identifier)
            if row is None or (not allow_function_windows and row[0].kind in {"function", "method", "class"}
                               and row[1].truncated):
                plan.unavailable_component_ids.append(identifier)
            else:
                usable.append(row)
        links = _connections(usable)
        plan.connections = links
        adjacency = {row[0].component_id: set() for row in usable}
        for link in links:
            a, b = link["source_component_id"], link["target_component_id"]
            adjacency[a].add(b)
            adjacency[b].add(a)
        available = {row[0].component_id: row for row in usable}
        # Presence reviews pair the responsible definition with its caller
        # before peripheral consumers, including when a call is missing.
        role_priority = {"function": 0, "definition": 0, "execution": 0,
                         "activation": 1, "caller": 1, "call": 1, "initialization": 1,
                         "consumer": 3, "input_producer": 2}
        priorities = {identifier: min((role_priority.get(item["role"], 2) for item in own
                                       if item["component_id"] == identifier),
                                      default=role_priority.get(row[1].review_role, 2))
                      for identifier, row in available.items()}

        def fitted(rows):
            rows = with_scope_rows(rows, scope_rows)
            scoped_bindings = [item for item in own if item["component_id"] in {row[0].component_id for row in rows}]
            try:
                prompt, _offered, _ids = complete_review_prompt(block, functions, evidence, rows, [owner],
                    input_limit=max_input_tokens, bindings=scoped_bindings, prior=prior,
                    allow_function_windows=allow_function_windows, call_graph=call_graph)
            except ValueError:
                return None
            return estimate_llm_input_tokens(BATCH_REVIEW_SYSTEM + "\n" + prompt)

        # Scope is shared context, not a function that can be split away. If
        # it cannot fit even without a body, preserve a context blocker rather
        # than falsely attributing the overflow to every complete function.
        if fitted([]) is None:
            plan.reason_code = "review_context_over_budget"
            results.append(plan)
            continue
        # Function-presence tasks may use honest source windows around a
        # visible definition or call. An unrelated remainder is not a
        # presence prerequisite; the review stays unresolved if either link
        # cannot be established from the material actually sent.
        for identifier, row in list(available.items()):
            if fitted([row]) is None:
                plan.unsendable_component_ids.append(identifier)
                del available[identifier]
        remaining = set(available)
        whole_cost = fitted(list(available.values())) if available else None
        if len(available) <= max_candidates and whole_cost is not None:
            groups = [list(available.values())]
        else:
            groups = []
            while remaining:
                seed = min(remaining, key=lambda key: (priorities[key], -len(adjacency[key]), required.index(key)))
                group = [available[seed]]
                # Shared complete callers can occur in several physical packets.
                ordered = sorted((set(available) - {seed}),
                                 key=lambda key: (priorities[key], key not in adjacency[seed], key not in remaining,
                                                  -len(adjacency[key]), required.index(key)))
                for identifier in ordered:
                    if len(group) >= max_candidates:
                        break
                    if identifier not in remaining and identifier not in adjacency[seed]:
                        continue
                    attempt = [*group, available[identifier]]
                    if fitted(attempt) is not None:
                        group = attempt
                groups.append(group)
                remaining.difference_update(row[0].component_id for row in group)
        for index, rows in enumerate(groups):
            rows = with_scope_rows(rows, scope_rows)
            member_ids = {row[0].component_id for row in rows}
            own_bindings = [item for item in own if item["component_id"] in member_ids]
            plan.tasks.append(SourceReviewTask(f"{plan.plan_id}::part::{index + 1}", rows, own_bindings,
                                               fitted(rows) or 0))
        if plan.unsendable_component_ids:
            plan.reason_code = "complete_function_over_budget"
        elif plan.unavailable_component_ids:
            plan.reason_code = "complete_source_unavailable"
        elif not plan.tasks and fitted([]) is None:
            plan.reason_code = "review_context_over_budget"
        results.append(plan)
    return results
