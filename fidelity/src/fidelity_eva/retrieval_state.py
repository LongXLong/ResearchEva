"""Persistent per-commitment retrieval state, separate from semantic judgments.

Reading or offering source only records acquisition. A trusted, validated
review may resolve a question; retrieval success cannot certify a capability.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from typing import Any


EVIDENCE_NEEDS = frozenset({"responsibility", "function_body", "activation", "input_producer",
                            "result_consumer", "source_delivery"})


def _question_rows(value):
    """Accept old prose and explicit routing hints without guessing from words."""
    values = [value] if isinstance(value, (str, dict)) else _items(value)
    for item in values:
        if isinstance(item, str) and item.strip():
            yield {"text": item.strip(), "evidence_need": "responsibility"}
        elif isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
            need = item.get("evidence_need", "responsibility")
            yield {"text": item["text"].strip(),
                   "evidence_need": need if isinstance(need, str) and need in EVIDENCE_NEEDS else "responsibility",
                   "related_component_ids": [identifier for identifier in _items(item.get("related_component_ids"))
                                             if isinstance(identifier, str) and identifier]}


def _get(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _items(value):
    return value if isinstance(value, (list, tuple)) else []


def _texts(value):
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return [item.strip() for item in _items(value) if isinstance(item, str) and item.strip()]


def _judgments(mapping):
    return _items(_get(mapping, "commitment_judgments", _get(mapping, "commitments", [])))


@dataclass
class SearchQuestion:
    question_id: str
    text: str
    evidence_need: str = "responsibility"
    related_component_ids: list[str] = field(default_factory=list)
    reviewer_resolution: dict[str, Any] = field(default_factory=dict)
    anchor_roles: dict[str, list[str]] = field(default_factory=dict)
    required_component_ids: list[str] = field(default_factory=list)
    delivery_gaps: list[dict[str, Any]] = field(default_factory=list)
    routing_progress: list[dict[str, Any]] = field(default_factory=list)

    @property
    def resolved(self) -> bool:
        return bool(self.reviewer_resolution)


@dataclass
class CommitmentSearchState:
    block_id: str
    commitment_id: str
    questions: list[SearchQuestion] = field(default_factory=list)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = ""
    evidence_bindings: list[dict[str, Any]] = field(default_factory=list)
    paper_evidence_ids: list[str] = field(default_factory=list)
    function_ids: list[str] = field(default_factory=list)

    @property
    def open_questions(self) -> list[SearchQuestion]:
        return [question for question in self.questions if not question.resolved]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_review_references(mapping, commitment_id=None) -> list[dict[str, Any]]:
    """Collect paired citations without losing ownership, quote, or role.

    Empty ownership denotes a block-level citation, never every commitment.
    The optional filter returns only references explicitly owned by its target.
    Both parsed mappings and older/raw review dictionaries are supported.
    """
    result = []
    seen = set()

    def collect(check, owner, origin):
        for reference in _items(_get(check, "code_references", [])):
            if not isinstance(reference, dict):
                continue
            actual_owner = reference.get("commitment_id") or owner
            if commitment_id is not None and actual_owner != commitment_id:
                continue
            row = {**reference, "commitment_id": actual_owner,
                   "review_source": origin}
            key = (actual_owner, row.get("component_id"), row.get("evidence_id"),
                   row.get("quote"), row.get("role"))
            if key not in seen:
                result.append(row)
                seen.add(key)

    collect(_get(mapping, "capability_check", {}), "", "capability_check")
    for check in _items(_get(mapping, "core_gap_checks", [])):
        collect(check, _get(check, "commitment_id", ""), "core_gap_checks")
    for judgment in _judgments(mapping):
        owner = _get(judgment, "commitment_id", "")
        collect(judgment, owner, "commitment_judgments")
        for name in ("execution_evidence", "capability_check"):
            collect(_get(judgment, name, {}), owner, f"commitment_judgments.{name}")
        for check in _items(_get(judgment, "core_gap_checks", [])):
            collect(check, owner, "commitment_judgments.core_gap_checks")
    # Raw reviews sometimes cite structured locations before the parser has
    # projected them to display strings. Those references remain useful anchors.
    for name, role in (("entry_points", "entry"), ("code_locations", "execution")):
        references = [{"role": role, **row} for row in _items(_get(mapping, name, []))
                      if isinstance(row, dict)]
        collect({"code_references": references}, "", name)
    return result


def collect_review_questions(mapping, commitment_id=None) -> list[dict[str, Any]]:
    """Keep all questions, assigning only explicit per-commitment ownership.

    Top-level copies of per-commitment questions are display summaries and are
    deduplicated; other block questions keep empty ownership.
    """
    result = []
    seen = set()
    owned_texts = set()

    by_key = {}

    def collect(value, owner, origin, components=(), roles=None):
        for question in _question_rows(value):
            text = question["text"]
            if owner:
                owned_texts.add(text)
            if commitment_id is not None and owner != commitment_id:
                continue
            key = (owner, text)
            if key not in seen:
                row = {"commitment_id": owner, "text": text,
                                "evidence_need": question["evidence_need"],
                                "related_component_ids": list(dict.fromkeys([
                                    *question.get("related_component_ids", []), *components])),
                                "anchor_roles": dict(roles or {}),
                               "review_source": origin}
                result.append(row)
                by_key[key] = row
                seen.add(key)
            else:
                row = by_key[key]
                if question["evidence_need"] != "responsibility":
                    row["evidence_need"] = question["evidence_need"]
                row["related_component_ids"] = list(dict.fromkeys([
                    *row["related_component_ids"], *question.get("related_component_ids", []), *components]))

    for judgment in _judgments(mapping):
        owner = _get(judgment, "commitment_id", "")
        references = collect_review_references(mapping, owner)
        components = list(dict.fromkeys(ref.get("component_id") for ref in references if ref.get("component_id")))
        roles = {}
        for reference in references:
            identifier = reference.get("component_id")
            if identifier:
                roles.setdefault(reference.get("role", "execution"), []).append(identifier)
        roles = {role: list(dict.fromkeys(ids)) for role, ids in roles.items()}
        collect(_get(judgment, "unresolved", ""), owner, "commitment_judgments", components, roles)
        for name in ("execution_evidence", "capability_check"):
            collect(_get(_get(judgment, name, {}), "open_questions", []), owner,
                    f"commitment_judgments.{name}", components, roles)
    collect([row for row in _question_rows(_get(mapping, "unresolved", [])) if row["text"] not in owned_texts],
            "", "unresolved")
    collect([row for row in _question_rows(_get(_get(mapping, "capability_check", {}),
                                              "open_questions", [])) if row["text"] not in owned_texts],
            "", "capability_check")
    for check in _items(_get(mapping, "core_gap_checks", [])):
        collect(_get(check, "open_questions", []), _get(check, "commitment_id", ""),
                "core_gap_checks")
    return result


def _add_question(state, text, evidence_need="responsibility", components=(), anchor_roles=None):
    existing = next((question for question in state.questions if question.text == text), None)
    if existing is None:
        digest = sha256("\0".join((state.block_id, state.commitment_id, evidence_need, text))
                        .encode("utf-8")).hexdigest()[:16]
        existing = SearchQuestion(f"SQ_{digest}", text, evidence_need)
        state.questions.append(existing)
    elif evidence_need != "responsibility":
        # Refining a prose question must retain its checkpoint identity.
        existing.evidence_need = evidence_need
    existing.related_component_ids = list(dict.fromkeys([
        *existing.related_component_ids, *components,
    ]))
    for role, identifiers in (anchor_roles or {}).items():
        existing.anchor_roles[role] = list(dict.fromkeys([*existing.anchor_roles.get(role, []), *identifiers]))
    existing.reviewer_resolution = {}
    return existing


def build_commitment_search_states(block, functions, previous_mapping=None) -> list[CommitmentSearchState]:
    """Seed a capability question per commitment; functions are context only."""
    block_id = _get(block, "block_id", "")
    function_rows = list(functions.values()) if isinstance(functions, dict) else list(functions)
    wanted = set(_items(_get(block, "function_ids", [])))
    function_ids = [_get(function, "function_id", "") for function in function_rows
                    if _get(function, "function_id", "") in wanted]
    states = []
    for commitment in _items(_get(block, "commitments", [])):
        state = CommitmentSearchState(block_id, _get(commitment, "commitment_id", ""),
                                      paper_evidence_ids=list(_items(_get(commitment, "evidence_ids", []))),
                                      function_ids=list(function_ids))
        statement = _get(commitment, "statement", "") or _get(block, "name", "")
        _add_question(state, statement, "function_body")
        states.append(state)
    if not states:
        state = CommitmentSearchState(block_id, "", paper_evidence_ids=list(
                                      _items(_get(block, "evidence_ids", []))), function_ids=function_ids)
        _add_question(state, _get(block, "purpose", "") or _get(block, "name", ""), "function_body")
        states.append(state)
    if previous_mapping is not None:
        update_commitment_search_states(states, mapping=previous_mapping)
    return states


def serialize_search_states(states) -> list[dict[str, Any]]:
    return [state.to_dict() for state in states]


def restore_search_states(rows) -> list[CommitmentSearchState]:
    """Restore exact question IDs and attempts without resetting progress."""
    states = []
    for row in _items(rows):
        if not isinstance(row, dict):
            continue
        questions = [SearchQuestion(
            question_id=item.get("question_id", ""), text=item.get("text", ""),
            evidence_need=item.get("evidence_need", "responsibility"),
            related_component_ids=list(item.get("related_component_ids") or []),
            reviewer_resolution=dict(item.get("reviewer_resolution") or {}),
            anchor_roles={role: list(_items(ids)) for role, ids in
                          (item.get("anchor_roles") or {}).items()},
            required_component_ids=list(item.get("required_component_ids") or []),
            delivery_gaps=[dict(gap) for gap in _items(item.get("delivery_gaps")) if isinstance(gap, dict)],
            routing_progress=[dict(progress) for progress in _items(item.get("routing_progress"))
                              if isinstance(progress, dict)],
        ) for item in _items(row.get("questions")) if isinstance(item, dict)]
        states.append(CommitmentSearchState(
            block_id=row.get("block_id", ""), commitment_id=row.get("commitment_id", ""),
            questions=questions, attempts=[dict(item) for item in _items(row.get("attempts"))
                                         if isinstance(item, dict)],
            stop_reason=row.get("stop_reason", ""),
            evidence_bindings=[dict(item) for item in _items(row.get("evidence_bindings"))
                               if isinstance(item, dict)],
            paper_evidence_ids=list(row.get("paper_evidence_ids") or []),
            function_ids=list(row.get("function_ids") or []),
        ))
    return states


def _accepted_resolution(mapping, judgment, reviewer_validated):
    if not reviewer_validated or judgment is None:
        return None
    status = _get(judgment, "status", "")
    owner = _get(judgment, "commitment_id", "")
    if _get(judgment, "unresolved", "") or collect_review_questions(mapping, owner):
        return None
    if status == "implemented":
        check = _get(judgment, "execution_evidence", _get(judgment, "capability_check", {}))
        if _get(check, "validation_status", "") != "accepted":
            return None
    elif status in {"partially_implemented", "not_found"}:
        checks = [*_items(_get(judgment, "core_gap_checks", [])),
                  *(check for check in _items(_get(mapping, "core_gap_checks", []))
                    if _get(check, "commitment_id", "") == owner)]
        if not _get(judgment, "gap_impact", "") or not any(
                _get(check, "validation_status", "") == "accepted"
                and _get(check, "commitment_id", owner) == owner
                for check in checks):
            return None
    else:
        return None
    return {"status": status, "validation_status": "accepted",
            "code_references": collect_review_references(mapping, owner)}


def update_commitment_search_states(states, mapping=None, *, read_rows=(), offered_rows=(),
                                    reviewer_validated=False, attempt=None, stop_reason=None):
    """Update in place and return states; acquisition never closes questions.

    ``reviewer_validated`` is supplied by the trusted local review validator,
    and still requires an accepted certificate for this particular commitment.
    """
    by_id = {(state.block_id, state.commitment_id): state for state in states}
    block_id = _get(mapping, "block_id", states[0].block_id if states else "")
    if mapping is not None:
        for question in collect_review_questions(mapping):
            key = (block_id, question["commitment_id"])
            if key not in by_id:
                # A block-level question remains a single, separate search
                # target rather than being broadcast to unrelated commitments.
                if question["commitment_id"]:
                    continue
                state = CommitmentSearchState(block_id, "")
                by_id[key] = state
                states.append(state)
            _add_question(by_id[key], question["text"], question["evidence_need"],
                          question["related_component_ids"], question.get("anchor_roles"))
        judgments = {_get(item, "commitment_id", ""): item for item in _judgments(mapping)}
        for state in states:
            judgment = judgments.get(state.commitment_id)
            if not state.commitment_id:
                judgment = mapping
            if judgment is not None and _get(judgment, "status", "") in {
                    "insufficient_evidence", "not_reviewed"}:
                for question in state.questions:
                    question.reviewer_resolution = {}
            resolution = _accepted_resolution(mapping, judgment, reviewer_validated)
            if resolution is not None:
                for question in state.questions:
                    question.reviewer_resolution = dict(resolution)
            if state.open_questions:
                state.stop_reason = ""
    for state in states:
        refs = collect_review_references(mapping, state.commitment_id) if mapping is not None else []
        for kind, rows in (("read", read_rows), ("offered", offered_rows)):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                owners = _items(row.get("commitment_ids", []))
                owners = [*owners, *(binding.get("commitment_id") for binding in _items(row.get("evidence_bindings", []))
                                    if isinstance(binding, dict) and binding.get("block_id") == state.block_id)]
                explicitly_owned = row.get("commitment_id") == state.commitment_id or state.commitment_id in owners
                matching = [ref for ref in refs if ref.get("component_id") == row.get("component_id")]
                if not explicitly_owned and not matching:
                    continue
                evidence_id = row.get("code_evidence_id", row.get("evidence_id", ""))
                for role in dict.fromkeys(ref.get("role", "execution") for ref in matching) or [row.get("role", "execution")]:
                    binding = next((item for item in state.evidence_bindings
                                    if item.get("component_id") == row.get("component_id")
                                    and item.get("evidence_id") == evidence_id and item.get("role") == role), None)
                    if binding is None:
                        binding = {"block_id": state.block_id, "commitment_id": state.commitment_id,
                                   "component_id": row.get("component_id"), "role": role,
                                   "evidence_id": evidence_id, "read": False, "offered": False}
                        state.evidence_bindings.append(binding)
                    binding[kind] = True
                    if kind == "offered":
                        for name in ("packet_id", "offered_line_ranges", "truncated", "source_hash"):
                            if name in row:
                                binding[name] = row[name]
        if attempt is not None:
            owner = attempt.get("commitment_id")
            if owner is None or owner == state.commitment_id:
                state.attempts.append(dict(attempt))
        if stop_reason is not None:
            state.stop_reason = stop_reason
    return states


def record_question_progress(states, action, *, component_ids=(), linked_component_ids=()):
    """Persist routing progress for the requesting questions; never certify semantics."""
    question_ids = set(action.get("question_ids") or ())
    kind = action.get("kind", "")
    explicit_target = action.get("component_id")
    # Broad lexical hits are tentative. Only an explicit targeted read or an
    # actual static connection establishes a required delivery target.
    required = list(dict.fromkeys([*([explicit_target] if explicit_target else []), *linked_component_ids]))
    for state in states:
        for question in state.questions:
            if question.question_id not in question_ids:
                continue
            question.required_component_ids = list(dict.fromkeys([*question.required_component_ids, *required]))
            question.related_component_ids = list(dict.fromkeys([*question.related_component_ids, *required]))
            progress = {"kind": kind, "component_id": explicit_target,
                        "read_component_ids": list(component_ids),
                        "linked_component_ids": list(linked_component_ids), "candidate_only": True}
            if progress not in question.routing_progress:
                question.routing_progress.append(progress)


def update_question_delivery(states, delivery):
    """Remember exactly what failed to reach review, separate from a verdict."""
    by_id = {question.question_id: question for state in states for question in state.questions}
    for row in delivery:
        question = by_id.get(row.get("question_id"))
        if question is None:
            continue
        question.delivery_gaps = [{"component_id": identifier, "reason": reason}
                                 for key, reason in (("truncated_component_ids", "truncated"),
                                                     ("deferred_component_ids", "not_offered"),
                                                     ("unavailable_component_ids", "unavailable"))
                                 for identifier in row.get(key, [])]
