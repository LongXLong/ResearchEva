"""Paper-IR requirements and source-reference guards for semantic review.

These helpers do not interpret program behavior. Semantic judgments remain
model/reviewer judgments; valid citations are necessary, not a proof of them.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from fidelity_eva.system_ir import (
    BEHAVIOR_CHECK_STATUSES,
    BEHAVIOR_REQUIREMENT_FIELDS,
    BehaviorCheck,
    BehaviorCodeReference,
    BehaviorRequirement,
    BehaviorScope,
    PaperFunction,
    SemanticStatus,
    SystemDescription,
)


def behavior_review_scope(function: PaperFunction) -> tuple[BehaviorScope, str]:
    """Keep optional-use capabilities; exclude what cannot be settled by code.

    Actor and phase remain review context: a known external or human actor is
    not automatically treated as missing project code, and offline preparation
    stays in scope. Exclusion covers the paper's own commitment -- a capability
    cited from another paper, a studied third-party system's internal behavior,
    or work the authors say is done by hand -- and also a capability whose
    responsibility the paper leaves unsettled.

    An unsettled capability is not judged. It cannot be confirmed from code,
    because the paper never settles what code would answer it, so judging it
    only spends a review and its follow-ups to record the same uncertainty the
    extraction already recorded. It stays visible in the run report and the
    requirement records, which is where an unsettled responsibility belongs.
    """
    if function.code_review_applicability == "not_applicable":
        return "excluded", function.applicability_basis or (
            "The merge review recorded this capability as outside the repository's code responsibility."
        )
    if function.code_review_applicability == "needs_review":
        # The extraction recorded that it cannot say whose responsibility this
        # is, so a code review has no question to answer: judging it can only
        # spend a review and its follow-ups to restate that uncertainty. The
        # capability stays in the run report and in its requirement records.
        # Only this field triggers the exclusion: `scope_status` and
        # `boundary_status` merely ask for review of a core capability, which
        # is exactly the work this module does.
        return "excluded", (
            function.applicability_basis
            or "The extraction left this capability's code responsibility unsettled, "
               "so code cannot settle it; recorded without a verdict."
        )
    if function.scope_status == "experimental" or function.phase == "experimental_review":
        return "excluded", "The paper marks this unit as experimental validation."
    return "in_scope", "The paper describes a core capability, including optional activation."


def flow_review_scope(relation, functions) -> tuple[BehaviorScope, str]:
    """Determine applicability from paper endpoints, never explanatory prose."""
    endpoints = {item.function_id: item for item in functions}
    selected = [endpoints.get(identifier) for identifier in
                (relation.source_function_id, relation.target_function_id)]
    if any(item is None for item in selected):
        return "needs_review", "missing_endpoint"
    scopes = [behavior_review_scope(item)[0] for item in selected]
    if "excluded" in scopes:
        return "excluded", "experimental_endpoint"
    if "needs_review" in scopes:
        return "needs_review", "unsettled_endpoint_scope"
    return "in_scope", "paper_relation"


def build_behavior_requirements(description: SystemDescription) -> list[BehaviorRequirement]:
    """Generate clauses after paper merge, retaining explicit scope decisions.

    Experimental clauses are retained as excluded records for auditability.
    Only actual paper quotes referenced by the function are offered as anchors;
    a missing anchor is an evidence gap, never an invented paper obligation.
    Whether a particular quote entails a clause still needs semantic review.
    """
    paper_evidence = {item.evidence_id: item for item in description.evidence}
    requirements = []
    for function in description.functions:
        decision, reason = behavior_review_scope(function)
        references = list(dict.fromkeys(
            ref for ref in function.evidence_ids
            if ref in paper_evidence and paper_evidence[ref].kind == "paper_quote"
            and paper_evidence[ref].quote.strip()
        ))
        for field_name in BEHAVIOR_REQUIREMENT_FIELDS:
            for ordinal, clause in enumerate(getattr(function, field_name), 1):
                if not clause.strip():
                    continue
                requirements.append(BehaviorRequirement(
                    requirement_ref=f"{function.function_id}:{field_name}:{ordinal}",
                    function_id=function.function_id, field_name=field_name,
                    ordinal=ordinal, expected_behavior=clause.strip(),
                    paper_evidence_ids=list(references), inputs=list(function.inputs),
                    context_conditions=list(function.required_conditions),
                    scope_decision=decision, scope_reason=reason,
                    phase=function.phase, executor=function.executor,
                    boundary_status=function.boundary_status,
                    scope_status=function.scope_status, required=function.required,
                ))
    return requirements


def requirements_for_function(
    requirements: Iterable[BehaviorRequirement], function_id: str, *, include_excluded: bool = False,
) -> list[BehaviorRequirement]:
    """Select one function without silently dropping uncertain or optional use."""
    return [item for item in requirements if item.function_id == function_id
            and (include_excluded or item.scope_decision != "excluded")]


def _grounded_check(check: BehaviorCheck, requirement: BehaviorRequirement) -> bool:
    """Check structural grounding only; never infer truth from explanation text."""
    return bool(
        requirement.expected_behavior.strip() and check.observed_behavior.strip()
        and check.paper_evidence_ids
        and set(check.paper_evidence_ids) <= set(requirement.paper_evidence_ids)
        and check.code_references
        and (check.status == "supported" and check.proof_basis == "source_support"
             or check.status == "contradicted" and check.proof_basis == "observed_conflict" and check.counterexample.strip())
        and all(isinstance(ref, BehaviorCodeReference) and ref.component_id and ref.evidence_id and ref.locator and ref.source_hash
                for ref in check.code_references)
    )


def aggregate_semantic_status(
    requirements: Iterable[BehaviorRequirement], checks: Iterable[BehaviorCheck],
) -> SemanticStatus:
    """Aggregate current, source-validated checks without reinterpreting code.

    Callers must run parse_behavior_checks on model responses first. Duplicate
    or foreign checks cannot create a fully consistent result. A conflict on a
    settled in-scope requirement remains visible beside unrelated unknowns.
    """
    all_requirements = list(requirements)
    applicable = [item for item in all_requirements if item.scope_decision != "excluded"]
    if not applicable:
        return "not_reviewed"
    by_ref = {item.requirement_ref: item for item in applicable}
    excluded_refs = {item.requirement_ref for item in all_requirements if item.scope_decision == "excluded"}
    supplied = [item for item in checks if item.requirement_ref not in excluded_refs]
    counts = Counter(item.requirement_ref for item in supplied)
    current = {item.requirement_ref: item for item in supplied if counts[item.requirement_ref] == 1}
    if any(
        requirement.scope_decision == "in_scope"
        and (check := current.get(requirement.requirement_ref)) is not None
        and check.status == "contradicted" and _grounded_check(check, requirement)
        for requirement in applicable
    ):
        return "inconsistent"
    if not supplied or (all(item.status == "not_reviewed" for item in supplied)
                        and set(current) <= set(by_ref)):
        return "not_reviewed"
    if len(by_ref) != len(applicable) or set(current) != set(by_ref):
        return "insufficient_evidence"
    if all(
        requirement.scope_decision == "in_scope"
        and current[requirement.requirement_ref].status == "supported"
        and not current[requirement.requirement_ref].open_questions
        and _grounded_check(current[requirement.requirement_ref], requirement)
        for requirement in applicable
    ):
        return "consistent"
    return "insufficient_evidence"


def parse_behavior_checks(
    payload: Any, requirements: Iterable[BehaviorRequirement], source_rows: list[dict[str, Any]],
) -> tuple[list[BehaviorCheck], list[str]]:
    """Guard a model's checks against this request's requirements and source.

    Only paired IDs from the same offered source row establish a citation.
    Invalid claims become insufficient_evidence for that one requirement;
    omitted requirements receive an explicit not_reviewed record. This does
    not verify the model's semantic interpretation of the cited statements.
    """
    applicable = [item for item in requirements if item.scope_decision != "excluded"]
    by_ref = {item.requirement_ref: item for item in applicable}
    issues: list[str] = []
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    ambiguous_pairs: set[tuple[str, str]] = set()
    for row in source_rows:
        component_id, evidence_id = _text(row.get("component_id")), _text(row.get("code_evidence_id"))
        if not component_id or not evidence_id or not _text(row.get("source")) or not _text(row.get("source_hash")) or not _text(row.get("locator")):
            continue
        key = (component_id, evidence_id)
        if key in pairs and pairs[key] != row:
            ambiguous_pairs.add(key)
        pairs[key] = row
    for key in ambiguous_pairs:
        pairs.pop(key, None)
        issues.append(f"ambiguous offered component/evidence pair: {key[0]}/{key[1]}")

    body = payload.get("function_mapping", payload) if isinstance(payload, dict) else payload
    records = body.get("behavior_checks", []) if isinstance(body, dict) else body
    if not isinstance(records, list):
        records = []
        issues.append("behavior_checks must be an array")
    seen: set[str] = set()
    parsed: dict[str, BehaviorCheck] = {}
    for record in records:
        if not isinstance(record, dict):
            issues.append("non-object behavior check was ignored")
            continue
        ref = _text(record.get("requirement_ref"))
        requirement = by_ref.get(ref)
        if requirement is None:
            issues.append(f"behavior check cited an unoffered requirement: {ref!r}")
            continue
        if ref in seen:
            parsed[ref] = BehaviorCheck(ref, "insufficient_evidence",
                                        reason="Multiple checks for one requirement cannot establish a unique verdict.",
                                        open_questions=["Resolve duplicate requirement checks."])
            issues.append(f"{ref}: duplicate behavior check was left unconfirmed")
            continue
        seen.add(ref)
        problems: list[str] = []
        status = _text(record.get("status"))
        if status not in BEHAVIOR_CHECK_STATUSES:
            problems.append("unsupported behavior status")
            status = "insufficient_evidence"
        paper_refs = _texts(record.get("paper_evidence_ids"))
        if any(item not in requirement.paper_evidence_ids for item in paper_refs):
            problems.append("paper citation is not an offered anchor of this requirement")
        paper_refs = [item for item in paper_refs if item in requirement.paper_evidence_ids]
        raw_refs = record.get("code_references", [])
        if not isinstance(raw_refs, list):
            problems.append("code_references must be an array")
            raw_refs = []
        code_refs = []
        seen_pairs: set[tuple[str, str]] = set()
        for citation in raw_refs:
            if not isinstance(citation, dict):
                problems.append("code reference must pair component_id and evidence_id")
                continue
            component_id = _text(citation.get("component_id"))
            evidence_id = _text(citation.get("evidence_id")) or _text(citation.get("code_evidence_id"))
            pair = (component_id, evidence_id)
            row = pairs.get(pair)
            if row is None:
                problems.append("code component and evidence do not pair in an offered source row")
                continue
            if any(_text(citation.get(key)) and _text(citation.get(key)) != _text(row.get(key))
                   for key in ("locator", "source_hash")):
                problems.append("code reference locator or hash differs from the offered source")
                continue
            if pair not in seen_pairs:
                code_refs.append(BehaviorCodeReference(component_id, evidence_id,
                                                      _text(row.get("locator")), _text(row.get("source_hash")),
                                                      [list(span) for span in row.get("offered_line_ranges", [])],
                                                      _text(row.get("packet_sha256"))))
                seen_pairs.add(pair)
        check = BehaviorCheck(
            requirement_ref=ref, status=status,  # type: ignore[arg-type]
            observed_behavior=_text(record.get("observed_behavior")),
            paper_evidence_ids=paper_refs, code_references=code_refs,
            reason=_text(record.get("reason")), open_questions=_texts(record.get("open_questions")),
            proof_basis=_text(record.get("proof_basis")) or "unspecified",
            counterexample=_text(record.get("counterexample")),
        )
        if status == "contradicted" and (check.proof_basis != "observed_conflict" or not check.counterexample):
            problems.append("a conflict needs positive executable evidence and a concrete counterexample; absence from a packet is not proof")
        if status == "supported" and check.proof_basis != "source_support":
            problems.append("support needs an explicit source_support basis")
        if status in ("supported", "contradicted") and not _grounded_check(check, requirement):
            problems.append("a conclusive check needs observed behavior and offered paper/code references")
        if problems:
            check.status = "insufficient_evidence"
            check.open_questions = list(dict.fromkeys([*check.open_questions, *problems]))
            issues.extend(f"{ref}: {problem}" for problem in problems)
        parsed[ref] = check
    return [parsed.get(item.requirement_ref) or BehaviorCheck(
        item.requirement_ref, reason="The review did not return a check for this requirement.",
        open_questions=["This applicable requirement remains unreviewed."],
    ) for item in applicable], issues


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _texts(value: Any) -> list[str]:
    return list(dict.fromkeys(item.strip() for item in (value if isinstance(value, list) else [])
                             if isinstance(item, str) and item.strip()))
