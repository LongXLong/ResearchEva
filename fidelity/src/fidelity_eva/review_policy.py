"""Deterministic scope and follow-up decisions shared by review stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from fidelity_eva.system_behavior import behavior_review_scope


@dataclass(frozen=True)
class FollowupDecision:
    action: Literal["stop", "search_materials"]
    reason_code: str
    requirement_refs: list[str] = field(default_factory=list)
    required: bool = False
    first_review: bool = False


def flow_review_scope(description: Any, relation: Any) -> tuple[str, str]:
    functions = {item.function_id: item for item in description.functions}
    endpoints = [functions.get(identifier) for identifier in
                 (relation.source_function_id, relation.target_function_id)]
    # An endpoint the extraction left unsettled is reported as such: the
    # capability is excluded from judging, and this reason is the accurate one.
    unsettled = [item for item in endpoints
                 if item is not None and item.code_review_applicability == "needs_review"]
    if unsettled:
        return "needs_review", "unsettled_commitment"
    excluded = [item for item in endpoints
                if item is not None and behavior_review_scope(item)[0] == "excluded"]
    if excluded:
        code = ("not_applicable_commitment"
                if any(item.code_review_applicability == "not_applicable" for item in excluded)
                else "experimental_scope")
        return "excluded", code
    if any(item is None for item in endpoints):
        return "needs_review", "missing_endpoint"
    return "in_scope", ""


def block_followup(mapping: Any, *, already_attempted: bool = False) -> FollowupDecision:
    if already_attempted:
        return FollowupDecision("stop", "followup_limit_reached")
    if mapping.execution_status != "completed":
        return FollowupDecision("stop", "initial_review_incomplete")
    check = getattr(mapping, "capability_check", {})
    if check.get("open_questions") or check.get("validation_status") == "rejected":
        return FollowupDecision("search_materials", "core_execution_unresolved", required=True)
    if _commitment_gaps_remain(mapping):
        # A block establishes once most of its functions are confirmed, so an
        # unconfirmed function can sit inside a block that reads as
        # implemented. Its gap still gets the one bounded search the follow-up
        # allows: the block verdict answers whether the capability exists, not
        # whether this particular function can be found.
        return FollowupDecision("search_materials", "commitment_gap", required=True)
    if mapping.status not in {"partially_implemented", "not_found", "insufficient_evidence"}:
        return FollowupDecision("stop", "no_open_gap")
    return FollowupDecision("search_materials", "presence_gap", required=True)


def _commitment_gaps_remain(mapping: Any) -> bool:
    """Does any commitment of this block still carry its own recorded gap?"""
    for judgment in getattr(mapping, "commitment_judgments", []) or []:
        if getattr(judgment, "status", "") in {"partially_implemented", "not_found"}:
            return True
    return False


def function_followup(mapping: Any, requirements: list[Any], *, already_attempted: bool = False) -> FollowupDecision:
    if already_attempted:
        return FollowupDecision("stop", "followup_limit_reached")
    applicable = {item.requirement_ref for item in requirements if item.scope_decision != "excluded"}
    if not applicable:
        return FollowupDecision("stop", "no_applicable_requirement")
    first_review = (mapping.execution_status == "not_scheduled"
                    and mapping.review_skip_reason == "no_readable_source")
    if mapping.execution_status != "completed" and not first_review:
        return FollowupDecision("stop", mapping.review_skip_reason or "initial_review_incomplete")
    current = {item.requirement_ref: item for item in mapping.behavior_checks}
    gaps = [identifier for identifier in applicable if identifier not in current
            or current[identifier].status in {"insufficient_evidence", "not_reviewed"}
            or current[identifier].status == "supported" and current[identifier].open_questions]
    refs = [item.requirement_ref for item in requirements if item.requirement_ref in gaps]
    if not refs:
        return FollowupDecision("stop", "no_open_gap")
    return FollowupDecision("search_materials", "no_readable_source" if first_review else "behavior_gap",
                            refs, required=True, first_review=first_review)


def unsent_budget_recovery(error: Any, *, enabled: bool, blocked: bool = False) -> bool:
    from fidelity_eva.llm.client import LLMBudgetError

    usage = getattr(error, "usage", None)
    permanent = getattr(error, "reason_code", "") in {
        "complete_function_over_budget", "complete_source_unavailable", "complete_source_requires_split",
        "complete_source_changed", "review_context_over_budget"}
    return bool(enabled and not blocked and not permanent and isinstance(error, LLMBudgetError) and usage is not None
                and usage.calls == 0 and usage.http_attempts == 0)
