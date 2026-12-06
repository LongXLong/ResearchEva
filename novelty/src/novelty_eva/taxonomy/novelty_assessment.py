"""Deterministic novelty assessment from node and contribution-relation evidence.

The matcher and user-facing reports share this module so that a historical
``related`` verdict can never conceal whether it came from an analogous
relation, a one-sided node overlap, or an unresolved relation.
"""

from __future__ import annotations

from novelty_eva.schemas.taxonomy import (
    TaxonomyEvidenceCompleteness,
    TaxonomyMatchVerdict,
    TaxonomyNodeMatchVerdict,
    TaxonomyNoveltyAssessment,
    TaxonomyNoveltyLocation,
    TaxonomyNoveltyStatus,
    TaxonomyNoveltyType,
    TaxonomyRelationshipMatchVerdict,
)


def assess_novelty(
    problem_verdict: TaxonomyNodeMatchVerdict | str,
    solution_verdict: TaxonomyNodeMatchVerdict | str,
    relationship_verdict: TaxonomyRelationshipMatchVerdict | str,
) -> TaxonomyNoveltyAssessment:
    """Classify novelty from the three independently established evidence layers."""
    problem = TaxonomyNodeMatchVerdict(problem_verdict)
    solution = TaxonomyNodeMatchVerdict(solution_verdict)
    relationship = TaxonomyRelationshipMatchVerdict(relationship_verdict)
    anchored = {TaxonomyNodeMatchVerdict.MATCHED, TaxonomyNodeMatchVerdict.SIMILAR}
    problem_anchored = problem in anchored
    solution_anchored = solution in anchored

    if problem_anchored and solution_anchored:
        if relationship == TaxonomyRelationshipMatchVerdict.EXISTING_RELATION:
            if problem == solution == TaxonomyNodeMatchVerdict.MATCHED:
                return _assessment(
                    TaxonomyNoveltyType.EXISTING_HISTORICAL_CONTRIBUTION,
                    TaxonomyNoveltyStatus.NOT_NOVEL,
                    TaxonomyNoveltyLocation.NONE,
                    TaxonomyEvidenceCompleteness.COMPLETE,
                    TaxonomyMatchVerdict.DUPLICATE,
                )
            return _assessment(
                TaxonomyNoveltyType.HIGHLY_SIMILAR_HISTORICAL_CONTRIBUTION,
                TaxonomyNoveltyStatus.LIMITED_NOVELTY,
                TaxonomyNoveltyLocation.CONTRIBUTION_REFINEMENT,
                TaxonomyEvidenceCompleteness.COMPLETE,
                TaxonomyMatchVerdict.HIGHLY_SIMILAR,
            )
        if relationship == TaxonomyRelationshipMatchVerdict.ANALOGOUS_RELATION:
            return _assessment(
                TaxonomyNoveltyType.ANALOGOUS_HISTORICAL_CONTRIBUTION,
                TaxonomyNoveltyStatus.LIMITED_NOVELTY,
                TaxonomyNoveltyLocation.RELATION_VARIATION,
                TaxonomyEvidenceCompleteness.COMPLETE,
                TaxonomyMatchVerdict.RELATED,
            )
        if relationship == TaxonomyRelationshipMatchVerdict.NOVEL_COMBINATION:
            return _assessment(
                TaxonomyNoveltyType.NEW_COMBINATION_OF_HISTORICAL_COMPONENTS,
                TaxonomyNoveltyStatus.RELATIONAL_NOVELTY,
                TaxonomyNoveltyLocation.RELATION,
                TaxonomyEvidenceCompleteness.COMPLETE,
                TaxonomyMatchVerdict.NOVEL_COMBINATION,
            )
        return _assessment(
            TaxonomyNoveltyType.RELATION_UNRESOLVED,
            TaxonomyNoveltyStatus.UNDETERMINED,
            TaxonomyNoveltyLocation.RELATION,
            TaxonomyEvidenceCompleteness.RELATION_UNRESOLVED,
            TaxonomyMatchVerdict.RELATED,
        )

    if problem_anchored or solution_anchored:
        location = TaxonomyNoveltyLocation.SOLUTION if problem_anchored else TaxonomyNoveltyLocation.PROBLEM
        return _assessment(
            TaxonomyNoveltyType.PARTIAL_HISTORICAL_OVERLAP,
            TaxonomyNoveltyStatus.PARTIAL_NOVELTY,
            location,
            TaxonomyEvidenceCompleteness.PARTIAL,
            TaxonomyMatchVerdict.RELATED,
        )

    return _assessment(
        TaxonomyNoveltyType.NO_HISTORICAL_ANCHOR,
        TaxonomyNoveltyStatus.NOVEL,
        TaxonomyNoveltyLocation.PROBLEM_SOLUTION_RELATION,
        TaxonomyEvidenceCompleteness.SPACE_COVERAGE,
        TaxonomyMatchVerdict.NOVEL,
    )


def assess_novelty_from_payload(decision: dict[str, object]) -> TaxonomyNoveltyAssessment:
    """Derive an assessment from an archived decision without requiring model calls."""
    problem = _mapping(decision.get("problem_match"))
    solution = _mapping(decision.get("solution_match"))
    relationship = _mapping(decision.get("relationship_match"))
    return assess_novelty(
        str(problem.get("verdict") or TaxonomyNodeMatchVerdict.UNMATCHED.value),
        str(solution.get("verdict") or TaxonomyNodeMatchVerdict.UNMATCHED.value),
        str(relationship.get("verdict") or TaxonomyRelationshipMatchVerdict.INSUFFICIENT_EVIDENCE.value),
    )


def assessment_display(assessment: TaxonomyNoveltyAssessment) -> dict[str, str]:
    """Return the stable Chinese presentation fields shared by reports and workbench views."""
    novelty_type = assessment.novelty_type.value
    novelty_status = assessment.novelty_status.value
    novelty_location = assessment.novelty_location.value
    completeness = assessment.evidence_completeness.value
    return {
        "novelty_type": novelty_type,
        "novelty_type_label": {
            "existing_historical_contribution": "Existing Contribution Reproduction",
            "highly_similar_historical_contribution": "Highly Similar Contribution",
            "analogous_historical_contribution": "Analogous Relation Extension",
            "new_combination_of_historical_components": "New Combination of Existing Elements",
            "partial_historical_overlap": "Local Historical Overlap",
            "no_historical_anchor": "No Historical Anchor",
            "relation_unresolved": "Unresolved Relation Evidence",
        }[novelty_type],
        "novelty_status": novelty_status,
        "novelty_status_label": {
            "not_novel": "Not novel",
            "limited_novelty": "Limited novelty",
            "relational_novelty": "Relational novelty",
            "partial_novelty": "Local novelty",
            "novel": "Novel",
            "undetermined": "Undetermined relation novelty",
        }[novelty_status],
        "novelty_location": novelty_location,
        "novelty_location_label": {
            "none": "No distinct novelty location identified",
            "contribution_refinement": "Refinement of an existing contribution",
            "relation_variation": "Local variation in the problem-solution relation",
            "problem": "Problem dimension",
            "solution": "Solution dimension",
            "problem_solution_relation": "Problem, solution, and their relation",
            "relation": "Problem-solution relation",
        }[novelty_location],
        "evidence_completeness": completeness,
        "evidence_completeness_label": {
            "complete": "Complete relation evidence",
            "partial": "Partial node evidence",
            "space_coverage": "Landscape coverage evidence",
            "relation_unresolved": "Relation evidence awaiting verification",
        }[completeness],
    }


def _assessment(
    novelty_type: TaxonomyNoveltyType,
    novelty_status: TaxonomyNoveltyStatus,
    novelty_location: TaxonomyNoveltyLocation,
    evidence_completeness: TaxonomyEvidenceCompleteness,
    legacy_verdict: TaxonomyMatchVerdict,
) -> TaxonomyNoveltyAssessment:
    return TaxonomyNoveltyAssessment(
        novelty_type=novelty_type,
        novelty_status=novelty_status,
        novelty_location=novelty_location,
        evidence_completeness=evidence_completeness,
        legacy_verdict=legacy_verdict,
    )


def _mapping(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}
