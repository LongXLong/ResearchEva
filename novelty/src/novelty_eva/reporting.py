"""User-facing reports for taxonomy-based novelty evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from novelty_eva.schemas.evaluation import IdeaInput
from novelty_eva.schemas.taxonomy import TaxonomyNode, TaxonomyTreeKind
from novelty_eva.storage.taxonomy_repository import TaxonomySpaceRepository
from novelty_eva.taxonomy.novelty_assessment import assessment_display, assess_novelty_from_payload


REPORT_SCHEMA_VERSION = "1.2"


def build_report(
    idea: IdeaInput,
    evaluation: dict[str, object],
    repository: TaxonomySpaceRepository,
) -> dict[str, object]:
    """Build a report only from the persisted evaluation result and taxonomy evidence."""
    decision = _mapping(evaluation.get("decision"))
    idea_card = _mapping(evaluation.get("idea_card"))
    problem_match = _mapping(decision.get("problem_match"))
    solution_match = _mapping(decision.get("solution_match"))
    relationship_match = _mapping(decision.get("relationship_match"))
    problem_nodes = _nodes_by_id(repository, TaxonomyTreeKind.PROBLEM)
    solution_nodes = _nodes_by_id(repository, TaxonomyTreeKind.SOLUTION)
    edges = repository.edges().edges

    problem_node = problem_nodes.get(str(problem_match.get("leaf_id") or ""))
    solution_node = solution_nodes.get(str(solution_match.get("leaf_id") or ""))
    selected_edge = next(
        (edge for edge in edges if edge.edge_id == relationship_match.get("edge_id")),
        None,
    )
    problem_references = _candidate_references(evaluation.get("problem_candidates"), problem_node)
    solution_references = _candidate_references(evaluation.get("solution_candidates"), solution_node)

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_type": "taxonomy_novelty_evaluation",
        "idea": {
            "idea_id": idea.idea_id,
            "title": idea.title,
            "problem_text": idea.problem_text,
            "solution_text": idea.solution_text,
        },
        "input_source": _mapping(evaluation.get("input_source")),
        "method": {
            "problem_solution_matching": "The semantic model independently assesses relations to problem and solution nodes.",
            "relationship_verification": "The system jointly retrieves paper contribution edges, then independently checks research subjects, problems, technical mechanisms, and contribution claims. Connected endpoints alone do not establish duplication.",
            "scope": "Conclusions are relative to the currently frozen domain Research Landscape.",
        },
        "problem_space": {
            "standardized_problem": _mapping(idea_card.get("problem")),
            "match": _match_snapshot(problem_match, problem_node, problem_nodes),
            "existing_solutions": _linked_nodes(problem_node, edges, solution_nodes, "solution"),
            "retrieved_references": problem_references,
            "conclusion": _node_conclusion("Problem", problem_match, problem_node),
        },
        "solution_space": {
            "standardized_solution": _mapping(idea_card.get("solution")),
            "match": _match_snapshot(solution_match, solution_node, solution_nodes),
            "major_solved_problems": _linked_nodes(solution_node, edges, problem_nodes, "problem"),
            "retrieved_references": solution_references,
            "conclusion": _node_conclusion("Solution", solution_match, solution_node),
        },
        "problem_solution_relation": {
            "idea_relation": {
                "problem": _short_label(idea_card.get("problem")),
                "solution": _short_label(idea_card.get("solution")),
            },
            "match": {
                "verdict": relationship_match.get("verdict", "insufficient_evidence"),
                "reason": relationship_match.get("reason", ""),
                "aligned_dimensions": relationship_match.get("aligned_dimensions", []),
                "shared_core_aspects": relationship_match.get("shared_core_aspects", []),
                "essential_differences": relationship_match.get("essential_differences", []),
                "edge": _edge_snapshot(selected_edge, problem_nodes, solution_nodes),
            },
            "conclusion": _relationship_conclusion(relationship_match, selected_edge),
        },
        "summary": _summary(decision),
    }


def write_report(
    idea: IdeaInput,
    evaluation: dict[str, object],
    repository: TaxonomySpaceRepository,
    output_dir: Path,
    *,
    filename_stem: str = "novelty_evaluation_report",
) -> tuple[Path, Path]:
    """Write JSON and Markdown reports to one durable output directory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(idea, evaluation, repository)
    json_path = output_dir / f"{filename_stem}.json"
    markdown_path = output_dir / f"{filename_stem}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def render_markdown(report: dict[str, object]) -> str:
    """Render a concise report following the problem-solution-relation structure."""
    idea = _mapping(report.get("idea"))
    problem_space = _mapping(report.get("problem_space"))
    solution_space = _mapping(report.get("solution_space"))
    relation = _mapping(report.get("problem_solution_relation"))
    summary = _mapping(report.get("summary"))
    lines = [
        "# Idea Novelty Assessment",
        "",
        f"Candidate: {idea.get('title') or idea.get('idea_id') or 'Untitled idea'}",
        f"Idea ID: `{idea.get('idea_id', '')}`",
        "",
    ]
    input_source = _mapping(report.get("input_source"))
    if input_source:
        lines.extend([
            "Input paper: " + _citation_text(input_source),
            f"Parsed full-text characters: {input_source.get('source_char_count', 'Not recorded')}",
            "",
        ])
    lines.extend([
        "## 1. Problem-Space Mapping",
        "",
        "### Normalized Problem",
        "",
        _draft_text(_mapping(problem_space.get("standardized_problem"))),
        "",
        "### Semantic Match",
        "",
        _match_text(_mapping(problem_space.get("match"))),
        "",
        "### Existing Solutions",
        "",
    ])
    lines.extend(_linked_node_lines(problem_space.get("existing_solutions"), "No verifiable historical solution relation was found for the matched problem."))
    lines.extend(["", "### Retrieved Reference Nodes", ""])
    lines.extend(_reference_lines(problem_space.get("retrieved_references")))
    lines.extend(["", f"Problem-space conclusion: {problem_space.get('conclusion', '')}", "", "## 2. Solution-Space Mapping", "", "### Normalized Solution", "", _draft_text(_mapping(solution_space.get("standardized_solution"))), "", "### Semantic Match", "", _match_text(_mapping(solution_space.get("match"))), "", "### Main Problems Addressed", ""])
    lines.extend(_linked_node_lines(solution_space.get("major_solved_problems"), "No verifiable historical problem relation was found for the matched solution."))
    lines.extend(["", "### Retrieved Reference Nodes", ""])
    lines.extend(_reference_lines(solution_space.get("retrieved_references")))
    lines.extend(["", f"Solution-space conclusion: {solution_space.get('conclusion', '')}", "", "## 3. Problem-Solution Relation Verification", ""])
    idea_relation = _mapping(relation.get("idea_relation"))
    lines.extend([f"Candidate relation: {idea_relation.get('problem', '')} -> {idea_relation.get('solution', '')}", ""])
    relation_match = _mapping(relation.get("match"))
    lines.append(f"Relation judgment: {_relationship_label(str(relation_match.get('verdict', '')))}")
    if relation_match.get("reason"):
        lines.append(f"Rationale: {relation_match['reason']}")
    aligned_dimensions = relation_match.get("aligned_dimensions")
    if isinstance(aligned_dimensions, list) and aligned_dimensions:
        lines.append(f"Aligned core dimensions: {', '.join(str(item) for item in aligned_dimensions)}")
    shared_core_aspects = relation_match.get("shared_core_aspects")
    if isinstance(shared_core_aspects, list) and shared_core_aspects:
        lines.append(f"Shared core aspects: {'; '.join(str(item) for item in shared_core_aspects)}")
    essential_differences = relation_match.get("essential_differences")
    if isinstance(essential_differences, list) and essential_differences:
        lines.append(f"Key differences: {'; '.join(str(item) for item in essential_differences)}")
    edge = _mapping(relation_match.get("edge"))
    if edge:
        lines.extend(["", f"Historical relation: {edge.get('problem_label', '')} -> {edge.get('solution_label', '')}", f"Source paper: {_citation_text(_mapping(edge.get('citation')))}", f"Contribution edge: `{edge.get('edge_id', '')}`"])
        lines.extend(_evidence_lines(edge.get("evidence")))
    lines.extend([
        "",
        f"Relation conclusion: {relation.get('conclusion', '')}",
        "",
        "## 4. Overall Conclusion",
        "",
        f"Novelty category: {summary.get('novelty_type_label', '')}",
        f"Novelty judgment: {summary.get('novelty_status_label', '')}",
        f"Novelty location: {summary.get('novelty_location_label', '')}",
        f"Evidence completeness: {summary.get('evidence_completeness_label', '')}",
        f"Confidence: {_confidence_text(summary.get('confidence'))}",
    ])
    if summary.get("basis"):
        lines.extend(["", "Rationale:"])
        lines.extend(f"- {item}" for item in summary["basis"])
    lines.extend(["", "## 5. Assessment Scope", "", str(_mapping(report.get("method")).get("scope", "")), ""])
    return "\n".join(lines)


def _nodes_by_id(repository: TaxonomySpaceRepository, tree: TaxonomyTreeKind) -> dict[str, TaxonomyNode]:
    return {node.node_id: node for node in repository.tree(tree).nodes}


def _match_snapshot(match: dict[str, object], node: TaxonomyNode | None, nodes: dict[str, TaxonomyNode]) -> dict[str, object]:
    snapshot: dict[str, object] = {
        "verdict": match.get("verdict", "unmatched"),
        "reason": match.get("reason", ""),
    }
    if node is not None:
        snapshot["node"] = _node_snapshot(node, nodes)
    return snapshot


def _node_snapshot(node: TaxonomyNode, nodes: dict[str, TaxonomyNode]) -> dict[str, object]:
    return {
        "leaf_id": node.node_id,
        "label": node.label,
        "definition": node.definition,
        "summary": node.summary,
        "paper_id": node.paper_id,
        "contribution_id": node.contribution_id,
        "path": _path(node, nodes),
        "evidence": [item.model_dump(mode="json") for item in node.evidence[:2]],
    }


def _linked_nodes(
    node: TaxonomyNode | None,
    edges: list,
    opposite_nodes: dict[str, TaxonomyNode],
    opposite_side: str,
) -> list[dict[str, object]]:
    if node is None:
        return []
    result: list[dict[str, object]] = []
    seen: set[str] = set()
    for edge in edges:
        target_id = ""
        if opposite_side == "solution" and edge.problem_leaf_id == node.node_id:
            target_id = edge.solution_leaf_id
        elif opposite_side == "problem" and edge.solution_leaf_id == node.node_id:
            target_id = edge.problem_leaf_id
        target = opposite_nodes.get(target_id)
        if target is None or target.node_id in seen:
            continue
        seen.add(target.node_id)
        result.append({
            "node": _node_snapshot(target, opposite_nodes),
            "edge_id": edge.edge_id,
            "citation": _citation_from_evidence(edge.evidence, edge.paper_id),
        })
    return result[:5]


def _candidate_references(candidates: object, selected: TaxonomyNode | None) -> list[dict[str, object]]:
    if not isinstance(candidates, list):
        return []
    references: list[dict[str, object]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict) or candidate.get("leaf_id") == getattr(selected, "node_id", None):
            continue
        references.append({
            "leaf_id": candidate.get("leaf_id"),
            "label": candidate.get("label"),
            "definition": candidate.get("definition"),
            "paper_id": candidate.get("paper_id"),
            "path": candidate.get("path", []),
        })
    return references[:3]


def _edge_snapshot(edge, problems: dict[str, TaxonomyNode], solutions: dict[str, TaxonomyNode]) -> dict[str, object] | None:
    if edge is None:
        return None
    return {
        "edge_id": edge.edge_id,
        "paper_id": edge.paper_id,
        "contribution_id": edge.contribution_id,
        "problem_label": problems.get(edge.problem_leaf_id).label if edge.problem_leaf_id in problems else edge.problem_leaf_id,
        "solution_label": solutions.get(edge.solution_leaf_id).label if edge.solution_leaf_id in solutions else edge.solution_leaf_id,
        "citation": _citation_from_evidence(edge.evidence, edge.paper_id),
        "evidence": [item.model_dump(mode="json") for item in edge.evidence[:2]],
    }


def _citation_from_evidence(evidence: list, paper_id: str | None) -> dict[str, object]:
    first = evidence[0] if evidence else None
    return {
        "paper_id": getattr(first, "paper_id", None) or paper_id,
        "title": getattr(first, "title", None),
        "year": getattr(first, "year", None),
        "venue": getattr(first, "venue", None),
    }


def _summary(decision: dict[str, object]) -> dict[str, object]:
    problem = _mapping(decision.get("problem_match"))
    solution = _mapping(decision.get("solution_match"))
    relationship = _mapping(decision.get("relationship_match"))
    assessment = assess_novelty_from_payload(decision)
    labels = assessment_display(assessment)
    return {
        "verdict": assessment.legacy_verdict.value,
        "novelty_assessment": assessment.model_dump(mode="json"),
        **labels,
        "confidence": decision.get("confidence"),
        "basis": [
            f"Problem-node judgment: {_node_label(str(problem.get('verdict', 'unmatched')))}.",
            f"Solution-node judgment: {_node_label(str(solution.get('verdict', 'unmatched')))}.",
            f"Problem-solution relation judgment: {_relationship_label(str(relationship.get('verdict', 'insufficient_evidence')))}.",
            *([f"Shared core aspects: {'; '.join(str(item) for item in relationship['shared_core_aspects'])}."] if relationship.get("shared_core_aspects") else []),
            *([f"Key differences: {'; '.join(str(item) for item in relationship['essential_differences'])}."] if relationship.get("essential_differences") else []),
            *([str(decision["reason"])] if decision.get("reason") else []),
        ],
    }


def _node_conclusion(side: str, match: dict[str, object], node: TaxonomyNode | None) -> str:
    verdict = str(match.get("verdict") or "unmatched")
    if node is None:
        return f"No confirmed {side} node was located in the frozen landscape."
    return f"Located a historical {side} node ({_node_label(verdict)}): {node.label}. {match.get('reason', '')}".strip()


def _relationship_conclusion(match: dict[str, object], edge) -> str:
    verdict = str(match.get("verdict") or "insufficient_evidence")
    if verdict == "existing_relation" and edge is not None:
        return f"After verification across four core dimensions, the selected problem and solution correspond to the historical paper contribution represented by edge {edge.edge_id}."
    if verdict == "analogous_relation" and edge is not None:
        return f"Selected edge {edge.edge_id} represents an analogous research relation; key differences are listed in the verification result."
    if verdict == "novel_combination":
        return "Both endpoints have matching evidence, but the frozen landscape contains no edge linking them as the same historical paper contribution."
    return "The matching evidence does not establish both endpoints, so no verifiable problem-solution relation was formed."


def _path(node: TaxonomyNode, nodes: dict[str, TaxonomyNode]) -> list[str]:
    labels = [node.label]
    current = node
    while current.parent_id:
        current = nodes.get(current.parent_id)
        if current is None:
            break
        labels.append(current.label)
    return list(reversed(labels))


def _mapping(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _short_label(value: object) -> str:
    data = _mapping(value)
    return str(data.get("label") or data.get("summary") or "No normalized description")


def _draft_text(draft: dict[str, object]) -> str:
    return "\n".join(
        item for item in [
            str(draft.get("label") or ""),
            str(draft.get("definition") or ""),
            str(draft.get("summary") or ""),
        ] if item
    ) or "No normalized description."


def _match_text(match: dict[str, object]) -> str:
    lines = [f"Judgment: {_node_label(str(match.get('verdict', 'unmatched')))}"]
    if match.get("reason"):
        lines.append(f"Rationale: {match['reason']}")
    node = _mapping(match.get("node"))
    if node:
        lines.extend([f"Matched node: {node.get('label', '')}", f"Source paper: {node.get('paper_id', '')}", f"Taxonomy path: {' / '.join(node.get('path', []))}", f"Node definition: {node.get('definition', '')}"])
        lines.extend(_evidence_lines(node.get("evidence")))
    return "\n".join(lines)


def _linked_node_lines(items: object, empty_message: str) -> list[str]:
    if not isinstance(items, list) or not items:
        return [empty_message]
    lines: list[str] = []
    for item in items:
        data = _mapping(item)
        node = _mapping(data.get("node"))
        lines.extend([f"- Node: {node.get('label', '')}", f"  - Paper: {_citation_text(_mapping(data.get('citation')))}", f"  - Contribution edge: `{data.get('edge_id', '')}`", f"  - Definition: {node.get('definition', '')}"])
    return lines


def _reference_lines(items: object) -> list[str]:
    if not isinstance(items, list) or not items:
        return ["No additional retrieved reference nodes were retained."]
    lines = ["The following nodes illustrate retrieval coverage; they do not independently establish semantic similarity."]
    for item in items:
        data = _mapping(item)
        lines.append(f"- {data.get('label', '')} (paper: {data.get('paper_id', '')}; path: {' / '.join(data.get('path', []))})")
    return lines


def _evidence_lines(items: object) -> list[str]:
    if not isinstance(items, list) or not items:
        return []
    lines: list[str] = []
    for item in items:
        evidence = _mapping(item)
        quote = str(evidence.get("quote") or "").strip()
        if quote:
            location = str(evidence.get("source_location") or "Paper evidence")
            lines.append(f"Evidence [{location}]: {quote}")
    return lines


def _citation_text(citation: dict[str, object]) -> str:
    parts = [str(citation.get("title") or citation.get("paper_id") or "Unspecified paper")]
    if citation.get("year"):
        parts.append(str(citation["year"]))
    if citation.get("venue"):
        parts.append(str(citation["venue"]))
    return "，".join(parts)


def _node_label(value: str) -> str:
    return {"matched": "Matched", "similar": "Similar", "unmatched": "Unmatched"}.get(value, "Review needed")


def _relationship_label(value: str) -> str:
    return {
        "existing_relation": "Existing relation",
        "analogous_relation": "Analogous historical relation",
        "novel_combination": "New combination",
        "insufficient_evidence": "Insufficient relation evidence",
    }.get(value, "Review needed")


def _confidence_text(value: object) -> str:
    try:
        return f"{float(value):.0%}"
    except (TypeError, ValueError):
        return "Not provided"
