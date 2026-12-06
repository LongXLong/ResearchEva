"""Evidence-bounded novelty scale judge.

The model only selects the P/M/R tiers and explains them; weighting, status
gating and citation validation are deterministic code.
"""
from __future__ import annotations
from pathlib import Path
from typing import Protocol
from copy import deepcopy
from .llm import JudgeRequestError, JudgeParseError

from .constants import (NOVELTY_ADAPTER_VERSION, NOVELTY_DIMENSIONS, NOVELTY_TIERS,
                        STATUS_FAILED, STATUS_PROVISIONAL, STATUS_SCORED, STATUS_UNSCORABLE)
from .util import digest, normalize_text, read_json, round1


class NoveltyJudge(Protocol):
    def judge(self, payload: dict) -> dict: ...


class NoveltyOutputError(ValueError):
    pass


def _primary_contribution(source: dict) -> dict:
    contributions = ((source.get("input_extraction") or {}).get("contributions") or [])
    primary = [c for c in contributions if isinstance(c, dict)
               and (c.get("contribution_scope") == "primary" or c.get("contribution_id") == "primary")]
    if len(primary) == 1:
        return primary[0]
    if len(contributions) == 1:
        return contributions[0]
    raise ValueError("Source has no unique main contribution; cannot substitute an easier-to-score contribution")


def _evidence_list(items) -> list[dict]:
    return [item for item in (items or []) if isinstance(item, dict) and normalize_text(item.get("quote") or "")]


def _corpus(records: list[dict]) -> str:
    return "\n".join(normalize_text(item.get("quote") or "") for item in records)


def _resolve_snapshot_nodes(binding: dict, tree: str, wanted_ids: set[str]) -> list[dict]:
    """Fallback lookup in frozen space_snapshot taxonomy when a referenced leaf is outside top-k candidates."""
    if not wanted_ids or not binding.get("output"):
        return []
    snap_path = Path(binding["output"]) / "space_snapshot" / f"{tree}_taxonomy.json"
    data = read_json(snap_path, {})
    nodes = data.get("nodes") if isinstance(data, dict) else None
    if not isinstance(nodes, list):
        return []
    by_id = {str(n.get("node_id") or ""): n for n in nodes if isinstance(n, dict) and n.get("node_id")}
    resolved = []
    for nid in sorted(wanted_ids):
        node = by_id.get(nid)
        if not node or node.get("tree") != tree or node.get("node_kind") != "paper_leaf":
            continue
        path, seen = [], set()
        cur = node
        while isinstance(cur, dict) and cur.get("node_id") and cur.get("node_id") not in seen:
            seen.add(cur["node_id"])
            if cur.get("label"):
                path.append(cur["label"])
            pid = cur.get("parent_id")
            cur = by_id.get(str(pid)) if pid else None
        path.reverse()
        resolved.append({
            "leaf_id": nid,
            "label": node.get("label"),
            "definition": node.get("definition"),
            "summary": node.get("summary"),
            "path": path,
            "evidence": _evidence_list(node.get("evidence")),
        })
    return resolved


def _has_edge_evidence(edge: dict) -> bool:
    identifiers = (edge.get("edge_id"), edge.get("problem_leaf_id"), edge.get("solution_leaf_id"))
    evidence = edge.get("evidence")
    return (all(isinstance(value, str) and value.strip() for value in identifiers)
            and isinstance(evidence, list) and bool(_evidence_list(evidence)))


def _relation_anchors(binding: dict, decision: dict, candidate_edges: list[dict]) -> dict:
    selected = {}
    for side in ("problem", "solution"):
        match = decision.get(f"{side}_match") or {}
        if str(match.get("verdict") or "").lower() != "unmatched" and match.get("leaf_id"):
            selected[side] = match["leaf_id"]

    by_id = {str(edge["edge_id"]): edge for edge in candidate_edges if edge.get("edge_id")}
    frozen = []
    if binding.get("output") and selected:
        data = read_json(Path(binding["output"]) / "space_snapshot" / "contribution_edges.json", [])
        records = data.get("edges") if isinstance(data, dict) else data
        if isinstance(records, list):
            frozen = [edge for edge in records if isinstance(edge, dict) and _has_edge_evidence(edge)]

    anchors = {"problem_side_edge_ids": [], "solution_side_edge_ids": [], "fallback_neighbor_edge_ids": []}
    for side, leaf_id in selected.items():
        ids = anchors[f"{side}_side_edge_ids"]
        for record in frozen + candidate_edges:
            edge_id = str(record.get("edge_id") or "")
            edge = by_id.get(edge_id, record)
            if (edge_id not in ids and edge.get(f"{side}_leaf_id") == leaf_id
                    and _has_edge_evidence(edge)):
                ids.append(edge_id)
                if edge_id not in by_id:
                    candidate_edges.append(edge)
                    by_id[edge_id] = edge
                if len(ids) == 6:
                    break

    relationship = decision.get("relationship_match") or {}
    assessment = decision.get("relation_assessment") or {}
    verdict = str(relationship.get("verdict") or assessment.get("verdict") or "").lower()
    if verdict in HISTORICAL_RELATIONS:
        mode = "historical"
    elif verdict in NEW_COMBINATION_RELATIONS:
        mode = "novel_combination"
    elif anchors["problem_side_edge_ids"] or anchors["solution_side_edge_ids"]:
        mode = "single_side_anchor"
    else:
        mode = "neighbor_upper_bound"
        anchors["fallback_neighbor_edge_ids"] = [
            edge["edge_id"] for edge in candidate_edges if _has_edge_evidence(edge)
        ][:6]
    return {"relation_mode": mode, **anchors}


def build_payload(binding: dict) -> tuple[dict, dict]:
    source = binding.get("result") or {}
    decision = source.get("decision") or {}
    contribution = _primary_contribution(source)
    problem = contribution.get("problem") or {}
    solution = contribution.get("solution") or {}
    problem_candidates = [x for x in (source.get("problem_candidates") or []) if isinstance(x, dict)]
    solution_candidates = [x for x in (source.get("solution_candidates") or []) if isinstance(x, dict)]
    candidate_edges = [x for x in (source.get("candidate_edges") or []) if isinstance(x, dict)]
    relation_anchors = _relation_anchors(binding, decision, candidate_edges)

    have_p = {str(x.get("leaf_id") or "") for x in problem_candidates}
    have_s = {str(x.get("leaf_id") or "") for x in solution_candidates}
    wanted_p = ({str(e.get("problem_leaf_id") or "") for e in candidate_edges}
                | {str((decision.get("problem_match") or {}).get("leaf_id") or "")}) - have_p - {""}
    wanted_s = ({str(e.get("solution_leaf_id") or "") for e in candidate_edges}
                | {str((decision.get("solution_match") or {}).get("leaf_id") or "")}) - have_s - {""}
    problem_candidates.extend(_resolve_snapshot_nodes(binding, "problem", wanted_p))
    solution_candidates.extend(_resolve_snapshot_nodes(binding, "solution", wanted_s))

    target_evidence = (_evidence_list(problem.get("evidence")) + _evidence_list(solution.get("evidence"))
                       + _evidence_list(contribution.get("relation_evidence")))
    known: dict[str, dict] = {}

    def add_typed(identifier, entry):
        key = str(identifier or "")
        if not key:
            return
        if key in known:
            existing = known[key]
            raise ValueError(
                f"Archived material ID conflicts or duplicates: {key} (existing {existing['kind']}; "
                f"{'/' + existing.get('tree', '') if existing.get('tree') else ''}，"
                f"new {entry['kind']}{'/' + entry.get('tree', '') if entry.get('tree') else ''})")
        known[key] = entry

    for node in problem_candidates:
        add_typed(node.get("leaf_id"), {"kind": "node", "tree": "problem", "record": node,
                                        "evidence": _evidence_list(node.get("evidence"))})
    for node in solution_candidates:
        add_typed(node.get("leaf_id"), {"kind": "node", "tree": "solution", "record": node,
                                        "evidence": _evidence_list(node.get("evidence"))})
    for edge in candidate_edges:
        add_typed(edge.get("edge_id"), {"kind": "edge", "tree": None, "record": edge,
                                        "evidence": _evidence_list(edge.get("evidence"))})
    # Reference paper IDs are only those present in archived neighbour material.
    for entry in list(known.values()):
        for item in entry["evidence"]:
            pid = str(item.get("paper_id") or "")
            if not pid:
                continue
            existing = known.get(pid)
            if existing and existing["kind"] != "paper":
                raise ValueError(f"Archived ID type conflict: {pid} is both {existing['kind']} and a paper ID")
            paper = known.setdefault(pid, {"kind": "paper", "tree": None, "record": {}, "evidence": []})
            if item not in paper["evidence"]:
                paper["evidence"].append(item)
    for entry in known.values():
        entry["corpus"] = _corpus(entry["evidence"])
    target_corpus = _corpus(target_evidence)
    if not known:
        raise ValueError("No comparable historical anchor material; cannot produce novelty components")

    payload = {
        "scale_version": "novelty-scale-1.1.0",
        "target_contribution": {
            "contribution_id": contribution.get("contribution_id"),
            "centrality_rationale": contribution.get("centrality_rationale"),
            "problem": {"label": problem.get("label"), "definition": problem.get("definition"),
                        "summary": problem.get("summary"), "evidence": _evidence_list(problem.get("evidence"))},
            "solution": {"label": solution.get("label"), "definition": solution.get("definition"),
                         "summary": solution.get("summary"), "evidence": _evidence_list(solution.get("evidence"))},
            "relation_type": contribution.get("relation_type"),
            "validation_level": contribution.get("validation_level"),
            "relation_evidence": _evidence_list(contribution.get("relation_evidence")),
        },
        "source_decisions": {
            "verdict": decision.get("verdict"),
            "novelty_assessment": decision.get("novelty_assessment"),
            "problem_match": decision.get("problem_match"),
            "solution_match": decision.get("solution_match"),
            "relationship_match": decision.get("relationship_match"),
            "relation_assessment": decision.get("relation_assessment"),
            "shared_aspects": decision.get("shared_aspects"),
            "differentiating_aspects": decision.get("differentiating_aspects"),
        },
        "problem_candidates": [{"leaf_id": x.get("leaf_id"), "label": x.get("label"),
                                "definition": x.get("definition"), "summary": x.get("summary"),
                                "path": x.get("path"), "evidence": _evidence_list(x.get("evidence"))}
                               for x in problem_candidates],
        "solution_candidates": [{"leaf_id": x.get("leaf_id"), "label": x.get("label"),
                                 "definition": x.get("definition"), "summary": x.get("summary"),
                                 "path": x.get("path"), "evidence": _evidence_list(x.get("evidence"))}
                                for x in solution_candidates],
        "relation_anchors": relation_anchors,
        "candidate_edges": [{"edge_id": x.get("edge_id"), "problem_leaf_id": x.get("problem_leaf_id"),
                             "paper_id": x.get("paper_id"),
                             "solution_leaf_id": x.get("solution_leaf_id"), "relation_type": x.get("relation_type"),
                             "validation_level": x.get("validation_level"), "summary": x.get("summary"),
                             "evidence": _evidence_list(x.get("evidence"))}
                            for x in candidate_edges],
    }
    target_catalog, reference_catalog = {}, {}
    target = payload["target_contribution"]
    for side, records in (("problem", target["problem"]["evidence"]), ("solution", target["solution"]["evidence"]), ("relation", target["relation_evidence"])):
        for i, original in enumerate(records):
            item = deepcopy(original)
            eid = f"T{len(target_catalog) + 1}"
            item["evidence_id"] = eid
            records[i] = eid
            target_catalog[eid] = {"evidence_id": eid, "side": side, "quote": item.get("quote"), "location": item.get("location") or item.get("source_location")}
    for obj, old, new in ((target["problem"], "evidence", "evidence_ids"), (target["solution"], "evidence", "evidence_ids"), (target, "relation_evidence", "relation_evidence_ids")):
        obj[new] = obj.pop(old)
    for collection, key, kind, tree in (("problem_candidates", "leaf_id", "node", "problem"), ("solution_candidates", "leaf_id", "node", "solution"), ("candidate_edges", "edge_id", "edge", None)):
        for record in payload[collection]:
            source_id = str(record.get(key) or "")
            for i, original in enumerate(record["evidence"]):
                item = deepcopy(original)
                eid = f"R{len(reference_catalog) + 1}"
                item["evidence_id"] = eid
                record["evidence"][i] = eid
                reference_catalog[eid] = {"evidence_id": eid, "source_id": source_id, "paper_id": str(item.get("paper_id") or record.get("paper_id") or ""), "kind": kind, "tree": tree, "quote": item.get("quote"), "location": item.get("location") or item.get("source_location")}
            record["evidence_ids"] = record.pop("evidence")
    payload["evidence_catalog"] = {"target": list(target_catalog.values()), "reference": list(reference_catalog.values())}
    return payload, {"target_catalog": target_catalog, "reference_catalog": reference_catalog, "known": known, "target_corpus": target_corpus, "source": source,
                     "decision": decision, "contribution": contribution,
                     "has_neighbors": bool(problem_candidates or solution_candidates),
                     "problem_candidate_count": len(problem_candidates),
                     "solution_candidate_count": len(solution_candidates),
                     "edge_candidate_count": len(candidate_edges),
                     "usable_edge_ids": {str(edge["edge_id"]) for edge in candidate_edges if _has_edge_evidence(edge)}}


HISTORICAL_RELATIONS = {
    "existing_relation", "analogous_relation",
    "same_historical_contribution", "analogous_historical_contribution",
}
NEW_COMBINATION_RELATIONS = {"novel_combination"}
UNRESOLVED_RELATIONS = {"insufficient_evidence", "relation_unresolved", "undetermined", "unresolved", "unknown", ""}


RELATION_COMPATIBILITY = {
    "existing_relation": {"same_historical_contribution"},
    "analogous_relation": {"analogous_historical_contribution"},
    "novel_combination": {"novel_combination"},
    "insufficient_evidence": {"insufficient_evidence"},
    "same_historical_contribution": {"same_historical_contribution", "existing_relation"},
    "analogous_historical_contribution": {"analogous_historical_contribution", "analogous_relation"},
}


def _relation_state(decision: dict, context: dict) -> tuple[bool, str, str]:
    """Validate relation enums, edge types/structure and source consistency.

    Historical relations must resolve to an actual archived contribution edge
    whose endpoints agree with the independently selected node matches.
    ``novel_combination`` remains valid without an edge, but still requires
    comparable neighbour material.
    """
    relationship = decision.get("relationship_match") or {}
    assessment = decision.get("relation_assessment") or {}
    verdict = str(relationship.get("verdict") or assessment.get("verdict") or "").lower()
    edge_id = relationship.get("edge_id") if "edge_id" in relationship else assessment.get("edge_id")
    assessment_verdict = str(assessment.get("verdict") or "").lower()
    assessment_edge = assessment.get("edge_id")

    if assessment_verdict and verdict:
        allowed = RELATION_COMPATIBILITY.get(verdict, set())
        if assessment_verdict not in allowed:
            return (False,
                    f"Source relation assessment ({assessment_verdict}) conflicts with relation matching ({verdict})",
                    "relation_assessment_conflict")
    if assessment_edge and edge_id and str(assessment_edge) != str(edge_id):
        return (False,
                f"Source relation assessment and matching cite different edges: {assessment_edge} / {edge_id}",
                "relation_assessment_conflict")
    if verdict in HISTORICAL_RELATIONS and assessment_verdict in {
            "same_historical_contribution", "analogous_historical_contribution"} and not assessment_edge:
        return False, "Historical relation assessment lacks a contribution edge ID", "relation_assessment_conflict"
    if verdict in NEW_COMBINATION_RELATIONS and assessment_edge:
        return False, "New-combination assessment must not select an existing contribution edge", "relation_assessment_conflict"

    if verdict in UNRESOLVED_RELATIONS:
        return False, f"Original contribution relation unresolved or missing ({verdict or 'empty'})", "unresolved"
    if verdict in HISTORICAL_RELATIONS:
        if not edge_id:
            return False, "Historical relation judgment lacks a resolvable edge ID", "historical_missing_edge"
        entry = context["known"].get(str(edge_id))
        if not entry:
            return False, f"Historical relation references a missing edge: {edge_id}", "edge_id_unknown"
        if entry.get("kind") != "edge":
            return (False,
                    f"Historical relation ID {edge_id} is not a contribution edge (actual type: {entry.get('kind')})",
                    "edge_id_type_mismatch")
        edge = entry.get("record") or {}
        problem_id = str(edge.get("problem_leaf_id") or "")
        solution_id = str(edge.get("solution_leaf_id") or "")
        if not problem_id or not solution_id or not edge.get("paper_id") \
                or not edge.get("contribution_id") or not entry.get("evidence"):
            return False, f"Invalid contribution edge: {edge_id} (missing endpoints, source, or direct evidence)", "edge_structure_invalid"
        problem_entry = context["known"].get(problem_id)
        solution_entry = context["known"].get(solution_id)
        if (not problem_entry or problem_entry.get("kind") != "node"
                or problem_entry.get("tree") != "problem"):
            return False, f"Edge {edge_id} problem endpoint cannot resolve to a problem node: {problem_id}", "edge_structure_invalid"
        if (not solution_entry or solution_entry.get("kind") != "node"
                or solution_entry.get("tree") != "solution"):
            return False, f"Edge {edge_id} solution endpoint cannot resolve to a solution node: {solution_id}", "edge_structure_invalid"
        selected_problem = str((decision.get("problem_match") or {}).get("leaf_id") or "")
        selected_solution = str((decision.get("solution_match") or {}).get("leaf_id") or "")
        if not selected_problem or not selected_solution:
            return False, "Source lacks problem/solution node selections; cannot verify the edge", "edge_selection_mismatch"
        if selected_problem != problem_id or selected_solution != solution_id:
            return (False,
                    f"Edge endpoints conflict with source selections: edge {problem_id}->{solution_id}; "
                    f"selected {selected_problem}->{selected_solution}",
                    "edge_selection_mismatch")
        return True, "", "historical"
    if verdict in NEW_COMBINATION_RELATIONS:
        if edge_id:
            return False, "New-combination judgment must not select an existing edge", "invalid_edge_for_new_combination"
        if not context.get("has_neighbors"):
            return False, "New combination lacks comparable neighboring material", "missing_neighbors"
        return True, "", "novel_combination"
    return False, f"Invalid contribution relation enum: {verdict}", "invalid_enum"


def _source_reproduced(decision: dict) -> tuple[bool, str]:
    novelty = decision.get("novelty_assessment") or {}
    status = str(novelty.get("novelty_status") or "").lower()
    kind = str(novelty.get("novelty_type") or "").lower()
    verdict = str(decision.get("verdict") or "").lower()
    reproduced = status == "not_novel" or kind == "existing_historical_contribution" or verdict == "duplicate"
    return reproduced, ("Original module explicitly identifies reproduction of a historical contribution" if reproduced else "")


def _source_label_conflict(decision: dict) -> str:
    novelty = decision.get("novelty_assessment") or {}
    status = str(novelty.get("novelty_status") or "").lower()
    kind = str(novelty.get("novelty_type") or "").lower()
    verdict = str(decision.get("verdict") or "").lower()
    if status == "not_novel" and kind in {"new_combination_of_historical_components", "partial_historical_overlap",
                                          "no_historical_anchor", "relation_unresolved"}:
        return f"Source label conflict: novelty_status=not_novel versus novelty_type={kind}"
    if status in {"novel", "relational_novelty", "partial_novelty", "limited_novelty"}             and kind == "existing_historical_contribution":
        return f"Source label conflict: novelty_status={status} versus novelty_type={kind}"
    if verdict == "duplicate" and status in {"novel", "relational_novelty", "partial_novelty", "limited_novelty"}:
        return f"Source label conflict: verdict=duplicate versus novelty_status={status}"
    if verdict in {"novel", "novel_combination"} and status == "not_novel":
        return f"Source label conflict: verdict={verdict} versus novelty_status=not_novel"
    if verdict in {"duplicate", "highly_similar", "related"} and kind == "no_historical_anchor":
        return f"Source label conflict: verdict={verdict} versus novelty_type=no_historical_anchor"
    return ""


def _deterministic_allowed(decision: dict, context: dict) -> tuple[bool, str]:
    novelty = decision.get("novelty_assessment") or {}
    relationship = decision.get("relationship_match") or {}
    problem_verdict = str((decision.get("problem_match") or {}).get("verdict") or "").lower()
    solution_verdict = str((decision.get("solution_match") or {}).get("verdict") or "").lower()
    matches_consistent = problem_verdict in {"matched", "exact_match", "same"}         and solution_verdict in {"matched", "exact_match", "same"}
    differences = relationship.get("essential_differences") or []
    aspects = decision.get("differentiating_aspects") or []
    relation_verdict = str(relationship.get("verdict") or "").lower()
    if not matches_consistent:
        return False, "Source reproduction judgment has inconsistent node matches"
    if relation_verdict not in {"existing_relation", "same_historical_contribution"}:
        return False, f"Source reproduction relation is {relation_verdict or 'empty'}, not a consistent historical relation"
    if differences or aspects:
        return False, "Source reproduction judgment still records local differences or distinctions"
    candidate = _deterministic_zero(context)
    try:
        _validate_output(candidate, {}, context)
    except NoveltyOutputError as exc:
        return False, f"Source reproduction judgment lacks verifiable required evidence: {exc}"
    return True, "Original module identifies historical contribution reproduction with consistent matches and complete evidence"


def _deterministic_zero(context: dict) -> dict:
    decision = context["decision"]
    relationship = decision.get("relationship_match") or {}
    edge_id = str(relationship.get("edge_id") or "")
    reference_id = edge_id
    if not any(e["source_id"] == edge_id for e in context["reference_catalog"].values()):
        for node_id in ((decision.get("problem_match") or {}).get("leaf_id"),
                        (decision.get("solution_match") or {}).get("leaf_id")):
            if any(e["source_id"] == str(node_id) for e in context["reference_catalog"].values()):
                reference_id = str(node_id)
                break
    shared = "; ".join(map(str, (decision.get("shared_aspects") or [])[:4])) or str(decision.get("reason") or "")
    data = {}
    for code in ("P", "M", "R"):
        data[code] = {
            "score": 0,
            "comparison_ids": [x for x in (relationship.get("edge_id"),
                                            (decision.get("problem_match") or {}).get("leaf_id"),
                                            (decision.get("solution_match") or {}).get("leaf_id")) if x],
            "shared_content": shared or "Original matching records establish precedents for the problem, solution, and contribution relation.",
            "essential_differences": "No substantive difference recorded.",
            "target_evidence_ids": list(context["target_catalog"])[:3],
            "reference_evidence_ids": [eid for eid, e in context["reference_catalog"].items() if e["source_id"] == reference_id][:3],
            "justification": "The original module identifies reproduction; problem, solution, and contribution relation match an archived precedent. The scale assigns zero.",
            "next_tier_reason": "An explicit precedent exists for this problem-solution contribution relation; the 25-point tier is not met.",
        }
    data["R"]["implemented_and_validated"] = True
    return {"P": data["P"], "M": data["M"], "R": data["R"],
            "overall_note": "Determined from the original reproduction judgment without a model call."}


def _validate_output(output: dict, payload: dict, context: dict) -> None:
    if not isinstance(output, dict):
        raise NoveltyOutputError("Model output is not a JSON object")
    errors = []
    known = context["known"]
    targets, references = context["target_catalog"], context["reference_catalog"]
    for code in ("P", "M", "R"):
        item = output.get(code)
        if not isinstance(item, dict):
            errors.append(f"Missing {code} component")
            continue
        score = item.get("score")
        if score is not None and (type(score) is not int or score not in NOVELTY_TIERS):
            errors.append(f"Invalid {code} tier: {score!r}")
            continue
        if score is None:
            continue
        if code == "R" and type(item.get("implemented_and_validated")) is not bool:
            errors.append("R.implemented_and_validated must be Boolean")
        ids = item.get("comparison_ids")
        if not isinstance(ids, list) or not ids:
            errors.append(f"{code} is missing comparison_ids")
            ids = []
        comparison = {str(x) for x in ids}
        bad = comparison - set(known)
        if bad:
            errors.append(f"{code} has unknown comparison IDs: " + ", ".join(sorted(bad)))
        for field in ("shared_content", "essential_differences", "justification"):
            if not normalize_text(item.get(field) or ""):
                errors.append(f"{code} is missing {field}")
        if score != 100 and not normalize_text(item.get("next_tier_reason") or ""):
            errors.append(f"{code} lacks an explanation for not reaching the next tier")
        cited_edge = False
        for field, catalog in (("target_evidence_ids", targets), ("reference_evidence_ids", references)):
            values = item.get(field)
            if not isinstance(values, list) or not values:
                errors.append(f"{code} is missing {field}")
                continue
            for eid in values:
                entry = catalog.get(str(eid))
                if not entry:
                    errors.append(f"{code} has unknown evidence ID: {eid}")
                elif field == "reference_evidence_ids":
                    if not ({entry["source_id"], entry["paper_id"]} - {""}) & comparison:
                        errors.append(f"{code} evidence {eid} does not belong to the current comparison IDs")
                    if entry["source_id"] in context["usable_edge_ids"]:
                        cited_edge = True
        if code == "R" and (payload.get("relation_anchors") or {}).get("relation_mode") in {
                "single_side_anchor", "neighbor_upper_bound"} and not cited_edge:
            errors.append("R lacks verifiable historical contribution-edge evidence")
    if errors:
        raise NoveltyOutputError("；".join(errors))
    for code in ("P", "M", "R"):
        item = output[code]
        item["target_evidence"] = [{k: targets[str(eid)].get(k) for k in ("evidence_id", "quote", "location")} for eid in (item.get("target_evidence_ids") or []) if str(eid) in targets]
        item["reference_evidence"] = [{"id": references[str(eid)]["source_id"], **{k: references[str(eid)].get(k) for k in ("evidence_id", "quote", "location")}} for eid in (item.get("reference_evidence_ids") or []) if str(eid) in references]


def _lock_relation(output: dict, reason: str) -> None:
    item = output.get("R")
    if not isinstance(item, dict) or item.get("score") is not None:
        output["R"] = {"score": None, "reason": reason, "justification": reason}
    else:
        item["score"] = None


def score_novelty(binding: dict, judge: NoveltyJudge | None, *, model_record: dict | None = None) -> dict:
    result = {
        "module": "novelty",
        "adapter_version": NOVELTY_ADAPTER_VERSION,
        "source": {"run_id": binding.get("run_id"), "status": binding.get("run_status"),
                   "evaluation_status": binding.get("evaluation_status"),
                   "paper_sha256": binding.get("paper_sha256")},
        "status": STATUS_UNSCORABLE,
        "score": None, "display": None, "candidate_score": None, "candidate_display": None,
        "reasons": [], "warnings": [], "dimensions": {}, "attribution": {"repair_attempted": False},
        "input_sha256": None, "model": model_record or {},
        "reference_space": {"sha256": (binding.get("space_identity") or {}).get("sha256"),
                            "files": (binding.get("space_identity") or {}).get("files")},
    }
    if binding.get("load_error"):
        result["reasons"].append("Source novelty artifacts unreadable: " + str(binding["load_error"]))
        return result
    if binding.get("run_status") in {"failed", "interrupted"}:
        result["reasons"].append("Source novelty run did not finish successfully")
        return result
    summary = binding.get("summary") or {}
    if summary.get("interrupted"):
        result["reasons"].append("Novelty assessment interrupted; no completed batch published")
        return result
    if binding.get("evaluation_status") not in {None, "completed"}:
        result["reasons"].append(f"Novelty evaluation status is {binding.get('evaluation_status')}, not completed")
        return result
    try:
        payload, context = build_payload(binding)
    except ValueError as exc:
        result["reasons"].append(str(exc))
        return result
    result["input_sha256"] = digest(payload)
    decision = context["decision"]
    novelty = decision.get("novelty_assessment") or {}
    relation_ok, relation_reason, relation_kind = _relation_state(decision, context)
    source_reproduced, reproduced_reason = _source_reproduced(decision)
    label_conflict = _source_label_conflict(decision)
    deterministic_allowed, deterministic_reason = (False, "")
    if source_reproduced:
        deterministic_allowed, deterministic_reason = _deterministic_allowed(decision, context)
    result["attribution"].update({
        "validation_level": context["contribution"].get("validation_level"),
        "r_implemented_and_validated": None,
        "relation_state": relation_kind,
        "relation_anchors": payload["relation_anchors"],
        "source_reproduced": source_reproduced,
        "source_reproduced_reason": reproduced_reason,
        "deterministic_zero": deterministic_allowed,
        "deterministic_zero_reason": deterministic_reason,
        "source_label_conflict": label_conflict,
        "evidence_completeness": novelty.get("evidence_completeness"),
        "neighbour_material": {"problem_candidates": context["problem_candidate_count"],
                               "solution_candidates": context["solution_candidate_count"],
                               "edge_candidates": context["edge_candidate_count"]},
    })

    unresolved = relation_kind == "unresolved"
    lock_relation = unresolved and not context["usable_edge_ids"]
    lock_reason = "Frozen reference landscape lacks historical contribution edges for R assessment"
    if lock_relation:
        payload["locked_dimensions"] = {"R": {"score": None, "reason": lock_reason}}
        result["input_sha256"] = digest(payload)
    if not relation_ok and not (unresolved and (context["has_neighbors"] or context["usable_edge_ids"])):
        result["dimensions"]["R"] = {
            "label": NOVELTY_DIMENSIONS["R"]["label"], "weight": NOVELTY_DIMENSIONS["R"]["weight"],
            "score": None, "weighted_contribution": None, "reason": relation_reason,
        }
        result["status"] = STATUS_UNSCORABLE
        result["reasons"].append(relation_reason + "; R remains empty and weights are not redistributed")
        return result

    if deterministic_allowed:
        output = _deterministic_zero(context)
        result["model"] = {"used": False, "reason": deterministic_reason}
        if str(novelty.get("evidence_completeness") or "").lower() not in {"", "complete"}:
            result["warnings"].append(f"Source completeness label is {novelty.get('evidence_completeness')}, "
                                      "but all evidence required for the deterministic zero score was verified")
    else:
        if judge is None:
            result["status"] = STATUS_FAILED
            result["reasons"].append("No novelty scoring model configured, and source conclusions do not determine a tier")
            return result
        def fail(stage, category, exc, rejected=None):
            status = getattr(exc, "status_code", None)
            errors = str(exc).split("；")
            result["status"] = STATUS_FAILED
            result["failure_detail"] = {"stage": stage, "category": category, "http_status": status, "errors": errors}
            result["_novelty_debug"] = {"stage": stage, "category": category, "errors": errors, "rejected_output": rejected if rejected is not None else getattr(exc, "raw_text", "")}
            label = "repair request" if stage == "repair" else "model request"
            result["reasons"].append(f"Novelty scoring {label} failed: {exc}" if category == "request_error" else f"Novelty scoring {stage} {category}: {exc}")
        try:
            output = judge.judge(payload)
        except JudgeRequestError as exc:
            fail("initial", "request_error", exc); return result
        except JudgeParseError as exc:
            fail("initial", "parse_error", exc); return result
        except Exception as exc:
            result["status"] = STATUS_FAILED
            if getattr(exc, "code", None) == "model_config_changed":
                result["model"] = {"used": False, "code": "model_config_changed", "reason": str(exc)}
            result["reasons"].append(f"Novelty scoring model call failed: {exc}")
            return result
        if lock_relation and isinstance(output, dict):
            _lock_relation(output, lock_reason)
        try:
            _validate_output(output, payload, context)
        except NoveltyOutputError as exc:
            retry = getattr(judge, "repair", None)
            if not callable(retry):
                fail("initial", "validation_error", exc, output); return result
            rejected = output
            result["attribution"]["repair_attempted"] = True
            try:
                output = retry(payload, output, str(exc))
                if lock_relation and isinstance(output, dict):
                    _lock_relation(output, lock_reason)
                _validate_output(output, payload, context)
            except JudgeRequestError as second:
                fail("repair", "request_error", second, rejected); return result
            except JudgeParseError as second:
                fail("repair", "parse_error", second); return result
            except NoveltyOutputError as second:
                fail("repair", "validation_error", second, output); return result
            except Exception as second:
                fail("repair", "request_error", second, rejected); return result

    if deterministic_allowed:
        _validate_output(output, payload, context)
    result["structured_response"] = output
    implemented = output["R"].get("implemented_and_validated")
    result["attribution"]["r_implemented_and_validated"] = implemented
    claim_only = str(context["contribution"].get("validation_level") or "").strip().lower() == "claim_only"
    values = {}
    for code in ("P", "M", "R"):
        item = output[code]
        value = item.get("score")
        capped_from = None
        if code == "R" and unresolved and value == 100:
            capped_from, value = value, 75
            warning = "An upstream endpoint is unmatched; R uses neighboring evidence and is capped at 75"
        if code == "R" and value is not None and value > 50 and (claim_only or implemented is False):
            capped_from, value = item["score"], 50
            reason = "claim_only" if claim_only else "implemented_and_validated=false"
            warning = f"Target contribution relation lacks completed implementation and validation ({reason}); R is capped at 50 by the scale"
        values[code] = value
        result["dimensions"][code] = {
            "label": NOVELTY_DIMENSIONS[code]["label"],
            "weight": NOVELTY_DIMENSIONS[code]["weight"],
            "score": value,
            "comparison_ids": item.get("comparison_ids") or [],
            "shared_content": item.get("shared_content"),
            "essential_differences": item.get("essential_differences"),
            "target_evidence": item.get("target_evidence") or [],
            "reference_evidence": item.get("reference_evidence") or [],
            "justification": item.get("justification"),
            "next_tier_reason": item.get("next_tier_reason"),
            "weighted_contribution": None if value is None else NOVELTY_DIMENSIONS[code]["weight"] * value,
        }
        if code == "R":
            result["dimensions"][code]["implemented_and_validated"] = implemented
        if capped_from is not None:
            result["dimensions"][code]["capped_reason"] = warning
            result["dimensions"][code]["capped_from"] = capped_from
            result["dimensions"][code]["next_tier_reason"] = warning
            result["warnings"].append(warning)
    result["attribution"]["overall_note"] = output.get("overall_note")

    if any(value is None for value in values.values()):
        result["status"] = STATUS_UNSCORABLE
        missing = [code for code, value in values.items() if value is None]
        result["reasons"].append("Unknown components; formal N withheld: " + ", ".join(missing))
        if lock_relation:
            result["dimensions"]["R"]["reason"] = lock_reason
            result["reasons"].append(lock_reason)
        if missing == ["R"]:
            known_weights = {code: NOVELTY_DIMENSIONS[code]["weight"] for code in ("P", "M")}
            coverage = sum(known_weights.values())
            proxy_score = sum(known_weights[code] * values[code] for code in known_weights) / coverage
            result["proxy"] = {
                "score": proxy_score, "display": round1(proxy_score), "formal": False,
                "method": "pm_weight_renormalization", "coverage": coverage,
                "dimension_weights": known_weights,
                "included_dimensions": list(known_weights), "missing_dimensions": missing,
            }
        return result

    candidate = sum(NOVELTY_DIMENSIONS[code]["weight"] * values[code] for code in values)
    result["candidate_score"] = candidate
    result["candidate_display"] = round1(candidate)
    blockers = []
    if not (result.get("reference_space") or {}).get("sha256"):
        blockers.append("Source run lacks a content hash for its frozen reference landscape; scoring cannot bind to its identity")
    if str(novelty.get("evidence_completeness") or "").lower() not in {"", "complete"}:
        result["warnings"].append(f"Original module evidence completeness is {novelty.get('evidence_completeness')}; "
                                  "each reference actually used in this assessment was verified")
    if label_conflict:
        blockers.append(label_conflict + "; review required")
    if source_reproduced:
        if deterministic_allowed:
            pass
        elif any(values[code] != 0 for code in values):
            blockers.append("New scale components conflict with the original explicit reproduction judgment; review required")
        else:
            blockers.append("Source explicitly identifies reproduction but lacks consistent matches or complete evidence; deterministic zero withheld: " + deterministic_reason)
    if blockers:
        result["status"] = STATUS_PROVISIONAL
        result["reasons"] = blockers
        return result
    result["status"] = STATUS_SCORED
    result["score"] = candidate
    result["display"] = round1(candidate)
    result["reasons"].append("Fixed weights: 20%/50%/30%. Scores are relative only to this frozen reference landscape.")
    return result
