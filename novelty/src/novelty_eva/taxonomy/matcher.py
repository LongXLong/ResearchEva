"""GPT-backed matching of an idea against a reusable taxonomy space."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from novelty_eva.llm.client import LLMClient
from novelty_eva.llm.parser import LLMJsonParser
from novelty_eva.schemas.evaluation import IdeaInput
from novelty_eva.schemas.taxonomy import (
    ContributionEdge,
    TaxonomyIdeaCard,
    TaxonomyLeafDraft,
    TaxonomyMatchDecision,
    TaxonomyRelationAssessment,
    TaxonomyRelationAssessmentVerdict,
    TaxonomyNodeMatch,
    TaxonomyNodeMatchVerdict,
    TaxonomyNode,
    TaxonomyNodeKind,
    TaxonomyRelationshipMatch,
    TaxonomyRelationshipMatchVerdict,
    TaxonomyTreeKind,
)
from novelty_eva.storage.taxonomy_repository import TaxonomySpaceRepository
from novelty_eva.taxonomy.novelty_assessment import assess_novelty
from novelty_eva.utils.exceptions import LLMOutputParseError


@dataclass(frozen=True)
class _ScoredLeaf:
    node: TaxonomyNode
    score: float
    path: list[str]
    semantic_route: bool = False


@dataclass(frozen=True)
class _ScoredEdge:
    """A contribution edge retrieved from the joint problem-solution query."""

    edge: ContributionEdge
    score: float


class TaxonomyNoveltyMatcher:
    """Use semantic routing and lexical coverage before GPT novelty judgement."""

    def __init__(
        self,
        client: LLMClient,
        repository: TaxonomySpaceRepository,
        *,
        trace_dir: Path | None = None,
        relation_client: LLMClient | None = None,
    ):
        self.client = client
        self.relation_client = relation_client or client
        self.repository = repository
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.parser = LLMJsonParser()

    def evaluate(
        self,
        idea: IdeaInput,
        *,
        candidate_limit: int = 16,
        idea_card: TaxonomyIdeaCard | None = None,
        mask_input_identity: bool = False,
    ) -> dict[str, object]:
        """Evaluate a direct Idea or a contribution card extracted from a paper."""
        card = idea_card or self._extract_idea_card(idea)
        problem_candidates = self._retrieve(card.problem, TaxonomyTreeKind.PROBLEM, candidate_limit)
        solution_candidates = self._retrieve(card.solution, TaxonomyTreeKind.SOLUTION, candidate_limit)
        if self._best_retrieval_score(problem_candidates) == 0 or self._best_retrieval_score(solution_candidates) == 0:
            translated = self._translate_for_retrieval(
                TaxonomyIdeaCard.model_validate(self._matching_card_payload(card, mask_input_identity))
            )
            if translated is not None:
                translated_problems = self._retrieve(translated.problem, TaxonomyTreeKind.PROBLEM, candidate_limit)
                translated_solutions = self._retrieve(translated.solution, TaxonomyTreeKind.SOLUTION, candidate_limit)
                if self._best_retrieval_score(translated_problems) + self._best_retrieval_score(translated_solutions) > (
                    self._best_retrieval_score(problem_candidates) + self._best_retrieval_score(solution_candidates)
                ):
                    card = translated
                    problem_candidates = translated_problems
                    solution_candidates = translated_solutions
        candidate_edges = self._candidate_edges(
            card.problem,
            card.solution,
            problem_candidates,
            solution_candidates,
            candidate_limit,
        )
        decision = self._judge(
            idea,
            card,
            problem_candidates,
            solution_candidates,
            candidate_edges,
            mask_input_identity=mask_input_identity,
        )
        relation_assessment = self._verify_relationship(
            card,
            decision,
            candidate_edges,
            mask_input_identity=mask_input_identity,
        )
        relationship_match = self._relationship_match(relation_assessment, candidate_edges)
        novelty_assessment = assess_novelty(
            decision.problem_match.verdict,
            decision.solution_match.verdict,
            relationship_match.verdict,
        )
        return {
            "idea_id": idea.idea_id,
            "input_identity_masked_for_matching": mask_input_identity,
            "idea_card": card.model_dump(mode="json"),
            "problem_candidates": [self._candidate_payload(item) for item in problem_candidates],
            "solution_candidates": [self._candidate_payload(item) for item in solution_candidates],
            "candidate_edges": [edge.model_dump(mode="json") for edge in candidate_edges],
            "decision": {
                "verdict": novelty_assessment.legacy_verdict.value,
                "novelty_assessment": novelty_assessment.model_dump(mode="json"),
                "confidence": max(0.0, min(1.0, decision.confidence)),
                "problem_match": decision.problem_match.model_dump(mode="json"),
                "solution_match": decision.solution_match.model_dump(mode="json"),
                "relationship_match": relationship_match.model_dump(mode="json"),
                "relation_assessment": relation_assessment.model_dump(mode="json"),
                "reason": decision.reason,
                "shared_aspects": decision.shared_aspects,
                "differentiating_aspects": decision.differentiating_aspects,
            },
        }

    def _extract_idea_card(self, idea: IdeaInput) -> TaxonomyIdeaCard:
        prompt = """Extract a tested research idea into one problem statement and one solution statement.
The problem describes the research object, required output, and unmet need. The solution describes the proposed technical mechanism. A tested idea has no paper citation at this stage, so set both evidence arrays to [] exactly. Do not quote, segment, or invent evidence from the input text. Return only JSON:
{"problem":{"label":"...","definition":"...","summary":"...","evidence":[]},"solution":{"label":"...","definition":"...","summary":"...","evidence":[]}}"""
        payload = idea.model_dump(mode="json")
        raw = self.client.complete(prompt, json.dumps(payload, ensure_ascii=False), timeout_seconds=180, max_tokens=3000, retries=1)
        self._trace("idea_card", raw)
        return self._parse_idea_card(raw)

    def _translate_for_retrieval(self, card: TaxonomyIdeaCard) -> TaxonomyIdeaCard | None:
        """Canonicalize an idea card only when its current wording has no lexical bridge to the space."""
        prompt = """Rewrite this research idea card in precise academic English for retrieval against an international paper taxonomy.
Preserve the research problem, technical mechanism, scope, and constraints exactly. Set both evidence arrays to [] exactly. Return only JSON:
{"problem":{"label":"...","definition":"...","summary":"...","evidence":[]},"solution":{"label":"...","definition":"...","summary":"...","evidence":[]}}"""
        try:
            raw = self.client.complete(
                prompt,
                json.dumps(card.model_dump(mode="json"), ensure_ascii=False),
                timeout_seconds=180,
                max_tokens=3000,
                retries=1,
            )
            self._trace("idea_card_retrieval_normalization", raw)
            return self._parse_idea_card(raw)
        except Exception:
            return None

    def _parse_idea_card(self, raw: str) -> TaxonomyIdeaCard:
        data = self.parser.load_json(raw)
        if isinstance(data, dict):
            for side in ("problem", "solution"):
                draft = data.get(side)
                if isinstance(draft, dict):
                    draft["evidence"] = []
        return self.parser.parse_model(json.dumps(data, ensure_ascii=False), TaxonomyIdeaCard)

    @staticmethod
    def _best_retrieval_score(candidates: list[_ScoredLeaf]) -> float:
        return max((item.score for item in candidates), default=0.0)

    def _retrieve(self, draft: TaxonomyLeafDraft, tree: TaxonomyTreeKind, limit: int) -> list[_ScoredLeaf]:
        document = self.repository.tree(tree)
        by_id = {node.node_id: node for node in document.nodes}
        query = " ".join([draft.label, draft.definition, draft.summary])
        routed_category_ids = self._semantic_root_routes(draft, document, by_id)
        candidates: list[_ScoredLeaf] = []
        for node in document.nodes:
            if node.node_kind != TaxonomyNodeKind.PAPER_LEAF:
                continue
            document_text = " ".join([node.label, node.definition, node.summary, *self._path(node, by_id)])
            score = _token_jaccard(query, document_text)
            candidates.append(_ScoredLeaf(
                node=node,
                score=score,
                path=self._path(node, by_id),
                semantic_route=bool(routed_category_ids & self._ancestor_ids(node, by_id)),
            ))
        ranked = sorted(candidates, key=lambda item: (-item.score, item.node.node_id))
        if not routed_category_ids:
            return ranked[:limit]
        routed = [item for item in ranked if item.semantic_route]
        lexical_quota = max(1, limit // 2)
        selected: list[_ScoredLeaf] = []
        seen: set[str] = set()
        for item in [*routed[: max(1, limit - lexical_quota)], *ranked]:
            if item.node.node_id in seen:
                continue
            selected.append(item)
            seen.add(item.node.node_id)
            if len(selected) >= limit:
                break
        return selected

    def _semantic_root_routes(
        self,
        draft: TaxonomyLeafDraft,
        document,
        by_id: dict[str, TaxonomyNode],
    ) -> set[str]:
        """Ask the matching model for broad semantic routes before leaf ranking.

        The lexical rank remains a coverage channel. It never rejects a route
        proposed from the idea's meaning, so terminology drift cannot silently
        remove a semantically equivalent historical contribution.
        """
        root = next((node for node in document.nodes if node.parent_id is None), None)
        if root is None:
            return set()
        categories = [
            node for node in document.nodes
            if node.node_kind == TaxonomyNodeKind.CATEGORY and node.parent_id == root.node_id
        ]
        if len(categories) < 2:
            return set()
        prompt = """Route one research statement into the broadest relevant categories of a paper taxonomy.
Select one to four category_ids whose descendants may contain semantically related historical contributions. Consider synonyms and equivalent scientific formulations. Return only JSON:
{"category_ids":["..."]}
Choose identifiers only from the supplied categories."""
        payload = {
            "tree": document.tree.value,
            "research_statement": draft.model_dump(mode="json"),
            "categories": [
                {
                    "category_id": node.node_id,
                    "label": node.label,
                    "definition": node.definition,
                    "inclusion_criteria": node.inclusion_criteria,
                    "exclusion_criteria": node.exclusion_criteria,
                }
                for node in categories
            ],
        }
        try:
            raw = self.client.complete(prompt, json.dumps(payload, ensure_ascii=False), timeout_seconds=120, max_tokens=800, retries=1)
            self._trace(f"{document.tree.value}_semantic_route", raw)
            data = json.loads(self.parser._extract_json(raw))
        except Exception:
            return set()
        allowed = {node.node_id for node in categories}
        selected = data.get("category_ids", []) if isinstance(data, dict) else []
        return {str(item) for item in selected if str(item) in allowed}

    @staticmethod
    def _ancestor_ids(node: TaxonomyNode, by_id: dict[str, TaxonomyNode]) -> set[str]:
        ancestors: set[str] = set()
        current = node
        while current.parent_id:
            ancestors.add(current.parent_id)
            current = by_id.get(current.parent_id)
            if current is None:
                break
        return ancestors

    def _candidate_edges(
        self,
        problem: TaxonomyLeafDraft,
        solution: TaxonomyLeafDraft,
        problems: list[_ScoredLeaf],
        solutions: list[_ScoredLeaf],
        candidate_limit: int,
    ) -> list[ContributionEdge]:
        """Retrieve relation evidence through both legacy and joint channels.

        The legacy channel preserves edges induced by independently retrieved
        node candidates.  The joint channel ranks every archived contribution
        directly against the input problem and solution.  Their union avoids
        losing a historical contribution solely because one endpoint falls
        just outside a side-specific node cutoff.
        """
        legacy = self._legacy_candidate_edges(problems, solutions)
        joint = self._joint_edge_candidates(problem, solution, candidate_limit)
        selected: list[ContributionEdge] = []
        seen: set[str] = set()
        for edge in [*joint, *legacy]:
            if edge.edge_id in seen:
                continue
            selected.append(edge)
            seen.add(edge.edge_id)
        return selected

    def _legacy_candidate_edges(
        self,
        problems: list[_ScoredLeaf],
        solutions: list[_ScoredLeaf],
    ) -> list[ContributionEdge]:
        problem_scores = {item.node.node_id: item.score for item in problems}
        solution_scores = {item.node.node_id: item.score for item in solutions}
        ranked: list[tuple[float, str, ContributionEdge]] = []
        for edge in self.repository.edges().edges:
            problem_score = problem_scores.get(edge.problem_leaf_id)
            solution_score = solution_scores.get(edge.solution_leaf_id)
            if problem_score is None or solution_score is None:
                continue
            ranked.append((problem_score + solution_score, edge.edge_id, edge))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in ranked[: max(24, len(problems) + len(solutions))]]

    def _joint_edge_candidates(
        self,
        problem: TaxonomyLeafDraft,
        solution: TaxonomyLeafDraft,
        candidate_limit: int,
    ) -> list[ContributionEdge]:
        """Rank archived contribution pairs by joint textual coverage.

        A sum is deliberately used as the high-recall first stage.  The later
        semantic judgement receives both endpoints and verifies whether the
        pair is a coherent historical relation.  This separation keeps lexical
        retrieval from deciding scientific equivalence by itself.
        """
        problem_nodes = {
            node.node_id: node
            for node in self.repository.tree(TaxonomyTreeKind.PROBLEM).nodes
        }
        solution_nodes = {
            node.node_id: node
            for node in self.repository.tree(TaxonomyTreeKind.SOLUTION).nodes
        }
        problem_query = self._draft_text(problem)
        solution_query = self._draft_text(solution)
        ranked: list[_ScoredEdge] = []
        for edge in self.repository.edges().edges:
            problem_node = problem_nodes.get(edge.problem_leaf_id)
            solution_node = solution_nodes.get(edge.solution_leaf_id)
            if problem_node is None or solution_node is None:
                continue
            score = (
                _token_jaccard(problem_query, self._node_text(problem_node, problem_nodes))
                + _token_jaccard(solution_query, self._node_text(solution_node, solution_nodes))
            )
            ranked.append(_ScoredEdge(edge=edge, score=score))
        ranked.sort(key=lambda item: (-item.score, item.edge.edge_id))
        edge_limit = max(8, candidate_limit)
        return [item.edge for item in ranked[:edge_limit]]

    def _judge(
        self,
        idea: IdeaInput,
        card: TaxonomyIdeaCard,
        problems: list[_ScoredLeaf],
        solutions: list[_ScoredLeaf],
        edges: list[ContributionEdge],
        *,
        mask_input_identity: bool,
    ) -> TaxonomyMatchDecision:
        prompt = """Assess a research idea against a paper-based problem taxonomy and solution taxonomy.
Judge the problem and solution independently. Use matched when a candidate leaf states materially the same research object or technical mechanism; use similar for a near-equivalent candidate with bounded differences; use unmatched when the supplied candidates provide no material overlap. Select a leaf_id only for matched or similar.

Each contribution edge is one archived historical problem-solution contribution. Select relationship_edge_id only as a candidate hypothesis when its endpoints are selected for both node matches. The relationship candidate will receive an independent semantic verification step, so do not infer that endpoint alignment alone proves the same historical contribution. When no offered edge is useful for selecting the node pair, set relationship_edge_id to null and assess the two node candidates independently.
Return only JSON:
{"problem_match":{"verdict":"matched|similar|unmatched","leaf_id":"candidate or selected-edge endpoint id or null","reason":"..."},"solution_match":{"verdict":"matched|similar|unmatched","leaf_id":"candidate or selected-edge endpoint id or null","reason":"..."},"relationship_edge_id":"candidate edge id or null","confidence":0.0,"reason":"integrated explanation","shared_aspects":[],"differentiating_aspects":[]}
For each side, a valid leaf_id may come from that side's candidate list or from the same-side endpoint of a supplied contribution edge. When the two selected leaves do not form one supplied edge, set relationship_edge_id to null. Copy every identifier exactly. paper_id and contribution_id are never valid selections. Do not output numeric retrieval scores."""
        problem_nodes = {
            node.node_id: node
            for node in self.repository.tree(TaxonomyTreeKind.PROBLEM).nodes
        }
        solution_nodes = {
            node.node_id: node
            for node in self.repository.tree(TaxonomyTreeKind.SOLUTION).nodes
        }
        payload = {
            "idea": self._matching_idea_payload(idea, mask_input_identity),
            "idea_card": self._matching_card_payload(card, mask_input_identity),
            "problem_candidates": [self._judge_candidate_payload(item) for item in problems],
            "solution_candidates": [self._judge_candidate_payload(item) for item in solutions],
            "contribution_edges": [
                self._judge_edge_payload(edge, problem_nodes, solution_nodes)
                for edge in edges
            ],
        }
        request_prompt = prompt
        for attempt in range(2):
            raw = self.client.complete(
                request_prompt,
                json.dumps(payload, ensure_ascii=False),
                timeout_seconds=240,
                max_tokens=5000,
                retries=1,
            )
            self._trace("semantic_match" if attempt == 0 else "semantic_match_retry", raw)
            decision = self.parser.parse_model(raw, TaxonomyMatchDecision)
            try:
                return self._validate_or_downgrade_relationship(decision, problems, solutions, edges)
            except ValueError as exc:
                if attempt:
                    raise
                request_prompt = (
                    f"{prompt}\n\nThe prior response violated the candidate identifier contract: {exc}. "
                    "Re-evaluate the same evidence and return one complete JSON object whose selected identifiers are copied exactly from the supplied candidates."
                )
        raise RuntimeError("unreachable semantic matching retry state")

    @classmethod
    def _validate_or_downgrade_relationship(
        cls,
        decision: TaxonomyMatchDecision,
        problems: list[_ScoredLeaf],
        solutions: list[_ScoredLeaf],
        edges: list[ContributionEdge],
    ) -> TaxonomyMatchDecision:
        """Keep valid node evidence when an optional relation assertion is incoherent.

        A relation edge is an additional claim over two independently assessed
        node matches.  An invalid edge claim therefore cannot replace a valid
        node-only assessment.  The downgraded decision still passes the normal
        candidate-membership checks; invalid node selections continue through
        the model correction path in ``_judge``.
        """
        try:
            return cls._validate_decision(decision, problems, solutions, edges)
        except ValueError:
            if not decision.relationship_edge_id:
                raise

        node_only_decision = decision.model_copy(update={"relationship_edge_id": None})
        return cls._validate_decision(node_only_decision, problems, solutions, edges)

    @staticmethod
    def _matching_idea_payload(idea: IdeaInput, mask_identity: bool) -> dict[str, object]:
        if not mask_identity:
            return idea.model_dump(mode="json")
        return {
            "idea_id": "masked_paper_input",
            "problem_text": idea.problem_text,
            "solution_text": idea.solution_text,
        }

    @staticmethod
    def _matching_card_payload(card: TaxonomyIdeaCard, mask_identity: bool) -> dict[str, object]:
        if not mask_identity:
            return card.model_dump(mode="json")
        payload = card.model_dump(mode="json")
        for side in ("problem", "solution"):
            payload[side]["evidence"] = []
        return payload

    @staticmethod
    def _validate_decision(
        decision: TaxonomyMatchDecision,
        problems: list[_ScoredLeaf],
        solutions: list[_ScoredLeaf],
        edges: list[ContributionEdge],
    ) -> TaxonomyMatchDecision:
        edge_id = decision.relationship_edge_id
        if edge_id:
            edge = next((item for item in edges if item.edge_id == edge_id), None)
            if edge is None:
                raise ValueError("relationship_edge_id must reference an offered contribution edge")
            problem_match = TaxonomyNoveltyMatcher._validate_edge_endpoint_match(
                decision.problem_match,
                edge.problem_leaf_id,
                "problem",
            )
            solution_match = TaxonomyNoveltyMatcher._validate_edge_endpoint_match(
                decision.solution_match,
                edge.solution_leaf_id,
                "solution",
            )
            return decision.model_copy(update={
                "problem_match": problem_match,
                "solution_match": solution_match,
                "confidence": max(0.0, min(1.0, decision.confidence)),
            })
        # The model sees both side-specific retrieval candidates and the
        # endpoints embedded in joint contribution candidates.  Validate
        # against that complete, visible evidence set so a valid node choice
        # from a relation candidate is not treated as an identifier error.
        problem_ids = {item.node.node_id for item in problems}
        solution_ids = {item.node.node_id for item in solutions}
        problem_ids.update(edge.problem_leaf_id for edge in edges)
        solution_ids.update(edge.solution_leaf_id for edge in edges)
        problem_match = TaxonomyNoveltyMatcher._validate_node_match(decision.problem_match, problem_ids, "problem")
        solution_match = TaxonomyNoveltyMatcher._validate_node_match(decision.solution_match, solution_ids, "solution")
        return decision.model_copy(update={
            "problem_match": problem_match,
            "solution_match": solution_match,
            "confidence": max(0.0, min(1.0, decision.confidence)),
        })

    @staticmethod
    def _validate_edge_endpoint_match(
        match: TaxonomyNodeMatch,
        expected_leaf_id: str,
        tree: str,
    ) -> TaxonomyNodeMatch:
        if match.verdict == TaxonomyNodeMatchVerdict.UNMATCHED:
            raise ValueError(f"an existing relationship requires a matched or similar {tree} endpoint")
        if match.leaf_id != expected_leaf_id:
            raise ValueError(f"relationship_edge_id must share the selected {tree} endpoint")
        return match

    @staticmethod
    def _validate_node_match(
        match: TaxonomyNodeMatch,
        candidate_ids: set[str],
        tree: str,
    ) -> TaxonomyNodeMatch:
        if match.leaf_id and match.leaf_id not in candidate_ids:
            raise ValueError(f"{tree} match selected a leaf outside the retrieved candidates")
        return match

    def _verify_relationship(
        self,
        card: TaxonomyIdeaCard,
        decision: TaxonomyMatchDecision,
        edges: list[ContributionEdge],
        *,
        mask_input_identity: bool,
    ) -> TaxonomyRelationAssessment:
        """Independently verify a retrieved edge after node-level matching.

        Retrieval and node matching intentionally maximize recall. This stage
        establishes the stronger proposition required by an archived relation:
        the research object, unresolved problem, technical mechanism, and
        contribution claim must describe the same historical contribution.
        """
        problem_leaf_id = decision.problem_match.leaf_id
        solution_leaf_id = decision.solution_match.leaf_id
        if not problem_leaf_id or not solution_leaf_id:
            return TaxonomyRelationAssessment(
                verdict=TaxonomyRelationAssessmentVerdict.INSUFFICIENT_EVIDENCE,
                reason="At least one taxonomy side is unmatched, so a complete contribution relation cannot be verified.",
            )
        edge = self._selected_relation_candidate(decision, edges)
        if edge is None:
            return TaxonomyRelationAssessment(
                verdict=TaxonomyRelationAssessmentVerdict.NOVEL_COMBINATION,
                shared_core_aspects=["independently matched historical problem and solution nodes"],
                essential_differences=["no archived contribution edge connects the selected node pair"],
                reason="The selected historical problem and solution leaves are not connected by an archived contribution edge.",
            )
        problem_nodes = {node.node_id: node for node in self.repository.tree(TaxonomyTreeKind.PROBLEM).nodes}
        solution_nodes = {node.node_id: node for node in self.repository.tree(TaxonomyTreeKind.SOLUTION).nodes}
        prompt = """Verify whether an input problem-solution contribution repeats one archived historical contribution.
This is a relation-level task after independent node matching. Assess four central dimensions: research_object, research_problem, technical_mechanism, and contribution_claim.

Use same_historical_contribution only when all four central dimensions align with the offered candidate edge. Select its edge_id, list all four aligned_dimensions, list the shared core aspects, and leave essential_differences empty. Differences limited to implementation details, datasets, benchmarks, or evaluation settings may remain non-essential.
Use analogous_historical_contribution when an offered candidate belongs to the same research family but at least one central dimension differs. Select its edge_id, list aligned_dimensions, shared_core_aspects, and essential_differences.
Use novel_combination when the offered candidate edge does not state the input contribution relation. Use insufficient_evidence when the supplied material does not establish a complete relation. These two verdicts must use edge_id null.
Return only JSON:
{"verdict":"same_historical_contribution|analogous_historical_contribution|novel_combination|insufficient_evidence","edge_id":"candidate edge id or null","aligned_dimensions":["research_object|research_problem|technical_mechanism|contribution_claim"],"shared_core_aspects":[],"essential_differences":[],"reason":"..."}
Use only the supplied candidate edge_id. Do not infer identity from a common category, a shared broad task, or an endpoint connection alone."""
        payload = {
            "input_contribution": self._matching_card_payload(card, mask_input_identity),
            "selected_problem_leaf": self._edge_endpoint_payload(problem_nodes.get(problem_leaf_id)),
            "selected_solution_leaf": self._edge_endpoint_payload(solution_nodes.get(solution_leaf_id)),
            "candidate_edge": self._judge_edge_payload(edge, problem_nodes, solution_nodes) if edge else None,
        }
        request_prompt = prompt
        for attempt in range(2):
            raw = self.relation_client.complete(
                request_prompt,
                json.dumps(payload, ensure_ascii=False),
                timeout_seconds=240,
                max_tokens=3200,
                retries=1,
            )
            self._trace("relation_verification" if attempt == 0 else "relation_verification_retry", raw)
            try:
                assessment = self.parser.parse_model(raw, TaxonomyRelationAssessment)
                if assessment.edge_id and (edge is None or assessment.edge_id != edge.edge_id):
                    raise ValueError("relation verification selected an edge outside its supplied candidate")
                return assessment
            except (LLMOutputParseError, ValueError) as exc:
                if attempt:
                    raise
                request_prompt = (
                    f"{prompt}\n\nThe prior response violated the required JSON or candidate-edge contract: {exc}. "
                    "Re-evaluate the same evidence and return one complete JSON object using only the supplied candidate edge_id."
                )
        raise RuntimeError("unreachable relation verification retry state")

    @staticmethod
    def _selected_relation_candidate(
        decision: TaxonomyMatchDecision,
        edges: list[ContributionEdge],
    ) -> ContributionEdge | None:
        if decision.relationship_edge_id:
            return next((edge for edge in edges if edge.edge_id == decision.relationship_edge_id), None)
        return next(
            (
                edge for edge in edges
                if edge.problem_leaf_id == decision.problem_match.leaf_id
                and edge.solution_leaf_id == decision.solution_match.leaf_id
            ),
            None,
        )

    @staticmethod
    def _relationship_match(
        assessment: TaxonomyRelationAssessment,
        edges: list[ContributionEdge],
    ) -> TaxonomyRelationshipMatch:
        if assessment.verdict == TaxonomyRelationAssessmentVerdict.SAME_HISTORICAL_CONTRIBUTION:
            edge = next((item for item in edges if item.edge_id == assessment.edge_id), None)
            if edge is None:
                raise ValueError("verified historical relation is absent from candidate evidence")
            return TaxonomyRelationshipMatch(
                verdict=TaxonomyRelationshipMatchVerdict.EXISTING_RELATION,
                edge_id=edge.edge_id,
                aligned_dimensions=assessment.aligned_dimensions,
                shared_core_aspects=assessment.shared_core_aspects,
                essential_differences=assessment.essential_differences,
                reason=assessment.reason,
            )
        if assessment.verdict == TaxonomyRelationAssessmentVerdict.ANALOGOUS_HISTORICAL_CONTRIBUTION:
            edge = next((item for item in edges if item.edge_id == assessment.edge_id), None)
            if edge is None:
                raise ValueError("verified analogous relation is absent from candidate evidence")
            return TaxonomyRelationshipMatch(
                verdict=TaxonomyRelationshipMatchVerdict.ANALOGOUS_RELATION,
                edge_id=edge.edge_id,
                aligned_dimensions=assessment.aligned_dimensions,
                shared_core_aspects=assessment.shared_core_aspects,
                essential_differences=assessment.essential_differences,
                reason=assessment.reason,
            )
        if assessment.verdict == TaxonomyRelationAssessmentVerdict.NOVEL_COMBINATION:
            return TaxonomyRelationshipMatch(
                verdict=TaxonomyRelationshipMatchVerdict.NOVEL_COMBINATION,
                aligned_dimensions=assessment.aligned_dimensions,
                shared_core_aspects=assessment.shared_core_aspects,
                essential_differences=assessment.essential_differences,
                reason=assessment.reason,
            )
        return TaxonomyRelationshipMatch(
            verdict=TaxonomyRelationshipMatchVerdict.INSUFFICIENT_EVIDENCE,
            aligned_dimensions=assessment.aligned_dimensions,
            shared_core_aspects=assessment.shared_core_aspects,
            essential_differences=assessment.essential_differences,
            reason=assessment.reason,
        )

    @staticmethod
    def _path(node: TaxonomyNode, by_id: dict[str, TaxonomyNode]) -> list[str]:
        labels: list[str] = []
        current = node
        while current:
            labels.append(current.label)
            current = by_id.get(current.parent_id) if current.parent_id else None
        return list(reversed(labels))

    @staticmethod
    def _candidate_payload(item: _ScoredLeaf) -> dict[str, object]:
        node = item.node
        return {
            "leaf_id": node.node_id,
            "paper_id": node.paper_id,
            "contribution_id": node.contribution_id,
            "label": node.label,
            "definition": node.definition,
            "summary": node.summary,
            "path": item.path,
            "evidence": [evidence.model_dump(mode="json") for evidence in node.evidence[:2]],
        }

    @staticmethod
    def _judge_candidate_payload(item: _ScoredLeaf) -> dict[str, object]:
        """Expose selectable scientific content while retaining provenance in reports."""
        node = item.node
        return {
            "leaf_id": node.node_id,
            "label": node.label,
            "definition": node.definition,
            "summary": node.summary,
            "path": item.path,
            "evidence": [
                {"source_location": evidence.source_location, "quote": evidence.quote}
                for evidence in node.evidence[:2]
            ],
        }

    def _judge_edge_payload(
        self,
        edge: ContributionEdge,
        problem_nodes: dict[str, TaxonomyNode],
        solution_nodes: dict[str, TaxonomyNode],
    ) -> dict[str, object]:
        """Expose a relation candidate with both anonymized semantic endpoints."""
        problem = problem_nodes.get(edge.problem_leaf_id)
        solution = solution_nodes.get(edge.solution_leaf_id)
        return {
            "edge_id": edge.edge_id,
            "problem_leaf_id": edge.problem_leaf_id,
            "solution_leaf_id": edge.solution_leaf_id,
            "problem": self._edge_endpoint_payload(problem),
            "solution": self._edge_endpoint_payload(solution),
            "relation_type": edge.relation_type.value,
            "validation_level": edge.validation_level.value,
            "evidence": [
                {"source_location": evidence.source_location, "quote": evidence.quote}
                for evidence in edge.evidence[:1]
            ],
        }

    @staticmethod
    def _draft_text(draft: TaxonomyLeafDraft) -> str:
        return " ".join([draft.label, draft.definition, draft.summary])

    def _node_text(self, node: TaxonomyNode, nodes: dict[str, TaxonomyNode]) -> str:
        return " ".join([node.label, node.definition, node.summary, *self._path(node, nodes)])

    def _edge_endpoint_payload(
        self,
        node: TaxonomyNode | None,
    ) -> dict[str, object]:
        if node is None:
            return {}
        return {
            "leaf_id": node.node_id,
            "label": node.label,
            "definition": node.definition,
        }

    def _trace(self, name: str, text: str) -> None:
        if self.trace_dir is None:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        (self.trace_dir / f"{name}.txt").write_text(text, encoding="utf-8")


def _token_jaccard(left: str, right: str) -> float:
    left_tokens = set(re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{1,}", left.casefold()))
    right_tokens = set(re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{1,}", right.casefold()))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
