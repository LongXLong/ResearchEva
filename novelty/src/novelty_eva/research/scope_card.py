"""Model-grounded research boundaries for reusable novelty reference spaces."""

from __future__ import annotations

import json
from pathlib import Path

from novelty_eva.llm.client import LLMClient
from novelty_eva.llm.parser import LLMJsonParser
from novelty_eva.schemas.research import CorpusPaperRecord, ResearchRequest, ScopeAdmissionProfile, ScopeCard


class ScopeCardBuilder:
    """Create one archived semantic boundary from declared research inputs."""

    def __init__(self, definition_client: LLMClient, profile_client: LLMClient | None = None, *, trace_path: Path | None = None):
        self.definition_client = definition_client
        self.profile_client = profile_client or definition_client
        self.parser = LLMJsonParser()
        self.trace_path = Path(trace_path) if trace_path else None

    def build(self, request: ResearchRequest, seed_papers: list[CorpusPaperRecord]) -> ScopeCard:
        display_name = (request.domain or "").strip()
        payload = {
            "display_name": display_name,
            "declared_idea": request.idea.model_dump(mode="json"),
            "representative_seed_papers": [
                {
                    "title": paper.title,
                    "abstract": paper.abstract[:900],
                    "year": paper.year,
                    "venue": paper.venue,
                }
                for paper in seed_papers[:8]
            ],
        }
        raw = self.definition_client.complete(
            self._prompt(),
            json.dumps(payload, ensure_ascii=False),
            timeout_seconds=180,
            max_tokens=1600,
            retries=1,
        )
        self._trace("scope_card", raw)
        try:
            card = self.parser.parse_model(raw, ScopeCard)
        except Exception as exc:
            if not display_name:
                raise ValueError("Cannot determine the research area and scope from this idea. Add the research problem and solution, or specify a research area, then retry.") from exc
            raise
        display_name = display_name or card.display_name.strip()
        card = card.model_copy(update={"display_name": display_name})
        if not card.exclusion_boundary.strip():
            raise ValueError("ScopeCard must define an exclusion_boundary")
        profile = self._build_admission_profile(card, payload)
        return card.model_copy(update={
            "display_name": display_name,
            "schema_version": "1.4",
            "admission_profile": profile,
        })

    def _build_admission_profile(self, card: ScopeCard, seed_payload: dict[str, object]) -> ScopeAdmissionProfile:
        payload = {
            "scope_card": card.model_dump(mode="json", exclude={"admission_profile"}),
            "representative_seed_papers": seed_payload["representative_seed_papers"],
        }
        raw = self.profile_client.complete(
            self._profile_prompt(),
            json.dumps(payload, ensure_ascii=False),
            timeout_seconds=180,
            max_tokens=700,
            retries=1,
        )
        self._trace("admission_profile", raw)
        return self.parser.parse_model(raw, ScopeAdmissionProfile)

    @staticmethod
    def _prompt() -> str:
        return """You define the scientific scope of a reusable literature reference space.
Ground every statement in the declared idea and representative seed evidence. The declared idea describes a research field, not one paper's solution: its problem is the shared field problem and its solution names alternative or complementary method families. Never turn one method family into a conjunctive requirement for candidates. The card guides retrieval, screening, extraction, taxonomy construction, and reporting, so preserve the stated research boundary and state the admission test in scientifically falsifiable language.

Scope-width test for contribution_boundary: a prior work belongs when its primary claimed contribution directly advances the shared field problem, even if it uses a different approach or addresses only one part of that problem. A work does not belong merely because it shares generic technical terms or an application scenario with the declared idea, and a candidate need not reproduce any particular mechanism from the declared idea.

If display_name is supplied, preserve it exactly and use it as the user-specified field boundary.
If display_name is empty, infer a concise research-field name from declared_idea's problem and solution and the available seed evidence. Do not use the paper title or idea identifier as a substitute. Do not invent a field unsupported by the input. If the input is insufficient to determine the field, return an empty display_name so the caller can request clarification before retrieval.

Return only JSON in this exact form:
{"schema_version":"1.4","display_name":"...","research_object":"...","contribution_boundary":"...","application_boundary":"...","exclusion_boundary":"...","coverage_topics":["..."]}

research_object states the scientific phenomenon, task, system, or artifact studied by the direction.
contribution_boundary states the method, analysis, evaluation, resource, or system contributions that belong in the reference space when they are the paper's primary claimed contribution. It must state the scientific mechanism, knowledge, or capability the paper advances and distinguish it from prerequisite capability, generic optimization, or infrastructure work that may share the same research object.
application_boundary states the strict admission condition for an external-domain paper. Such a paper belongs only when its primary claim introduces a reusable scope mechanism, or when it supplies a controlled evaluation that yields evidence about that mechanism itself. Downstream task utility, a task-specific workflow, model deployment, prompt use, or system integration alone never satisfies this condition.
exclusion_boundary states the neighbouring research objectives, capability uses, and contribution types outside the space even when they share terminology with the research object. It must explicitly cover downstream task adaptation, workflow integration, or domain deployment whose primary contribution concerns the external task rather than the stated scientific mechanism. Derive it from the declared idea and seed evidence; do not name individual papers.
coverage_topics contains four to eight concise, stable research branches represented by the declared scope and seed evidence.
Use field-level scientific language. Do not mention reference-space workflow, model prompts, search databases, file paths, paper names, authors, or temporary examples."""

    @staticmethod
    def _profile_prompt() -> str:
        return """Derive the factual admission profile for a paper-level scientific space.
Read the complete ScopeCard and seed evidence. The profile must cover every operating stage explicitly central to ScopeCard.research_object, ScopeCard.contribution_boundary, and ScopeCard.application_boundary. It must remain narrow enough to reject neighbouring contribution types named by ScopeCard.exclusion_boundary.

Return only JSON in this exact form:
{"allowed_claim_forms":["method","system"],"allowed_operating_contexts":["inference_or_runtime","test_time_adaptation"],"requires_reusable_claim":true}

Each array contains individual values. allowed_claim_forms accepts only method, resource, evaluation, system, model_or_training, application_workflow, theory_or_analysis, or other. allowed_operating_contexts accepts only inference_or_runtime, test_time_adaptation, training_or_model_design, analysis_or_measurement, external_workflow, or other. allowed_claim_forms includes only forms that can themselves contribute a paper-level problem and solution pair for this scope. allowed_operating_contexts includes each operating stage that is central to the declared research object and contribution boundary. requires_reusable_claim is true when transfer beyond one external task is part of the scientific contribution. Build a complete profile from the ScopeCard rather than from a single seed paper."""

    def _trace(self, name: str, raw: str) -> None:
        if self.trace_path is None:
            return
        path = self.trace_path if name == "scope_card" else self.trace_path.with_name(f"{name}.txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(raw, encoding="utf-8")
