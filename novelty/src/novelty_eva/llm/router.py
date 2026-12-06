"""Explicit model routing for construction and final novelty judgement."""

from __future__ import annotations

from enum import Enum

from novelty_eva.llm.client import LLMClient, _get_env
from novelty_eva.utils.exceptions import LLMConfigurationError


class LLMTask(str, Enum):
    """Stable task names used by the novelty-space pipeline."""

    SCREENING_CLAIM_EXTRACTION = "screening_claim_extraction"
    SCREENING_SCOPE_ADJUDICATION = "screening_scope_adjudication"
    SCOPE_DEFINITION = "scope_definition"
    SCOPE_ADMISSION_PROFILE = "scope_admission_profile"
    QUERY_PLANNING = "query_planning"
    PAPER_EXTRACTION = "paper_extraction"
    TAXONOMY_DESIGN = "taxonomy_design"
    TAXONOMY_CLASSIFICATION = "taxonomy_classification"
    TAXONOMY_AUDIT = "taxonomy_audit"
    TAXONOMY_ALIGNMENT = "taxonomy_alignment"
    IDEA_EXTRACTION = "idea_extraction"
    DOMAIN_SCOPE_SEED = "domain_scope_seed"
    SEMANTIC_MATCHING = "semantic_matching"
    SEMANTIC_RELATION_VERIFICATION = "semantic_relation_verification"


class NoveltyModelRouter:
    """Route repeated extraction work and taxonomy reasoning to suited models."""

    def __init__(
        self,
        construction: LLMClient,
        scope_admission_profiler: LLMClient | None = None,
        screening_claim_extractor: LLMClient | None = None,
        screening_scope_adjudicator: LLMClient | None = None,
        taxonomy_designer: LLMClient | None = None,
        taxonomy_auditor: LLMClient | None = None,
        matching: LLMClient | None = None,
        relation_verifier: LLMClient | None = None,
    ):
        self.construction = construction
        self.scope_admission_profiler = scope_admission_profiler or construction
        self.screening_claim_extractor = screening_claim_extractor or construction
        self.screening_scope_adjudicator = screening_scope_adjudicator or construction
        self.taxonomy_designer = taxonomy_designer
        self.taxonomy_auditor = taxonomy_auditor
        self.matching = matching
        self.relation_verifier = relation_verifier

    @classmethod
    def from_environment(cls) -> "NoveltyModelRouter":
        base_url = _get_env("NOVELTY_QWEN_BASE_URL") or "http://127.0.0.1:18000/v1"
        api_key = _get_env("NOVELTY_QWEN_API_KEY") or "local"
        model = _get_env("NOVELTY_QWEN_MODEL") or "qwen3-30b"
        try:
            construction = LLMClient(api_key=api_key, base_url=base_url, model=model)
            scope_admission_profiler = LLMClient(api_key=api_key, base_url=base_url, model=model)
            screening_claim_extractor = LLMClient(api_key=api_key, base_url=base_url, model=model)
            screening_scope_adjudicator = LLMClient(api_key=api_key, base_url=base_url, model=model)
            taxonomy_designer = LLMClient(model=_get_env("NOVELTY_TAXONOMY_DESIGN_MODEL") or "gpt-5.4")
            taxonomy_auditor = LLMClient(model=_get_env("NOVELTY_TAXONOMY_AUDIT_MODEL") or "gpt-5.4")
        except Exception as exc:
            raise LLMConfigurationError(f"local construction model configuration failed: {exc}") from exc
        return cls(
            construction=construction,
            scope_admission_profiler=scope_admission_profiler,
            screening_claim_extractor=screening_claim_extractor,
            screening_scope_adjudicator=screening_scope_adjudicator,
            taxonomy_designer=taxonomy_designer,
            taxonomy_auditor=taxonomy_auditor,
        )

    def for_task(self, task: LLMTask) -> LLMClient:
        if task in {
            LLMTask.SCOPE_DEFINITION,
            LLMTask.QUERY_PLANNING,
            LLMTask.PAPER_EXTRACTION,
            LLMTask.DOMAIN_SCOPE_SEED,
            LLMTask.TAXONOMY_CLASSIFICATION,
        }:
            return self.construction
        if task == LLMTask.SCOPE_ADMISSION_PROFILE:
            return self.scope_admission_profiler
        if task == LLMTask.SCREENING_CLAIM_EXTRACTION:
            return self.screening_claim_extractor
        if task == LLMTask.SCREENING_SCOPE_ADJUDICATION:
            return self.screening_scope_adjudicator
        if task == LLMTask.TAXONOMY_DESIGN:
            if self.taxonomy_designer is None:
                if not isinstance(self.construction, LLMClient):
                    return self.construction
                self.taxonomy_designer = LLMClient(model=_get_env("NOVELTY_TAXONOMY_DESIGN_MODEL") or "gpt-5.4")
            return self.taxonomy_designer
        if task in {LLMTask.TAXONOMY_AUDIT, LLMTask.TAXONOMY_ALIGNMENT}:
            if self.taxonomy_auditor is None:
                if not isinstance(self.construction, LLMClient):
                    return self.construction
                self.taxonomy_auditor = LLMClient(model=_get_env("NOVELTY_TAXONOMY_AUDIT_MODEL") or "gpt-5.4-high")
            return self.taxonomy_auditor
        if task == LLMTask.SEMANTIC_RELATION_VERIFICATION:
            if self.relation_verifier is None:
                self.relation_verifier = LLMClient(
                    model=_get_env("NOVELTY_RELATION_VERIFICATION_MODEL")
                    or _get_env("NOVELTY_SEMANTIC_MATCHING_MODEL")
                    or "gpt-5.4"
                )
            return self.relation_verifier
        if self.matching is None:
            self.matching = LLMClient(model=_get_env("NOVELTY_SEMANTIC_MATCHING_MODEL") or "gpt-5.4")
        return self.matching

    def manifest(self) -> dict[str, dict[str, str | bool]]:
        return {
            "construction": {
                "model": self.construction.model,
                "base_url_visible": bool(self.construction.base_url),
            },
            "scope_admission_profile": {
                "model": self.scope_admission_profiler.model,
                "base_url_visible": bool(self.scope_admission_profiler.base_url),
            },
            "screening_claim_extraction": {
                "model": self.screening_claim_extractor.model,
                "base_url_visible": bool(self.screening_claim_extractor.base_url),
            },
            "screening_scope_adjudication": {
                "model": self.screening_scope_adjudicator.model,
                "base_url_visible": bool(self.screening_scope_adjudicator.base_url),
            },
            "taxonomy_designer": {
                "model": self.taxonomy_designer.model if self.taxonomy_designer else "deferred",
                "base_url_visible": bool(self.taxonomy_designer and self.taxonomy_designer.base_url),
            },
            "taxonomy_auditor": {
                "model": self.taxonomy_auditor.model if self.taxonomy_auditor else "deferred",
                "base_url_visible": bool(self.taxonomy_auditor and self.taxonomy_auditor.base_url),
            },
            "matching": {
                "model": self.matching.model if self.matching else "deferred",
                "base_url_visible": bool(self.matching and self.matching.base_url),
            },
            "relation_verification": {
                "model": self.relation_verifier.model if self.relation_verifier else "deferred",
                "base_url_visible": bool(self.relation_verifier and self.relation_verifier.base_url),
            },
        }
