"""Schemas for corpus-to-taxonomy research runs."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator, model_validator

from novelty_eva.schemas.common import StrictBaseModel, ensure_not_empty
from novelty_eva.schemas.evaluation import IdeaInput


class SeedPaperIdentity(StrictBaseModel):
    """Explicit identity of the seed paper that must not enter the reference space.

    Only bibliographic and file-content identity fields are allowed; the
    candidate exclusion must never fall back to broad topical similarity.
    """

    title: str
    paper_id: str | None = None
    doi: str | None = None
    sha256: str | None = None


class DomainScopeSeed(StrictBaseModel):
    """Field-level construction seed derived from one paper.

    Kept separate from that paper's own contribution (``IdeaInput``): the build
    consumes this seed, while the paper contribution remains the evaluation
    input.  The two artifacts are archived side by side.
    """

    domain: str
    idea: IdeaInput
    declared_domain: str | None = None
    domain_source: str = "inferred_from_paper"
    source_paper_id: str | None = None
    generated_at: str | None = None
    generator_contract: str = "domain_scope_seed.v2"

    @field_validator("domain")
    @classmethod
    def domain_not_empty(cls, value: str) -> str:
        return ensure_not_empty(value, "domain")


class ResearchRequest(StrictBaseModel):
    """Configuration for a reproducible taxonomy-space construction run."""

    idea: IdeaInput
    domain: str | None = None
    seed_paper_identity: SeedPaperIdentity | None = None
    start_year: int = 2018
    end_year: int = 2026
    databases: list[str] = Field(default_factory=lambda: ["openalex", "semantic_scholar", "arxiv"])
    # Per-round screening budget, not a permanent candidate-pool cap: unscreened
    # candidates stay in the merged pool and are resumed in later rounds.
    max_candidates: int = 2000
    max_search_queries: int = 8
    openalex_max_results_per_query: int = 120
    arxiv_max_results_per_query: int = 300
    min_space_papers: int = 300
    max_space_papers: int = 1000
    max_paper_chars: int = 12000
    corpus_csv: str | None = None
    manual_corpus_csv: str | None = None
    seed_corpus_csv: str | None = None
    taxonomy_min_split_items: int = 12
    taxonomy_max_depth: int = 4
    unpaywall_email: str | None = None

    @field_validator("databases")
    @classmethod
    def databases_not_empty(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("databases must contain at least one source")
        return cleaned

    @model_validator(mode="after")
    def validate_space_size(self) -> "ResearchRequest":
        if min(self.max_candidates, self.max_search_queries, self.openalex_max_results_per_query, self.arxiv_max_results_per_query) < 1:
            raise ValueError("candidate retrieval limits must be positive")
        if self.min_space_papers >= self.max_space_papers:
            raise ValueError("min_space_papers must be lower than max_space_papers")
        # max_candidates is a per-round review budget, not the candidate-pool limit, so it may be below
        # max_space_papers. Track total, screened, pending, and eligible candidates separately.
        return self


class ScopeAdmissionProfile(StrictBaseModel):
    """Scope-specific factual constraints for paper-level space admission."""

    allowed_claim_forms: list[str] = Field(default_factory=list)
    allowed_operating_contexts: list[str] = Field(default_factory=list)
    requires_reusable_claim: bool = True

    @field_validator("allowed_claim_forms")
    @classmethod
    def allowed_claim_forms_are_valid(cls, value: list[str]) -> list[str]:
        allowed = {
            "method", "resource", "evaluation", "system", "model_or_training",
            "application_workflow", "theory_or_analysis", "other",
        }
        return _validate_scope_profile_values(value, allowed, "allowed_claim_forms")

    @field_validator("allowed_operating_contexts")
    @classmethod
    def allowed_operating_contexts_are_valid(cls, value: list[str]) -> list[str]:
        allowed = {
            "inference_or_runtime", "test_time_adaptation", "training_or_model_design",
            "analysis_or_measurement", "external_workflow", "other",
        }
        return _validate_scope_profile_values(value, allowed, "allowed_operating_contexts")


def _validate_scope_profile_values(value: list[str], allowed: set[str], field_name: str) -> list[str]:
    cleaned: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text and text in allowed and text not in cleaned:
            cleaned.append(text)
    if not cleaned:
        raise ValueError(f"{field_name} must contain at least one supported value")
    return cleaned


class ScopeCard(StrictBaseModel):
    """Canonical research boundary shared by every stage of one space run."""

    schema_version: str = "1.4"
    display_name: str
    research_object: str
    contribution_boundary: str
    application_boundary: str
    exclusion_boundary: str = ""
    coverage_topics: list[str] = Field(default_factory=list)
    admission_profile: ScopeAdmissionProfile | None = None

    @field_validator(
        "display_name",
        "research_object",
        "contribution_boundary",
        "application_boundary",
    )
    @classmethod
    def card_text_not_empty(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)

    @field_validator("coverage_topics")
    @classmethod
    def coverage_topics_not_empty(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            topic = " ".join(str(item or "").split())
            if topic and topic.casefold() not in {existing.casefold() for existing in cleaned}:
                cleaned.append(topic)
        if not cleaned:
            raise ValueError("coverage_topics must contain at least one topic")
        return cleaned[:8]

    def prompt_context(self) -> dict[str, object]:
        """Return the complete semantic boundary supplied to model tasks."""
        return self.model_dump(mode="json")


class PlannedSearchQuery(StrictBaseModel):
    """One query in a structured literature search plan."""

    query: str
    intent: str
    source: str = "heuristic"
    rationale: str = ""
    weight: float = 1.0
    coverage_topics: list[str] = Field(default_factory=list)

    @field_validator("query", "intent")
    @classmethod
    def query_text_not_empty(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)


class ResearchQueryPlan(StrictBaseModel):
    """Multi-query plan used to collect a balanced paper corpus."""

    primary_query: str
    queries: list[PlannedSearchQuery] = Field(default_factory=list)
    positive_terms: list[str] = Field(default_factory=list)
    negative_terms: list[str] = Field(default_factory=list)
    coverage_topics: list[str] = Field(default_factory=list)
    rationale: str = ""

    @field_validator("primary_query")
    @classmethod
    def primary_query_not_empty(cls, value: str) -> str:
        return ensure_not_empty(value, "primary_query")


class CorpusPaperRecord(StrictBaseModel):
    """One normalized search, seed, or manually supplied paper record."""

    record_id: str
    title: str
    authors: str = ""
    year: int | None = None
    doi: str = ""
    abstract: str = ""
    venue: str = ""
    url: str = ""
    source_db: str = ""
    paper_id: str | None = None
    local_path: str | None = None
    source: str = "search"
    provenance: str = ""
    screening_status: str = "unreviewed"
    screening_reason: str = ""
    screening_evidence: str = ""
    screening_task_evidence: str = ""
    screening_primary_task: str = ""
    screening_primary_contribution: str = ""
    screening_claim_form: str = ""
    screening_intervention_target: str = ""
    screening_operating_context: str = ""
    screening_generality_claim: str = ""
    screening_scope_relation: str = ""
    screening_scope_claim_basis: str = ""
    screening_scope_claim_evidence: str = ""
    screening_confidence: float = 0.0
    screening_reviewed: bool = False
    screening_relevance_tier: str = ""
    screening_contribution_role: str = ""
    screening_coverage_topics: str = ""
    screening_publication_evidence: str = ""
    screening_reference_value: str = ""

    @field_validator("record_id", "title")
    @classmethod
    def required_text(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)


class DownloadedPaper(StrictBaseModel):
    """PDF download or local-corpus resolution result."""

    record_id: str
    paper_id: str
    title: str
    success: bool
    method: str = ""
    file_path: str | None = None
    placeholder_path: str | None = None
    attempts: list[str] = Field(default_factory=list)


class ParsedPaper(StrictBaseModel):
    """Parsed PDF text ready for contribution extraction."""

    paper_id: str
    title: str
    year: int | None = None
    venue: str | None = None
    local_path: str
    abstract: str = ""
    paper_text: str
    sections: dict[str, str] = Field(default_factory=dict)
    references: list[str] = Field(default_factory=list)
    parse_engine: str
    parse_status: str = "success"

    @property
    def path(self) -> Path:
        return Path(self.local_path)


class EvidencePackSection(StrictBaseModel):
    """Selected section fragment used in an extraction evidence pack."""

    title: str
    characters: int
    score: float
    reason: str = ""


class PaperEvidencePack(StrictBaseModel):
    """Controlled LLM input built from parsed paper sections."""

    paper_id: str
    title: str
    text: str
    char_count: int
    source_char_count: int
    selected_sections: list[EvidencePackSection] = Field(default_factory=list)
    discarded_sections: list[str] = Field(default_factory=list)
    max_chars: int
