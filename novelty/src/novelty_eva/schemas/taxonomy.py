"""Schemas for a reusable paper-based novelty reference space.

The taxonomy stores semantic categories as internal tree nodes and concrete
historical contributions as leaves.  A contribution always owns one problem
leaf, one solution leaf, and an evidence-backed relation between them.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import Field, field_validator, model_validator

from novelty_eva.schemas.common import Evidence, EvidenceInstance, StrictBaseModel, ensure_not_empty
from novelty_eva.utils.time import utc_now


class TaxonomyTreeKind(str, Enum):
    """The two semantic trees maintained by a reference space."""

    PROBLEM = "problem"
    SOLUTION = "solution"


class TaxonomyNodeKind(str, Enum):
    """A node either classifies descendants or represents one paper side."""

    CATEGORY = "category"
    PAPER_LEAF = "paper_leaf"


class RelationType(str, Enum):
    """Scientific relation stated by a paper contribution."""

    SOLVES = "solves"
    MITIGATES = "mitigates"
    ENABLES = "enables"
    EXTENDS = "extends"
    EVALUATES = "evaluates"


class ValidationLevel(str, Enum):
    """Strength of validation presented for a contribution relation."""

    CLAIM_ONLY = "claim_only"
    EXPERIMENTAL = "experimental"
    BENCHMARK = "benchmark"
    REAL_WORLD = "real_world"


class ContributionScope(str, Enum):
    """Scientific role of a paper contribution pair."""

    PRIMARY = "primary"
    INDEPENDENT = "independent"


class TaxonomyNode(StrictBaseModel):
    """One category or paper-backed leaf in a taxonomy tree."""

    node_id: str
    tree: TaxonomyTreeKind
    node_kind: TaxonomyNodeKind
    label: str
    definition: str
    parent_id: str | None = None
    semantic_rank: int = 0
    splitting_dimension: str = ""
    inclusion_criteria: str = ""
    exclusion_criteria: str = ""
    paper_id: str | None = None
    contribution_id: str | None = None
    summary: str = ""
    evidence: list[Evidence] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("node_id", "label", "definition")
    @classmethod
    def required_text(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)

    @model_validator(mode="after")
    def validate_shape(self) -> "TaxonomyNode":
        if self.semantic_rank < 0:
            raise ValueError("semantic_rank must be non-negative")
        if self.node_kind == TaxonomyNodeKind.PAPER_LEAF:
            if not self.paper_id or not self.contribution_id:
                raise ValueError("paper_leaf requires paper_id and contribution_id")
            if not self.evidence:
                raise ValueError("paper_leaf requires evidence")
        elif self.paper_id or self.contribution_id:
            raise ValueError("category nodes cannot carry paper or contribution identifiers")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be earlier than created_at")
        return self


class TaxonomyTreeDocument(StrictBaseModel):
    """Persisted nodes for one semantic tree."""

    schema_version: str = "2.0"
    tree: TaxonomyTreeKind
    nodes: list[TaxonomyNode] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_node_tree(self) -> "TaxonomyTreeDocument":
        ids = [node.node_id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("taxonomy node ids must be unique")
        for node in self.nodes:
            if node.tree != self.tree:
                raise ValueError("taxonomy node tree must match document tree")
        return self


class ContributionEdge(StrictBaseModel):
    """Evidence-backed link from one problem leaf to one solution leaf."""

    edge_id: str
    paper_id: str
    contribution_id: str
    problem_leaf_id: str
    solution_leaf_id: str
    relation_type: RelationType = RelationType.SOLVES
    validation_level: ValidationLevel = ValidationLevel.CLAIM_ONLY
    evidence: list[EvidenceInstance] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("edge_id", "paper_id", "contribution_id", "problem_leaf_id", "solution_leaf_id")
    @classmethod
    def required_text(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)

    @model_validator(mode="after")
    def validate_relation_evidence(self) -> "ContributionEdge":
        if not self.evidence:
            raise ValueError("contribution edge requires direct evidence")
        if any(item.paper_id != self.paper_id for item in self.evidence):
            raise ValueError("contribution edge evidence must cite its source paper")
        if any(item.contribution_id != self.contribution_id for item in self.evidence):
            raise ValueError("contribution edge evidence must cite its contribution")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be earlier than created_at")
        return self


class ContributionEdgeDocument(StrictBaseModel):
    """Persisted cross-tree contribution relations."""

    schema_version: str = "2.0"
    edges: list[ContributionEdge] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ids(self) -> "ContributionEdgeDocument":
        ids = [edge.edge_id for edge in self.edges]
        if len(ids) != len(set(ids)):
            raise ValueError("contribution edge ids must be unique")
        return self


class TaxonomyLeafDraft(StrictBaseModel):
    """One extracted paper side before its taxonomy path is assigned."""

    label: str
    definition: str
    summary: str
    evidence: list[Evidence] = Field(default_factory=list)

    @field_validator("label", "definition", "summary")
    @classmethod
    def required_text(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)


class PaperContributionDraft(StrictBaseModel):
    """One problem-solution claim extracted from a historical paper."""

    contribution_id: str
    contribution_scope: ContributionScope = ContributionScope.PRIMARY
    centrality_rationale: str = ""
    problem: TaxonomyLeafDraft
    solution: TaxonomyLeafDraft
    relation_type: RelationType = RelationType.SOLVES
    validation_level: ValidationLevel = ValidationLevel.CLAIM_ONLY
    relation_evidence: list[EvidenceInstance] = Field(default_factory=list)

    @field_validator("contribution_id")
    @classmethod
    def contribution_id_required(cls, value: str) -> str:
        return ensure_not_empty(value, "contribution_id")

    @model_validator(mode="after")
    def validate_relation(self) -> "PaperContributionDraft":
        if not self.relation_evidence:
            raise ValueError("each contribution requires direct relation_evidence")
        if any(item.contribution_id != self.contribution_id for item in self.relation_evidence):
            raise ValueError("relation evidence must cite its contribution_id")
        return self


class PaperTaxonomyExtraction(StrictBaseModel):
    """Structured extraction result for one paper entering a reference space."""

    paper_id: str
    extraction_contract_version: str = "2.0"
    title: str
    year: int | None = None
    venue: str | None = None
    contributions: list[PaperContributionDraft] = Field(default_factory=list)
    needs_more_evidence: bool = False
    evidence_request: str = ""

    @field_validator("paper_id", "title")
    @classmethod
    def required_text(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)

    @model_validator(mode="after")
    def validate_contribution_coverage(self) -> "PaperTaxonomyExtraction":
        if not self.needs_more_evidence and not self.contributions:
            raise ValueError("a retained paper requires at least one contribution pair")
        ids = [item.contribution_id for item in self.contributions]
        if len(ids) != len(set(ids)):
            raise ValueError("contribution ids must be unique within a paper")
        if self.extraction_contract_version in {"3.0", "3.1"} and self.contributions:
            if len(self.contributions) > 3:
                raise ValueError("the central contribution contract permits at most three contribution pairs")
            primary_count = sum(item.contribution_scope == ContributionScope.PRIMARY for item in self.contributions)
            if primary_count != 1:
                raise ValueError("the central contribution contract requires exactly one primary contribution pair")
        if self.extraction_contract_version == "3.2" and self.contributions:
            if len(self.contributions) != 1:
                raise ValueError("the paper-leaf contract requires exactly one contribution pair")
            if self.contributions[0].contribution_scope != ContributionScope.PRIMARY:
                raise ValueError("the paper-leaf contract requires one primary contribution pair")
        return self


class TaxonomySplitCategory(StrictBaseModel):
    """One child category proposed for an internal taxonomy node."""

    label: str
    definition: str
    inclusion_criteria: str
    exclusion_criteria: str = ""

    @field_validator("label", "definition", "inclusion_criteria")
    @classmethod
    def required_text(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)


class TaxonomyRevisionStrategy(str, Enum):
    """Least-disruptive repair selected after a classification failure."""

    INITIAL = "initial"
    ADD_CATEGORY = "add_category"
    MODIFY_DEFINITION = "modify_definition"
    CHANGE_DIMENSION = "change_dimension"


_TAXONOMY_REVISION_STRATEGY_ALIASES = {
    "add_new_category": TaxonomyRevisionStrategy.ADD_CATEGORY,
    "add_missing_category": TaxonomyRevisionStrategy.ADD_CATEGORY,
    "revise_category_boundaries": TaxonomyRevisionStrategy.MODIFY_DEFINITION,
    "revise_categories": TaxonomyRevisionStrategy.MODIFY_DEFINITION,
    "revise_dimension": TaxonomyRevisionStrategy.CHANGE_DIMENSION,
    "replace_dimension": TaxonomyRevisionStrategy.CHANGE_DIMENSION,
    "replace_invalid_dimension": TaxonomyRevisionStrategy.CHANGE_DIMENSION,
}


class TaxonomySplitDesign(StrictBaseModel):
    """A model-designed split for one tree node."""

    should_split: bool
    splitting_dimension: str = ""
    rationale: str = ""
    revision_strategy: TaxonomyRevisionStrategy = TaxonomyRevisionStrategy.INITIAL
    categories: list[TaxonomySplitCategory] = Field(default_factory=list, max_length=8)

    @field_validator("revision_strategy", mode="before")
    @classmethod
    def normalize_revision_strategy(cls, value: object) -> object:
        """Map stable semantic aliases from model output to the public contract."""
        if not isinstance(value, str):
            return value
        normalized = "_".join(value.strip().casefold().replace("-", " ").split())
        return _TAXONOMY_REVISION_STRATEGY_ALIASES.get(normalized, normalized)

    @model_validator(mode="after")
    def validate_split(self) -> "TaxonomySplitDesign":
        if self.should_split:
            if not self.splitting_dimension or len(self.categories) < 2:
                raise ValueError("a split requires one dimension and at least two categories")
            labels = [item.label.casefold() for item in self.categories]
            if len(labels) != len(set(labels)):
                raise ValueError("split categories must have distinct labels")
        return self


class TaxonomyCategoryExtension(StrictBaseModel):
    """New sibling categories induced within one established taxonomy layer."""

    should_extend: bool
    splitting_dimension: str = ""
    rationale: str = ""
    categories: list[TaxonomySplitCategory] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_extension(self) -> "TaxonomyCategoryExtension":
        if self.should_extend:
            if not self.splitting_dimension or not self.categories:
                raise ValueError("a category extension requires one dimension and at least one category")
            labels = [item.label.casefold() for item in self.categories]
            if len(labels) != len(set(labels)):
                raise ValueError("extension categories must have distinct labels")
        return self


class TaxonomyAssignment(StrictBaseModel):
    """A batch classification result for one extracted paper side."""

    item_id: str
    category_id: str | None = None
    category_label: str | None = None
    confidence: float = 0.0
    rationale: str = ""


class TaxonomyAssignmentDocument(StrictBaseModel):
    """Batch assignment output from the classifier model."""

    assignments: list[TaxonomyAssignment] = Field(default_factory=list)


class TaxonomyRerouteAudit(StrictBaseModel):
    """Independent validation of one proposed cross-branch leaf placement."""

    item_id: str
    approved: bool
    reason: str = ""

    @field_validator("item_id")
    @classmethod
    def item_id_required(cls, value: str) -> str:
        return ensure_not_empty(value, "item_id")


class TaxonomyRerouteAuditDocument(StrictBaseModel):
    """Auditor result for a batch of cross-branch rerouting decisions."""

    decisions: list[TaxonomyRerouteAudit] = Field(default_factory=list)


class TaxonomyScopeDisposition(str, Enum):
    """Disposition after an unresolved contribution is reconsidered against scope."""

    EXCLUDE_CONTRIBUTION = "exclude_contribution"
    RETAIN_REVIEW = "retain_review"


class TaxonomyScopeReconciliation(StrictBaseModel):
    """Scope decision for one contribution pair left unresolved after rerouting."""

    paper_id: str
    contribution_id: str
    disposition: TaxonomyScopeDisposition
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""

    @field_validator("paper_id", "contribution_id")
    @classmethod
    def reconciliation_id_required(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)


class TaxonomyScopeReconciliationDocument(StrictBaseModel):
    """Scope decisions for unresolved contribution pairs."""

    decisions: list[TaxonomyScopeReconciliation] = Field(default_factory=list)


class TaxonomyAuditAction(str, Enum):
    """One mutually exclusive remediation scope for a layer audit."""

    APPROVE = "approve"
    REASSIGN_ITEMS = "reassign_items"
    REVISE_CATEGORIES = "revise_categories"
    REVISE_DIMENSION = "revise_dimension"
    STOP_SPLIT = "stop_split"


class TaxonomyReassignment(StrictBaseModel):
    """An auditor-directed correction for one sampled contribution."""

    item_id: str
    category_id: str
    rationale: str = ""

    @model_validator(mode="before")
    @classmethod
    def normalize_target_category_alias(cls, value):
        """Accept the common directional audit form while retaining one stored target field."""
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        if not normalized.get("category_id") and normalized.get("to_category_id"):
            normalized["category_id"] = normalized["to_category_id"]
        normalized.pop("from_category_id", None)
        normalized.pop("to_category_id", None)
        return normalized

    @field_validator("item_id", "category_id")
    @classmethod
    def required_text(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)


class TaxonomyLayerAudit(StrictBaseModel):
    """Independent semantic audit of one proposed taxonomy partition."""

    approved: bool
    action: TaxonomyAuditAction | None = None
    category_ids_needing_revision: list[str] = Field(default_factory=list)
    item_ids_needing_reassignment: list[str] = Field(default_factory=list)
    item_reassignments: list[TaxonomyReassignment] = Field(default_factory=list)
    reason: str = ""

    @model_validator(mode="after")
    def validate_remediation_scope(self) -> "TaxonomyLayerAudit":
        category_ids = bool(self.category_ids_needing_revision)
        item_ids = bool(self.item_ids_needing_reassignment)
        reassignment_ids = [item.item_id for item in self.item_reassignments]
        if len(reassignment_ids) != len(set(reassignment_ids)):
            raise ValueError("audit reassignment items must be unique")
        if reassignment_ids and set(reassignment_ids) != set(self.item_ids_needing_reassignment):
            raise ValueError("audit reassignment targets must match requested item ids")
        if self.approved:
            if self.action not in {None, TaxonomyAuditAction.APPROVE} or category_ids or item_ids or reassignment_ids:
                raise ValueError("an approved audit cannot request remediation")
            self.action = TaxonomyAuditAction.APPROVE
            return self
        if self.action is None:
            if item_ids and not category_ids:
                self.action = TaxonomyAuditAction.REASSIGN_ITEMS
            elif category_ids and not item_ids:
                self.action = TaxonomyAuditAction.REVISE_CATEGORIES
            elif not category_ids and not item_ids:
                self.action = TaxonomyAuditAction.REVISE_DIMENSION
            else:
                raise ValueError("a rejected audit must select one remediation scope")
        expected = {
            TaxonomyAuditAction.REASSIGN_ITEMS: (False, True),
            TaxonomyAuditAction.REVISE_CATEGORIES: (True, False),
            TaxonomyAuditAction.REVISE_DIMENSION: (False, False),
            TaxonomyAuditAction.STOP_SPLIT: (False, False),
        }
        if self.action not in expected:
            raise ValueError("a rejected audit requires a remediation action")
        if (category_ids, item_ids) != expected[self.action]:
            raise ValueError("audit remediation fields conflict with its action")
        return self


class TaxonomyPendingBranch(StrictBaseModel):
    """Durable work state for one unfinished taxonomy branch.

    This is intentionally separate from taxonomy nodes: it records only the
    transient routing work needed to resume an interrupted construction.
    """

    tree: TaxonomyTreeKind
    node_id: str
    item_ids: list[str] = Field(default_factory=list)
    stage: str = "expand"
    design: TaxonomySplitDesign | None = None
    assignments: dict[str, str] = Field(default_factory=dict)
    review_item_ids: list[str] = Field(default_factory=list)
    history: list[dict[str, object]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_pending_branch(self) -> "TaxonomyPendingBranch":
        if not self.node_id:
            raise ValueError("pending taxonomy branch requires a node_id")
        if not self.item_ids:
            raise ValueError("pending taxonomy branch requires item_ids")
        if len(self.item_ids) != len(set(self.item_ids)):
            raise ValueError("pending taxonomy branch item_ids must be unique")
        if self.stage not in {"expand", "classification", "audit", "existing_route_audit"}:
            raise ValueError("pending taxonomy branch stage is invalid")
        item_ids = set(self.item_ids)
        if not set(self.assignments).issubset(item_ids):
            raise ValueError("pending taxonomy assignments must belong to the branch")
        if not set(self.review_item_ids).issubset(item_ids):
            raise ValueError("pending taxonomy review items must belong to the branch")
        if self.stage in {"classification", "audit"} and self.design is None:
            raise ValueError(f"pending taxonomy {self.stage} requires its split design")
        return self


class TaxonomyBuildState(StrictBaseModel):
    """Transient durable state for a resumable taxonomy construction."""

    schema_version: str = "1.0"
    pending_branches: list[TaxonomyPendingBranch] = Field(default_factory=list)
    reconciliation: "TaxonomyReconciliationState" = Field(default_factory=lambda: TaxonomyReconciliationState())

    @model_validator(mode="after")
    def validate_pending_branches(self) -> "TaxonomyBuildState":
        keys = [(item.tree, item.node_id) for item in self.pending_branches]
        if len(keys) != len(set(keys)):
            raise ValueError("taxonomy build state cannot duplicate a pending branch")
        return self


class TaxonomyReconciliationPhase(str, Enum):
    """Ordered durable phases for post-construction taxonomy reconciliation."""

    NEIGHBOUR_ROUTING = "neighbour_routing"
    LOCAL_RESOLUTION = "local_resolution"
    ANCESTOR_EXTENSION = "ancestor_extension"
    POST_EXTENSION_ROUTING = "post_extension_routing"
    SCOPE_REVALIDATION = "scope_revalidation"
    COMPLETE = "complete"


class TaxonomyContributionReference(StrictBaseModel):
    """One complete paper contribution identified across both taxonomy trees."""

    paper_id: str
    contribution_id: str

    @field_validator("paper_id", "contribution_id")
    @classmethod
    def required_reference_text(cls, value: str, info) -> str:
        return ensure_not_empty(value, info.field_name)


class TaxonomyReconciliationState(StrictBaseModel):
    """Durable post-construction progress and decisions for one taxonomy selection."""

    schema_version: str = "1.0"
    phase: TaxonomyReconciliationPhase = TaxonomyReconciliationPhase.NEIGHBOUR_ROUTING
    initial_review_leaf_count: int = Field(default=0, ge=0)
    initial_rerouted_leaf_count: int = Field(default=0, ge=0)
    locally_expanded_leaf_count: int = Field(default=0, ge=0)
    terminally_placed_leaf_count: int = Field(default=0, ge=0)
    sibling_extended_leaf_count: int = Field(default=0, ge=0)
    post_extension_rerouted_leaf_count: int = Field(default=0, ge=0)
    completed_queue_ids: list[str] = Field(default_factory=list)
    completed_ancestor_ids: list[str] = Field(default_factory=list)
    scope_exclusions: list[TaxonomyContributionReference] = Field(default_factory=list)
    scope_decisions: list[dict[str, object]] = Field(default_factory=list)
    diagnostics: list[dict[str, object]] = Field(default_factory=list)
    expansion_decisions: list[dict[str, object]] = Field(default_factory=list)
    reroute_decisions: list[dict[str, object]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_reconciliation_state(self) -> "TaxonomyReconciliationState":
        if len(self.completed_queue_ids) != len(set(self.completed_queue_ids)):
            raise ValueError("reconciliation state cannot duplicate completed review queues")
        if len(self.completed_ancestor_ids) != len(set(self.completed_ancestor_ids)):
            raise ValueError("reconciliation state cannot duplicate completed ancestors")
        references = [(item.paper_id, item.contribution_id) for item in self.scope_exclusions]
        if len(references) != len(set(references)):
            raise ValueError("reconciliation state cannot duplicate scope exclusions")
        return self


class TaxonomyAuditLedgerDocument(StrictBaseModel):
    """Durable, append-only evidence that semantic taxonomy audits occurred.

    Branch checkpoints describe unfinished work.  Audit findings have a
    different lifetime: they remain relevant after a branch has completed and
    after a later process resumes the same space.  Keeping them in their own
    document prevents a resumed report from silently losing its audit basis.
    """

    schema_version: str = "1.0"
    records: list[dict[str, object]] = Field(default_factory=list)


class TaxonomyTerminalPlacementAudit(StrictBaseModel):
    """Validate that a contribution can remain at a parent when child splitting stops."""

    approved: bool
    item_ids_needing_review: list[str] = Field(default_factory=list)
    reason: str = ""

    @model_validator(mode="after")
    def validate_terminal_placement(self) -> "TaxonomyTerminalPlacementAudit":
        item_ids = self.item_ids_needing_review
        if len(item_ids) != len(set(item_ids)):
            raise ValueError("terminal placement review items must be unique")
        if self.approved and item_ids:
            raise ValueError("an approved terminal placement cannot request review")
        if not self.approved and not item_ids:
            raise ValueError("a rejected terminal placement must identify sampled review items")
        return self


class TaxonomyRankAssignment(StrictBaseModel):
    """One post-construction semantic-rank assignment for a category node."""

    node_id: str
    semantic_rank: int = Field(ge=1)
    rationale: str = ""


class TaxonomyAlignmentDocument(StrictBaseModel):
    """Alignment result over the splitting dimensions of one completed tree."""

    assignments: list[TaxonomyRankAssignment] = Field(default_factory=list)


class TaxonomyIdeaCard(StrictBaseModel):
    """Problem and solution statements extracted from a tested research idea."""

    problem: TaxonomyLeafDraft
    solution: TaxonomyLeafDraft


class TaxonomyMatchVerdict(str, Enum):
    """Overall novelty relation after problem, solution, and edge matching."""

    DUPLICATE = "duplicate"
    HIGHLY_SIMILAR = "highly_similar"
    RELATED = "related"
    NOVEL = "novel"
    NOVEL_COMBINATION = "novel_combination"


class TaxonomyNoveltyType(str, Enum):
    """Scientific novelty category derived from node and relation evidence."""

    EXISTING_HISTORICAL_CONTRIBUTION = "existing_historical_contribution"
    HIGHLY_SIMILAR_HISTORICAL_CONTRIBUTION = "highly_similar_historical_contribution"
    ANALOGOUS_HISTORICAL_CONTRIBUTION = "analogous_historical_contribution"
    NEW_COMBINATION_OF_HISTORICAL_COMPONENTS = "new_combination_of_historical_components"
    PARTIAL_HISTORICAL_OVERLAP = "partial_historical_overlap"
    NO_HISTORICAL_ANCHOR = "no_historical_anchor"
    RELATION_UNRESOLVED = "relation_unresolved"


class TaxonomyNoveltyStatus(str, Enum):
    """Novelty conclusion conveyed to users independently of legacy verdicts."""

    NOT_NOVEL = "not_novel"
    LIMITED_NOVELTY = "limited_novelty"
    RELATIONAL_NOVELTY = "relational_novelty"
    PARTIAL_NOVELTY = "partial_novelty"
    NOVEL = "novel"
    UNDETERMINED = "undetermined"


class TaxonomyNoveltyLocation(str, Enum):
    """Contribution dimension where novelty is located or remains unresolved."""

    NONE = "none"
    CONTRIBUTION_REFINEMENT = "contribution_refinement"
    RELATION_VARIATION = "relation_variation"
    PROBLEM = "problem"
    SOLUTION = "solution"
    PROBLEM_SOLUTION_RELATION = "problem_solution_relation"
    RELATION = "relation"


class TaxonomyEvidenceCompleteness(str, Enum):
    """Completeness of the evidence pattern supporting a novelty conclusion."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    SPACE_COVERAGE = "space_coverage"
    RELATION_UNRESOLVED = "relation_unresolved"


class TaxonomyNoveltyAssessment(StrictBaseModel):
    """Stable, multidimensional novelty conclusion for a matched contribution."""

    novelty_type: TaxonomyNoveltyType
    novelty_status: TaxonomyNoveltyStatus
    novelty_location: TaxonomyNoveltyLocation
    evidence_completeness: TaxonomyEvidenceCompleteness
    legacy_verdict: TaxonomyMatchVerdict


class TaxonomyNodeMatchVerdict(str, Enum):
    """Semantic relation between one idea side and one taxonomy leaf."""

    MATCHED = "matched"
    SIMILAR = "similar"
    UNMATCHED = "unmatched"


class TaxonomyNodeMatch(StrictBaseModel):
    """Model judgement for the problem tree or solution tree."""

    verdict: TaxonomyNodeMatchVerdict
    leaf_id: str | None = None
    reason: str = ""

    @model_validator(mode="after")
    def validate_leaf_selection(self) -> "TaxonomyNodeMatch":
        has_match = self.verdict in {TaxonomyNodeMatchVerdict.MATCHED, TaxonomyNodeMatchVerdict.SIMILAR}
        if has_match and not self.leaf_id:
            raise ValueError("matched and similar node decisions require a leaf_id")
        if self.verdict == TaxonomyNodeMatchVerdict.UNMATCHED and self.leaf_id:
            raise ValueError("unmatched node decisions cannot select a leaf_id")
        return self


class TaxonomyRelationshipMatchVerdict(str, Enum):
    """Stored contribution-edge relation between selected problem and solution leaves."""

    EXISTING_RELATION = "existing_relation"
    ANALOGOUS_RELATION = "analogous_relation"
    NOVEL_COMBINATION = "novel_combination"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class TaxonomyRelationAssessmentVerdict(str, Enum):
    """Semantic status of an input contribution against one archived edge."""

    SAME_HISTORICAL_CONTRIBUTION = "same_historical_contribution"
    ANALOGOUS_HISTORICAL_CONTRIBUTION = "analogous_historical_contribution"
    NOVEL_COMBINATION = "novel_combination"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class TaxonomyContributionDimension(str, Enum):
    """Central dimensions used to verify a historical contribution relation."""

    RESEARCH_OBJECT = "research_object"
    RESEARCH_PROBLEM = "research_problem"
    TECHNICAL_MECHANISM = "technical_mechanism"
    CONTRIBUTION_CLAIM = "contribution_claim"


class TaxonomyRelationAssessment(StrictBaseModel):
    """Independent semantic verification of a candidate contribution edge."""

    verdict: TaxonomyRelationAssessmentVerdict
    edge_id: str | None = None
    aligned_dimensions: list[TaxonomyContributionDimension] = Field(default_factory=list)
    shared_core_aspects: list[str] = Field(default_factory=list)
    essential_differences: list[str] = Field(default_factory=list)
    reason: str = ""

    @model_validator(mode="after")
    def validate_semantic_relation(self) -> "TaxonomyRelationAssessment":
        edge_required = {
            TaxonomyRelationAssessmentVerdict.SAME_HISTORICAL_CONTRIBUTION,
            TaxonomyRelationAssessmentVerdict.ANALOGOUS_HISTORICAL_CONTRIBUTION,
        }
        if self.verdict in edge_required and not self.edge_id:
            raise ValueError("a historical relation assessment requires an edge_id")
        if self.verdict not in edge_required and self.edge_id:
            raise ValueError("only historical relation assessments can select an edge_id")
        if self.verdict == TaxonomyRelationAssessmentVerdict.SAME_HISTORICAL_CONTRIBUTION:
            required = set(TaxonomyContributionDimension)
            if set(self.aligned_dimensions) != required:
                raise ValueError("same_historical_contribution requires all central dimensions to align")
            if not self.shared_core_aspects:
                raise ValueError("same_historical_contribution requires shared core aspects")
            if self.essential_differences:
                raise ValueError("same_historical_contribution cannot contain essential differences")
        if self.verdict == TaxonomyRelationAssessmentVerdict.ANALOGOUS_HISTORICAL_CONTRIBUTION:
            if not self.shared_core_aspects or not self.essential_differences:
                raise ValueError("analogous_historical_contribution requires shared aspects and essential differences")
        return self


class TaxonomyRelationshipMatch(StrictBaseModel):
    """Final contribution relation after independent semantic verification."""

    verdict: TaxonomyRelationshipMatchVerdict
    edge_id: str | None = None
    aligned_dimensions: list[TaxonomyContributionDimension] = Field(default_factory=list)
    shared_core_aspects: list[str] = Field(default_factory=list)
    essential_differences: list[str] = Field(default_factory=list)
    reason: str = ""

    @model_validator(mode="after")
    def validate_edge_selection(self) -> "TaxonomyRelationshipMatch":
        edge_required = {
            TaxonomyRelationshipMatchVerdict.EXISTING_RELATION,
            TaxonomyRelationshipMatchVerdict.ANALOGOUS_RELATION,
        }
        if self.verdict in edge_required and not self.edge_id:
            raise ValueError("historical relation verdicts require an edge_id")
        if self.verdict not in edge_required and self.edge_id:
            raise ValueError("only historical relation verdicts can select an edge_id")
        return self


class TaxonomyMatchDecision(StrictBaseModel):
    """Model assessment over independently retrieved nodes and contribution edges.

    ``relationship_edge_id`` is a candidate edge proposed while selecting node
    matches. A separate relation-verification stage determines whether it
    represents the same historical contribution.
    """

    problem_match: TaxonomyNodeMatch
    solution_match: TaxonomyNodeMatch
    relationship_edge_id: str | None = None
    confidence: float = 0.0
    reason: str = ""
    shared_aspects: list[str] = Field(default_factory=list)
    differentiating_aspects: list[str] = Field(default_factory=list)
