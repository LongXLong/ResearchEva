"""Versioned data contracts for system-function and workflow fidelity."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


# These roles may supply evidence only after their file contents are read.
# Classification metadata alone never establishes the claimed behavior.
REVIEW_MATERIAL_ROLES = frozenset({
    "source", "source_file", "entry_candidate", "configuration", "documentation",
})


ComponentStatus = Literal[
    "implemented",
    "partially_implemented",
    "placeholder",
    "not_found_in_scope",
    "insufficient_evidence",
    "external",
]
FlowStatus = Literal[
    "consistent",
    "partially_connected",
    "inconsistent",
    "not_found_in_scope",
    "insufficient_evidence",
]
SemanticStatus = Literal[
    "consistent", "inconsistent", "insufficient_evidence", "not_reviewed",
]
SEMANTIC_STATUSES = ("consistent", "inconsistent", "insufficient_evidence", "not_reviewed")
BehaviorCheckStatus = Literal[
    "supported", "contradicted", "insufficient_evidence", "not_reviewed",
]
BEHAVIOR_CHECK_STATUSES = ("supported", "contradicted", "insufficient_evidence", "not_reviewed")
BehaviorScope = Literal["in_scope", "needs_review", "excluded"]
BEHAVIOR_SCOPE_DECISIONS = ("in_scope", "needs_review", "excluded")
BEHAVIOR_REQUIREMENT_FIELDS = ("main_behavior", "outputs", "required_conditions")
EvidenceKind = Literal[
    "paper_quote",
    "source_definition",
    "call_site",
    "read_write_site",
    "configuration",
    "test_fixture",
    "execution_observation",
    "repository_fact",
]
ExecutionStatus = Literal[
    "not_scheduled",
    "in_progress",
    "completed",
    "budget_limited",
    "failed",
]
TaskExecutionStatus = Literal[
    "pending", "in_progress", "completed", "failed", "budget_limited", "not_scheduled", "unknown",
]
TaskObligation = Literal["required", "conditional", "optional", "excluded", "disabled"]

#: Who promises the capability: the paper's own system, related work it cites,
#: a third-party system the paper studies (a browser, a commercial app), or a
#: commitment the quotes do not settle.
COMMITMENT_SUBJECTS = ("current_system", "related_work", "studied_system", "unclear")
#: How the capability is carried out: the repository's own code (calling a
#: dependency included), a purely manual process, or a mix of both.
EXECUTION_MODES = ("repository_code", "dependency_call", "manual", "hybrid", "unclear")
#: Whether the repository's code review should answer the candidate at all.
#: "not_applicable" excludes it from grouping, scheduling, and verdicts, and
#: requires a recorded basis, so an exclusion never happens silently. An
#: unsettled responsibility stays "needs_review" instead of being dropped.
CODE_REVIEW_APPLICABILITIES = ("applicable", "not_applicable", "needs_review")
#: One block commitment's judged state. "not_reviewed" is written by the
#: program when a review returned no judgment for an offered commitment.
COMMITMENT_STATUSES = (
    "implemented", "partially_implemented", "not_found", "insufficient_evidence",
    "not_reviewed",
)


@dataclass
class StageTaskAttempt:
    """One logical execution attempt; HTTP retries remain in the request ledger."""

    attempt_id: str
    execution_status: TaskExecutionStatus
    phase: str = "initial"
    round_index: int = 0
    reason_code: str = ""
    request_ids: list[str] = field(default_factory=list)
    source_packet_ids: list[str] = field(default_factory=list)


@dataclass
class StageTaskResult:
    """Planned work and its effective outcome, independent of semantic verdicts."""

    task_id: str
    stage: str
    subject_type: str
    subject_id: str
    requirement_refs: list[str] = field(default_factory=list)
    obligation: TaskObligation = "required"
    #: A conditional task becomes mandatory only once it is actually invoked.
    #: Defaulting this to True made every planned supplement mandatory the
    #: moment it was created, so a corroboration round that never got to run
    #: still counted as unfinished required work and held the whole run at
    #: run_complete = false.
    activated: bool = False
    scope_decision: BehaviorScope = "in_scope"
    reason_code: str = ""
    execution_status: TaskExecutionStatus = "pending"
    depends_on: list[str] = field(default_factory=list)
    attempts: list[StageTaskAttempt] = field(default_factory=list)
    effective_attempt_id: str = ""
    coverage: dict[str, Any] = field(default_factory=dict)
    followup_required: bool = False
    followup_kind: str = ""

    @property
    def mandatory(self) -> bool:
        return self.obligation == "required" or self.obligation == "conditional" and self.activated


RelationKind = Literal[
    "calls",
    "produces",
    "consumes",
    "precedes",
    "branches_to",
    "loops_to",
    "parallel_with",
    "reads",
    "writes",
    "routes_to",
    "depends_on",
]


@dataclass
class SystemEvidence:
    """A source-backed fact with an explicit claim and evidence kind."""

    evidence_id: str
    kind: EvidenceKind
    locator: str
    claim: str
    source_hash: str = ""
    directly_observed: bool = False
    span_id: str = ""
    quote: str = ""


@dataclass
class PaperFunction:
    """A paper-described system capability, independent of code naming."""

    function_id: str
    name: str
    purpose: str
    inputs: list[str] = field(default_factory=list)
    main_behavior: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    required_conditions: list[str] = field(default_factory=list)
    boundary: str = ""
    #: When the function executes: evaluation_runtime,
    #: offline_preparation, or experimental_review.
    phase: str = ""
    #: Who carries it out: system, human, or external model.
    executor: str = ""
    #: Whether the stated phase/executor was settled by the quotes: "stated" or
    #: "review" (pending verification). A review-marked item keeps what it stated, but the run
    #: says the quotes did not settle it.
    boundary_status: str = "stated"
    #: Which flow the function belongs to: "core" covers both the offline
    #: benchmark construction and the runtime evaluation the paper describes;
    #: "experimental" marks research experiments such as a robustness re-check;
    #: "uncertain" marks candidates the quotes do not settle. Separate from
    #: `required`, which says whether the function is required at all.
    scope_status: str = "core"
    evidence_ids: list[str] = field(default_factory=list)
    parent_id: str = ""
    required: bool = True
    #: Who promises it (one of COMMITMENT_SUBJECTS), "" when unrecorded.
    commitment_subject: str = ""
    #: How it is carried out (one of EXECUTION_MODES), "" when unrecorded.
    execution_mode: str = ""
    #: Code-review applicability (one of CODE_REVIEW_APPLICABILITIES), "" when
    #: no decision was recorded. Independent of phase/executor: calling an
    #: external dependency is a normal way to implement a capability.
    code_review_applicability: str = ""
    #: The recorded basis of a not_applicable or needs_review decision.
    applicability_basis: str = ""
    applicability_evidence_ids: list[str] = field(default_factory=list)
    # "anchored" asserts source location only, never semantic entailment.
    evidence_status: str = "anchored"
    unavailable_evidence_ids: list[str] = field(default_factory=list)
    context_evidence_ids: list[str] = field(default_factory=list)


@dataclass
class PaperProcessRelation:
    """A relation the paper requires between system functions."""

    relation_id: str
    source_function_id: str
    target_function_id: str
    kind: RelationKind
    data_object: str = ""
    condition: str = ""
    required: bool = True
    evidence_ids: list[str] = field(default_factory=list)


@dataclass
class PaperFlow:
    """An entry-triggered workflow and the functional relationships it needs."""

    flow_id: str
    name: str
    trigger: str = ""
    function_ids: list[str] = field(default_factory=list)
    relation_ids: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    optional_paths: list[str] = field(default_factory=list)


@dataclass
class SystemDescription:
    """Compact system-level interpretation of paper sections and figures."""

    schema_version: str = "1.0"
    system_name: str = ""
    objective: str = ""
    paper_locator: str = ""
    functions: list[PaperFunction] = field(default_factory=list)
    relations: list[PaperProcessRelation] = field(default_factory=list)
    flows: list[PaperFlow] = field(default_factory=list)
    evidence: list[SystemEvidence] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    pending_functions: list[PaperFunction] = field(default_factory=list)
    extraction_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    grounding_audit: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CodeComponent:
    """A real repository component found by scanning or targeted retrieval."""

    component_id: str
    path: str
    symbol: str = ""
    kind: str = "file"
    start_line: int = 0
    end_line: int = 0
    signature: str = ""
    summary: str = ""
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)
    writes: list[str] = field(default_factory=list)
    #: Decorator expressions as the scanner read them (route paths included).
    #: They name a capability where the symbol does not, so candidate ranking
    #: matches against them too.
    decorators: list[str] = field(default_factory=list)
    is_entry_candidate: bool = False
    is_placeholder: bool = False
    evidence_ids: list[str] = field(default_factory=list)
    source_role: str = "source"
    #: Non-empty when the symbol lives in in-repo code the project does not
    #: own (third-party directory name, or the root of an angle-bracket
    #: library tree such as a vendored Eigen). Such symbols stay searchable
    #: but rank below project code, and a review may not count behavior found
    #: only there as the repository's own implementation.
    vendored_root: str = ""
    control_flow: list[dict[str, Any]] = field(default_factory=list)
    structural_signals: list[str] = field(default_factory=list)
    symbol_id: str = ""
    owner: str = ""
    language: str = ""


@dataclass
class CodeProcessRelation:
    """A statically inferred or dynamically observed code connection."""

    relation_id: str
    source_component_id: str
    target_component_id: str
    kind: RelationKind
    evidence_ids: list[str] = field(default_factory=list)
    resolution: str = "static_candidate"
    callsite_id: str = ""
    callsite_line: int = 0
    callsite_column: int = 0
    edge_kind: str = "direct_call"


@dataclass
class RepositoryIndex:
    """Lightweight code map. Source text is loaded only for selected evidence."""

    schema_version: str = "1.0"
    root: str = ""
    repository_hash: str = ""
    files: list[str] = field(default_factory=list)
    file_roles: dict[str, str] = field(default_factory=dict)
    import_references: list[dict[str, Any]] = field(default_factory=list)
    artifact_references: list[dict[str, Any]] = field(default_factory=list)
    entry_component_ids: list[str] = field(default_factory=list)
    components: list[CodeComponent] = field(default_factory=list)
    relations: list[CodeProcessRelation] = field(default_factory=list)
    evidence: list[SystemEvidence] = field(default_factory=list)
    scan_limits: list[str] = field(default_factory=list)
    unresolved_calls: list[dict[str, str]] = field(default_factory=list)
    #: Per-file read/parse coverage, used to distinguish scan truncation from
    #: an unsuccessful search and to resume targeted re-indexing.
    file_scan_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    analysis_version: str = ""
    analysis_files: dict[str, dict[str, Any]] = field(default_factory=dict)
    analysis_calls: list[dict[str, Any]] = field(default_factory=list)
    analysis_coverage: dict[str, Any] = field(default_factory=dict)
    entry_points: list[dict[str, Any]] = field(default_factory=list)
    analysis_component_limit: int = 100000


@dataclass
class BehaviorRequirement:
    """One existing paper-IR clause, with its context and paper references.

    References are stable within the final merged IR of a run, not across
    fresh extractions. Paper references supply grounding for semantic review;
    their presence does not prove that a quote entails this particular clause.
    """

    requirement_ref: str
    function_id: str
    field_name: str
    ordinal: int
    expected_behavior: str
    paper_evidence_ids: list[str] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    context_conditions: list[str] = field(default_factory=list)
    scope_decision: BehaviorScope = "needs_review"
    scope_reason: str = ""
    phase: str = ""
    executor: str = ""
    boundary_status: str = "stated"
    scope_status: str = "core"
    #: Preserve the extraction's flag; optional activation is not permission
    #: to omit a capability the paper promises the system makes available.
    required: bool = True


@dataclass
class BehaviorCodeReference:
    """A paired component/evidence citation from one offered source row."""

    component_id: str
    evidence_id: str
    locator: str = ""
    source_hash: str = ""
    offered_line_ranges: list[list[int]] = field(default_factory=list)
    packet_sha256: str = ""


@dataclass
class BehaviorCheck:
    """A source-grounded semantic assessment, separate from existence."""

    requirement_ref: str
    status: BehaviorCheckStatus = "not_reviewed"
    observed_behavior: str = ""
    paper_evidence_ids: list[str] = field(default_factory=list)
    code_references: list[BehaviorCodeReference] = field(default_factory=list)
    reason: str = ""
    open_questions: list[str] = field(default_factory=list)
    proof_basis: str = "unspecified"
    counterexample: str = ""


@dataclass
class FunctionMapping:
    """Candidate or confirmed relation from a paper function to code."""

    function_id: str
    component_ids: list[str] = field(default_factory=list)
    status: ComponentStatus = "insufficient_evidence"
    evidence_ids: list[str] = field(default_factory=list)
    implemented_behaviors: list[str] = field(default_factory=list)
    missing_behaviors: list[str] = field(default_factory=list)
    rationale: str = ""
    execution_status: ExecutionStatus = "not_scheduled"
    integration_evidence_ids: list[str] = field(default_factory=list)
    external_behavior_verified: bool = False
    semantic_status: SemanticStatus = "not_reviewed"
    behavior_checks: list[BehaviorCheck] = field(default_factory=list)
    #: Local admission reason; model judgments never set this field.
    review_skip_reason: Literal["", "no_readable_source", "missing_paper_quote"] = ""


@dataclass
class FlowMapping:
    """Assessment of a paper workflow edge against the code graph."""

    relation_id: str
    code_relation_ids: list[str] = field(default_factory=list)
    status: FlowStatus = "insufficient_evidence"
    evidence_ids: list[str] = field(default_factory=list)
    missing_link: str = ""
    rationale: str = ""
    execution_status: ExecutionStatus = "not_scheduled"
    scope_decision: BehaviorScope = "needs_review"
    scope_reason_code: str = ""
    dependency_signature: str = ""
    review_skip_reason: Literal["", "no_readable_source", "missing_paper_quote"] = ""


@dataclass
class BlockCommitment:
    """One paper function reviewed for a corresponding definition and call.

    ``function_id`` binds newly projected items to their extracted function;
    legacy block commitments keep an empty ID and remain readable.
    """

    commitment_id: str
    statement: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    function_id: str = ""


@dataclass
class CommitmentJudgment:
    """One small function's presence, citations, and missing-definition/call effect.

    The block total is aggregated without erasing any individual finding.
    Historical major-commitment judgments keep the same serialization shape.
    """

    commitment_id: str
    status: str = "not_reviewed"
    code_references: list[dict[str, Any]] = field(default_factory=list)
    unresolved: str = ""
    gap_impact: str = ""
    #: Evidence for this commitment only. Validation records structural
    #: completeness, never an independent semantic approval of the source.
    execution_evidence: dict[str, Any] = field(default_factory=dict)
    core_gap_check_ids: list[str] = field(default_factory=list)
    evidence_contract_version: str = ""


COMMITMENT_EVIDENCE_CONTRACT_VERSION = "2026-10-10.function-presence.v1"
LEGACY_COMMITMENT_EVIDENCE_CONTRACT_VERSION = "2026-10-09.commitment-execution.v1"


@dataclass
class PaperBlock:
    """Group paper functions for review while retaining each function's verdict."""

    block_id: str
    name: str
    purpose: str = ""
    function_ids: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    commitments: list[BlockCommitment] = field(default_factory=list)


BlockStatus = str
#: Function presence requires a corresponding definition and call/registration;
#: a filename or keyword hit alone stays "insufficient_evidence".
BLOCK_STATUSES = (
    "implemented", "partially_implemented", "not_found", "insufficient_evidence",
)


@dataclass
class BlockMapping:
    """One block's code-verification verdict with its entry points."""

    block_id: str
    status: BlockStatus = "insufficient_evidence"
    entry_points: list[str] = field(default_factory=list)
    code_locations: list[str] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    #: Paper details the review did not examine or could not see in the supplied
    #: source. They do not lower the status: the status answers whether the
    #: block's main behavior is implemented, and these are recorded so the
    #: reader knows what remains unchecked. Behavioral detail is independent
    #: from a function's definition and call being found.
    unconfirmed_details: list[str] = field(default_factory=list)
    #: The main links the review could not establish, in its own words, when the
    #: verdict is insufficient_evidence. The corroboration round answers these
    #: one by one instead of re-searching the block's broad vocabulary; optional
    #: side details stay in ``unconfirmed_details``.
    unresolved: list[str] = field(default_factory=list)
    #: The substantial behaviors a partially_implemented or not_found verdict
    #: holds absent, in the review's own words. The pipeline searches the whole
    #: repository for them and reviews the block again with any source it
    #: surfaces before the verdict stands, because the first shortlist ranks by
    #: the paper's words and can miss an implementation whose names differ.
    missing_stages: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    rationale: str = ""
    execution_status: ExecutionStatus = "not_scheduled"
    #: Per-commitment judgments of the block's major commitments. The block
    #: status is aggregated from them; the list keeps every judgment (and the
    #: ones the review left unjudged) visible beside the total.
    commitment_judgments: list[CommitmentJudgment] = field(default_factory=list)
    #: Transport and scope record for a citation-only repair, when attempted.
    reference_repair: dict[str, Any] = field(default_factory=dict)
    #: The review-time settled status, retained when final V5 aggregation updates
    #: ``status``. It is not the authoritative final grade (see fidelity_score).
    #: For a block with commitments this follows the aggregate, so it is not the
    #: reply's own label: `aggregate_commitment_status` deliberately raises and
    #: lowers the block above and below what the model wrote, and two tests pin
    #: that ("raise the total above the model label"). For a block without
    #: commitments it does hold the reply's label, because nothing aggregates.
    #: Two readers want the raw label specifically and therefore read the
    #: block-level `model_label` in the review payload, not this field:
    #: the capability gate and the bounded gap-correction decision.
    model_status: str = ""
    #: The reply's own block label, before any aggregation or lowering. The two
    #: readers that must see what the model actually claimed -- the capability
    #: gate and the bounded gap-correction decision -- read this, because
    #: ``model_status`` follows the settled aggregate and therefore reports a
    #: different value for a block whose commitments were reconciled.
    model_label: str = ""
    validation_notes: list[str] = field(default_factory=list)
    #: Bounded function-definition and call evidence; legacy path evidence is readable.
    capability_check: dict[str, Any] = field(default_factory=dict)
    core_gap_checks: list[dict[str, Any]] = field(default_factory=list)
    semantic_status: SemanticStatus = "not_reviewed"
    evidence_contract_version: str = ""
    #: Final V5 aggregate and transparent per-commitment scores. Review-time
    #: model labels and CommitmentJudgment statuses remain unchanged.
    fidelity_score: dict[str, Any] = field(default_factory=dict)


@dataclass
class SemanticAuditRecord:
    """Independent judgments bound to one immutable review target."""

    audit_id: str
    run_id: str
    target_type: str
    target_id: str
    subject_signature: str
    reviewer_id: str
    method: Literal["human", "independent_model"]
    created_utc: str
    paper_entailment: str = "not_assessed"
    responsibility_binding: str = "not_assessed"
    counterexample_validity: str = "not_assessed"
    notes: str = ""
    counterexample_details: dict[str, str] = field(default_factory=dict)


@dataclass
class SystemFidelityResult:
    """Auditable output for a single paper-versus-system comparison."""

    schema_version: str = "1.4"
    paper_system: SystemDescription = field(default_factory=SystemDescription)
    repository: RepositoryIndex = field(default_factory=RepositoryIndex)
    blocks: list[PaperBlock] = field(default_factory=list)
    block_mappings: list[BlockMapping] = field(default_factory=list)
    #: Functions the assignment review reported as serving no block. They are
    #: kept as records rather than forced into a block, so block coverage does
    #: not have to pretend they belong somewhere.
    standalone_function_ids: list[str] = field(default_factory=list)
    function_mappings: list[FunctionMapping] = field(default_factory=list)
    flow_mappings: list[FlowMapping] = field(default_factory=list)
    #: Per-function retrieval shortlists: which code candidates each paper
    #: function retrieved. They are search results, not verdicts -- block mode
    #: keeps its verdicts in ``block_mappings`` -- and they are what makes one
    #: paper function traceable to the code the run looked at for it.
    function_candidates: list[FunctionMapping] = field(default_factory=list)
    scope_notes: list[str] = field(default_factory=list)
    run_metadata: dict[str, Any] = field(default_factory=dict)
    stage_statuses: dict[str, ExecutionStatus] = field(default_factory=dict)
    behavior_requirements: list[BehaviorRequirement] = field(default_factory=list)
    stage_tasks: list[StageTaskResult] = field(default_factory=list)
    execution_scope: dict[str, Any] = field(default_factory=dict)
    semantic_audits: list[SemanticAuditRecord] = field(default_factory=list)


@dataclass
class RetrievedCodeSource:
    """Exact source text loaded on demand for a candidate component."""

    component_id: str
    path: str
    symbol: str = ""
    start_line: int = 0
    end_line: int = 0
    text: str = ""
    source_hash: str = ""
    truncated: bool = False
    error: str = ""
    line_ranges: list[list[int]] = field(default_factory=list)
    focus_lines: list[int] = field(default_factory=list)
    review_priority: int = 3
    review_role: str = ""
    statement_ranges: list[list[int]] = field(default_factory=list)
    priority_lines: list[int] = field(default_factory=list)

    def evidence(self, evidence_id: str | None = None) -> SystemEvidence | None:
        if self.error or not self.text:
            return None
        evidence_id = evidence_id or "CS_" + hashlib.sha256(f"{self.component_id}\0{self.source_hash}".encode("utf-8")).hexdigest()[:16]
        return SystemEvidence(
            evidence_id=evidence_id,
            kind="source_definition",
            locator=f"{self.path}:{self.start_line}-{self.end_line}",
            claim=(
                "Exact source lines were read from the repository. "
                + ("The displayed window is truncated." if self.truncated else "The displayed callable lines are complete.")
            ),
            source_hash=self.source_hash,
            directly_observed=True,
            quote=self.text,
        )


def system_result_to_dict(result: SystemFidelityResult) -> dict[str, Any]:
    """Serialize the complete system-fidelity result to plain JSON values."""
    return asdict(result)


def system_result_from_dict(value: dict[str, Any]) -> SystemFidelityResult:
    """Deserialize the versioned result, preserving unknown future fields nowhere."""
    paper_raw = _mapping(value.get("paper_system"))
    repo_raw = _mapping(value.get("repository"))
    result = SystemFidelityResult(
        schema_version=_string(value.get("schema_version")) or "1.0",
        paper_system=SystemDescription(
            schema_version=_string(paper_raw.get("schema_version")) or "1.0",
            system_name=_string(paper_raw.get("system_name")),
            objective=_string(paper_raw.get("objective")),
            paper_locator=_string(paper_raw.get("paper_locator")),
            functions=[_from_dataclass(PaperFunction, item) for item in _mappings(paper_raw.get("functions"))],
            relations=[_from_dataclass(PaperProcessRelation, item) for item in _mappings(paper_raw.get("relations"))],
            flows=[_from_dataclass(PaperFlow, item) for item in _mappings(paper_raw.get("flows"))],
            evidence=[_from_dataclass(SystemEvidence, item) for item in _mappings(paper_raw.get("evidence"))],
            caveats=_strings(paper_raw.get("caveats")),
            pending_functions=[_from_dataclass(PaperFunction, item) for item in _mappings(paper_raw.get("pending_functions"))],
            extraction_diagnostics=[dict(item) for item in _mappings(paper_raw.get("extraction_diagnostics"))],
            grounding_audit=[dict(item) for item in _mappings(paper_raw.get("grounding_audit"))],
        ),
        repository=RepositoryIndex(
            schema_version=_string(repo_raw.get("schema_version")) or "1.0",
            root=_string(repo_raw.get("root")),
            repository_hash=_string(repo_raw.get("repository_hash")),
            files=_strings(repo_raw.get("files")),
            file_roles={str(key): str(role) for key, role in _mapping(repo_raw.get("file_roles")).items() if isinstance(role, str)},
            import_references=[dict(item) for item in _mappings(repo_raw.get("import_references"))],
            artifact_references=[dict(item) for item in _mappings(repo_raw.get("artifact_references"))],
            entry_component_ids=_strings(repo_raw.get("entry_component_ids")),
            analysis_version=_string(repo_raw.get("analysis_version")),
            analysis_files=dict(_mapping(repo_raw.get("analysis_files"))),
            analysis_calls=[dict(item) for item in _mappings(repo_raw.get("analysis_calls"))],
            analysis_coverage=dict(_mapping(repo_raw.get("analysis_coverage"))),
            entry_points=[dict(item) for item in _mappings(repo_raw.get("entry_points"))],
            analysis_component_limit=int(repo_raw.get("analysis_component_limit", 100000)),
            components=[_from_dataclass(CodeComponent, item) for item in _mappings(repo_raw.get("components"))],
            relations=[_from_dataclass(CodeProcessRelation, item) for item in _mappings(repo_raw.get("relations"))],
            evidence=[_from_dataclass(SystemEvidence, item) for item in _mappings(repo_raw.get("evidence"))],
            scan_limits=_strings(repo_raw.get("scan_limits")),
            unresolved_calls=[dict(item) for item in _mappings(repo_raw.get("unresolved_calls"))],
            file_scan_metadata={str(path): dict(metadata)
                                for path, metadata in _mapping(repo_raw.get("file_scan_metadata")).items()
                                if isinstance(metadata, dict)},
        ),
        blocks=[_from_dataclass(PaperBlock, item) for item in _mappings(value.get("blocks"))],
        standalone_function_ids=_strings(value.get("standalone_function_ids")),
        block_mappings=[_from_dataclass(BlockMapping, item) for item in _mappings(value.get("block_mappings"))],
        function_mappings=[_from_dataclass(FunctionMapping, item) for item in _mappings(value.get("function_mappings"))],
        flow_mappings=[_from_dataclass(FlowMapping, item) for item in _mappings(value.get("flow_mappings"))],
        function_candidates=[_from_dataclass(FunctionMapping, item) for item in _mappings(value.get("function_candidates"))],
        scope_notes=_strings(value.get("scope_notes")),
        run_metadata=_mapping(value.get("run_metadata")),
        stage_statuses={
            str(key): str(status)
            for key, status in _mapping(value.get("stage_statuses")).items()
            if isinstance(status, str)
        },
        behavior_requirements=[
            _from_dataclass(BehaviorRequirement, item)
            for item in _mappings(value.get("behavior_requirements"))
        ],
        stage_tasks=[_from_dataclass(StageTaskResult, item) for item in _mappings(value.get("stage_tasks"))],
        execution_scope=_mapping(value.get("execution_scope")),
        semantic_audits=[_from_dataclass(SemanticAuditRecord, item) for item in _mappings(value.get("semantic_audits"))],
    )
    # Historical conclusive checks did not declare a proof basis. Preserve the
    # original verdict in the audit record, but do not certify it under 1.2.
    if result.schema_version in {"1.0", "1.1"}:
        from fidelity_eva.system_behavior import aggregate_semantic_status
        migrations = []
        changed_functions = set()
        for mapping in result.function_mappings:
            for check in mapping.behavior_checks:
                if check.status in {"supported", "contradicted"} and check.proof_basis == "unspecified":
                    migrations.append({"requirement_ref": check.requirement_ref,
                                       "original_status": check.status})
                    check.status = "insufficient_evidence"
                    check.open_questions.append("Historical check lacks an explicit proof basis; review it again.")
                    changed_functions.add(mapping.function_id)
            if mapping.function_id in changed_functions:
                requirements = [r for r in result.behavior_requirements if r.function_id == mapping.function_id]
                mapping.semantic_status = aggregate_semantic_status(requirements, mapping.behavior_checks)
        if migrations:
            result.run_metadata = dict(result.run_metadata)
            result.run_metadata["legacy_behavior_migration"] = migrations
            blocks = {b.block_id: b for b in result.blocks}
            for mapping in result.block_mappings:
                block = blocks.get(mapping.block_id)
                if block and changed_functions.intersection(block.function_ids):
                    mapping.semantic_status = "insufficient_evidence"
    return result


def validate_system_result(result: SystemFidelityResult) -> list[str]:
    """Check references and assessment contracts, without interpreting source."""
    from fidelity_eva.execution_state import validate_execution_tasks

    errors: list[str] = validate_execution_tasks(result)
    paper = result.paper_system
    paper_function_ids = _unique_ids((item.function_id for item in paper.functions), "paper function", errors)
    paper_relation_ids = _unique_ids((item.relation_id for item in paper.relations), "paper relation", errors)
    _unique_ids((item.flow_id for item in paper.flows), "paper flow", errors)
    paper_evidence_ids = _unique_ids((item.evidence_id for item in paper.evidence), "paper evidence", errors)
    component_ids = _unique_ids((item.component_id for item in result.repository.components), "code component", errors)
    code_relation_ids = _unique_ids((item.relation_id for item in result.repository.relations), "code relation", errors)
    code_evidence_ids = _unique_ids((item.evidence_id for item in result.repository.evidence), "code evidence", errors)
    paper_evidence_by_id = {item.evidence_id: item for item in paper.evidence}
    code_evidence_by_id = {item.evidence_id: item for item in result.repository.evidence}
    offered_packets = {(row.get("component_id"), row.get("code_evidence_id"), row.get("packet_sha256"))
                       for packet in result.run_metadata.get("source_evidence_packets", []) for row in packet.get("offered", [])}
    components_by_id = {item.component_id: item for item in result.repository.components}
    overlap = paper_evidence_ids & code_evidence_ids
    if overlap:
        errors.append(f"evidence ids must be globally unique: {', '.join(sorted(overlap))}")
    all_evidence_ids = paper_evidence_ids | code_evidence_ids
    allowed_execution_statuses = {"not_scheduled", "in_progress", "completed", "budget_limited", "failed"}
    allowed_component_statuses = {"implemented", "partially_implemented", "placeholder", "not_found_in_scope", "insufficient_evidence", "external"}
    allowed_flow_statuses = {"consistent", "partially_connected", "inconsistent", "not_found_in_scope", "insufficient_evidence"}
    allowed_relation_kinds = {"calls", "produces", "consumes", "precedes", "branches_to", "loops_to", "parallel_with", "reads", "writes", "routes_to", "depends_on"}
    allowed_block_statuses = set(BLOCK_STATUSES)
    requirements_by_ref = {item.requirement_ref: item for item in result.behavior_requirements}
    _unique_ids((item.requirement_ref for item in result.behavior_requirements), "behavior requirement", errors)
    functions_by_id = {item.function_id: item for item in paper.functions}
    for requirement in result.behavior_requirements:
        label = f"behavior requirement {requirement.requirement_ref}"
        function = functions_by_id.get(requirement.function_id)
        if function is None:
            errors.append(f"{label}: unknown paper function {requirement.function_id}")
        if requirement.field_name not in BEHAVIOR_REQUIREMENT_FIELDS:
            errors.append(f"{label}: unsupported field {requirement.field_name}")
        elif function is not None:
            clauses = getattr(function, requirement.field_name)
            if (not isinstance(requirement.ordinal, int) or isinstance(requirement.ordinal, bool)
                    or requirement.ordinal < 1 or requirement.ordinal > len(clauses)):
                errors.append(f"{label}: ordinal is outside the paper field")
            elif requirement.expected_behavior != clauses[requirement.ordinal - 1].strip():
                errors.append(f"{label}: expectation differs from the existing paper clause")
        if requirement.scope_decision not in BEHAVIOR_SCOPE_DECISIONS:
            errors.append(f"{label}: unsupported scope decision {requirement.scope_decision}")
        errors.extend(_check_refs(label, requirement.paper_evidence_ids, paper_evidence_ids))
        if function is not None and any(ref not in function.evidence_ids for ref in requirement.paper_evidence_ids):
            errors.append(f"{label}: paper evidence does not belong to the function")
    _unique_ids((item.block_id for item in result.blocks), "paper block", errors)
    blocks_by_id = {item.block_id: item for item in result.blocks}
    for block in result.blocks:
        errors.extend(_check_refs(f"paper block {block.block_id}", block.evidence_ids, paper_evidence_ids))
        for ref in block.function_ids:
            if ref not in paper_function_ids:
                errors.append(f"paper block {block.block_id}: unknown function {ref}")
        _unique_ids((item.commitment_id for item in block.commitments),
                    f"commitment in block {block.block_id}", errors)
        for commitment in block.commitments:
            errors.extend(_check_refs(f"paper block {block.block_id} commitment {commitment.commitment_id}",
                                      commitment.evidence_ids, paper_evidence_ids))
    for mapping in result.block_mappings:
        if mapping.status not in allowed_block_statuses:
            errors.append(f"block mapping {mapping.block_id}: unsupported status {mapping.status}")
        errors.extend(_check_refs(f"block mapping {mapping.block_id}", mapping.evidence_ids, all_evidence_ids))
        block = blocks_by_id.get(mapping.block_id)
        if block is None:
            errors.append(f"block mapping {mapping.block_id}: unknown block")
        commitment_ids = {item.commitment_id for item in block.commitments} if block else set()
        _unique_ids((item.commitment_id for item in mapping.commitment_judgments),
                    f"commitment judgment in {mapping.block_id}", errors)
        for judgment in mapping.commitment_judgments:
            if judgment.status not in COMMITMENT_STATUSES:
                errors.append(f"commitment judgment {mapping.block_id}/{judgment.commitment_id}: "
                              f"unsupported status {judgment.status}")
            if block is not None and judgment.commitment_id not in commitment_ids:
                errors.append(f"commitment judgment {mapping.block_id}/{judgment.commitment_id}: "
                              "unknown commitment")
            label = f"commitment judgment {mapping.block_id}/{judgment.commitment_id}"
            if not isinstance(judgment.execution_evidence, dict):
                errors.append(f"{label}: execution evidence must be an object")
            if not isinstance(judgment.core_gap_check_ids, list) or any(
                not isinstance(value, str) or not value for value in judgment.core_gap_check_ids
            ):
                errors.append(f"{label}: core gap check IDs must be nonempty strings")
            contract = judgment.evidence_contract_version or mapping.evidence_contract_version
            if contract:
                if contract not in {COMMITMENT_EVIDENCE_CONTRACT_VERSION, LEGACY_COMMITMENT_EVIDENCE_CONTRACT_VERSION}:
                    errors.append(f"{label}: unsupported evidence contract {contract}")
                if judgment.status == "implemented" and (
                    not isinstance(judgment.execution_evidence, dict)
                    or judgment.execution_evidence.get("validation_status") != "accepted"
                ):
                    errors.append(f"{label}: implementation lacks its own execution evidence contract")
                if judgment.status == "implemented" and isinstance(judgment.execution_evidence, dict):
                    execution = judgment.execution_evidence
                    owned_paper_ids = next((set(item.evidence_ids) for item in block.commitments
                                            if item.commitment_id == judgment.commitment_id), set()) if block else set()
                    allowed_paper_ids = owned_paper_ids or paper_evidence_ids
                    if not isinstance(execution.get("paper_evidence_id"), str) or execution["paper_evidence_id"] not in allowed_paper_ids:
                        errors.append(f"{label}: execution paper anchor does not belong to the commitment")
                    path_shape = all(isinstance(execution.get(key), str) and execution[key].strip()
                                     for key in ("input", "operation", "result"))
                    function_shape = all(isinstance(execution.get(key), str) and execution[key].strip()
                                         for key in ("function", "call"))
                    # The index's own confirmation is a third valid shape. When the
                    # call graph holds the symbol's definition together with a
                    # recorded caller, the definition and the call are established
                    # by the index rather than by the reply's prose, so a promotion
                    # through that channel legitimately carries empty `function`
                    # and `call` text and may cite no rows at all -- the graph is
                    # the citation. Measuring `function_shape` as prose alone
                    # rejected every such promotion as "execution description is
                    # incomplete", which invalidated the whole run while the
                    # commitment itself was properly confirmed.
                    symbol_shape = (isinstance(execution.get("call_graph_symbol"), str)
                                    and execution["call_graph_symbol"].strip()
                                    and bool(execution.get("call_graph_callers")))
                    scope_shape = all(isinstance(execution.get(key), str) and execution[key].strip()
                                      for key in ("responsibility_scope", "applicability"))
                    if symbol_shape:
                        function_shape = True
                    if not function_shape and not path_shape and not scope_shape:
                        errors.append(f"{label}: execution description is incomplete")
                    if not isinstance(execution.get("open_questions"), list) or execution["open_questions"]:
                        errors.append(f"{label}: implementation retains open execution questions")
                    refs = execution.get("code_references")
                    refs = refs if isinstance(refs, list) else []
                    roles = {ref.get("role") for ref in refs if isinstance(ref, dict) and isinstance(ref.get("role"), str)}
                    if symbol_shape:
                        # The definition and the call live in the graph, so no
                        # role-tagged row is required to carry them.
                        required_roles: set[str] = set()
                    else:
                        required_roles = ({"function", "call"} if function_shape else
                                          {"input", "operation", "result"} if path_shape else {"responsibility"})
                    if not refs and not symbol_shape:
                        errors.append(f"{label}: execution evidence roles are incomplete")
                    elif required_roles and not required_roles.issubset(roles):
                        errors.append(f"{label}: execution evidence roles are incomplete")
                    for ref in refs:
                        # Four different faults used to share one message, so a run
                        # invalidated by this check could not say which one fired.
                        # They are reported separately: an unreadable reference, a
                        # component outside the index, an evidence id outside the
                        # code evidence, and a missing quote are different repairs.
                        if not isinstance(ref, dict):
                            errors.append(f"{label}: execution reference is not an object")
                        elif not isinstance(ref.get("component_id"), str):
                            errors.append(f"{label}: execution reference has no component id")
                        elif ref["component_id"] not in component_ids:
                            errors.append(f"{label}: execution reference cites component "
                                          f"{ref['component_id']!r} outside the index")
                        elif not isinstance(ref.get("evidence_id"), str):
                            errors.append(f"{label}: execution reference has no evidence id")
                        elif ref["evidence_id"] not in code_evidence_ids:
                            errors.append(f"{label}: execution reference cites evidence "
                                          f"{ref['evidence_id']!r} that is not code evidence")
                        elif not isinstance(ref.get("quote"), str) or not ref["quote"].strip():
                            errors.append(f"{label}: execution reference carries no code quote")
                    # The judgment's own citation list is a separate field from the
                    # execution contract and used to bypass all reference checks:
                    # measured on the verification run, two of the four references
                    # behind an `implemented` verdict named a component in another
                    # file while the implementation actually under review never
                    # reached the model. These rows carry no quote — their anchor
                    # is the offered packet they cite — so the check here is that
                    # the component exists and the citation is bound to a packet
                    # that was really offered.
                    for ref in judgment.code_references:
                        # After the serialization roundtrip these rows are plain
                        # dicts; read them as dicts, not attribute lookups. A
                        # graph-anchored verdict (symbol_shape) cites definitions
                        # and callers from the call graph rather than from an
                        # offered packet, so only a citation that names a packet
                        # is required to name one that was really offered.
                        get = ref.get if isinstance(ref, dict) else (lambda key, _ref=ref: getattr(_ref, key, None))
                        cid = get("component_id")
                        eid = get("evidence_id")
                        if not isinstance(cid, str) or cid not in component_ids:
                            errors.append(f"{label}: judgment reference cites component "
                                          f"{cid!r} outside the index")
                        if not isinstance(eid, str) or eid not in code_evidence_ids:
                            errors.append(f"{label}: judgment reference cites evidence "
                                          f"{eid!r} that is not code evidence")
                        # Only a citation that claims a packet binding needs the
                        # binding checked: the function-presence path cites with
                        # role and quote instead of a packet hash, and the graph
                        # path cites graph rows, so an absent hash is that
                        # contract's normal shape, not a missing anchor.
                        packet_hash = get("packet_sha256")
                        if not isinstance(packet_hash, str) or not packet_hash:
                            continue
                        offered_hashes = {row.get("packet_sha256")
                                          for packet in result.run_metadata.get("source_evidence_packets", [])
                                          for row in (packet.get("offered", []) if isinstance(packet, dict) else [])
                                          if isinstance(row, dict)}
                        if offered_hashes and packet_hash not in offered_hashes:
                            errors.append(f"{label}: judgment reference cites packet {packet_hash[:12]} that was never offered")
                if judgment.status in {"partially_implemented", "not_found"}:
                    owned = {check.get("check_id") for check in mapping.core_gap_checks
                             if isinstance(check, dict) and check.get("commitment_id") == judgment.commitment_id
                             and check.get("validation_status") == "accepted"}
                    if not isinstance(judgment.core_gap_check_ids, list) or not judgment.core_gap_check_ids or any(
                        not isinstance(value, str) or value not in owned for value in judgment.core_gap_check_ids or []
                    ):
                        errors.append(f"{label}: gap lacks an accepted commitment-specific check")
        if mapping.semantic_status not in SEMANTIC_STATUSES:
            errors.append(f"block mapping {mapping.block_id}: unsupported semantic status {mapping.semantic_status}")
    for stage_name, status in result.stage_statuses.items():
        if status not in allowed_execution_statuses:
            errors.append(f"stage {stage_name}: unsupported execution status {status}")
    repository_paths = set(result.repository.files)
    if any(path not in repository_paths for path in result.repository.file_roles):
        errors.append("repository file_roles contains a path absent from files")

    for function in paper.functions:
        errors.extend(_check_refs(f"paper function {function.function_id}", function.evidence_ids, paper_evidence_ids))
    for relation in paper.relations:
        if relation.kind not in allowed_relation_kinds:
            errors.append(f"paper relation {relation.relation_id}: unsupported relation kind {relation.kind}")
        if relation.source_function_id not in paper_function_ids:
            errors.append(f"paper relation {relation.relation_id}: unknown source function {relation.source_function_id}")
        if relation.target_function_id not in paper_function_ids:
            errors.append(f"paper relation {relation.relation_id}: unknown target function {relation.target_function_id}")
        errors.extend(_check_refs(f"paper relation {relation.relation_id}", relation.evidence_ids, paper_evidence_ids))
    for flow in paper.flows:
        for function_id in flow.function_ids:
            if function_id not in paper_function_ids:
                errors.append(f"paper flow {flow.flow_id}: unknown function {function_id}")
        for relation_id in flow.relation_ids:
            if relation_id not in paper_relation_ids:
                errors.append(f"paper flow {flow.flow_id}: unknown relation {relation_id}")
        errors.extend(_check_refs(f"paper flow {flow.flow_id}", flow.evidence_ids, paper_evidence_ids))
    function_mapping_ids = _unique_ids(
        (item.function_id for item in result.function_mappings),
        "function mapping",
        errors,
    )
    # Block granularity carries the verdicts in the block reviews; the
    # per-function and per-flow mappings are the deep-dive path. Each mode
    # checks coverage its own way.
    if result.blocks:
        # The projection only offers non-experimental candidates: research
        # experiments stand outside the system being verified.
        from fidelity_eva.system_behavior import behavior_review_scope

        block_function_ids = {
            ref for block in result.blocks for ref in block.function_ids
        }
        standalone = set(result.standalone_function_ids)
        for ref in sorted(standalone - paper_function_ids):
            errors.append(f"standalone record for unknown paper function {ref}")
        uncovered = [
            item.function_id for item in paper.functions
            if behavior_review_scope(item)[0] != "excluded"
            and item.function_id not in block_function_ids
            and item.function_id not in standalone
        ]
        for missing_id in sorted(uncovered):
            errors.append(f"paper function {missing_id}: outside every block")
    else:
        for missing_id in sorted(paper_function_ids - function_mapping_ids):
            errors.append(f"paper function {missing_id}: no mapping or explicit not-scheduled record")
    flow_mapping_ids = _unique_ids(
        (item.relation_id for item in result.flow_mappings),
        "flow mapping",
        errors,
    )
    if not result.blocks:
        for missing_id in sorted(paper_relation_ids - flow_mapping_ids):
            errors.append(f"paper relation {missing_id}: no flow mapping or explicit not-scheduled record")

    for component in result.repository.components:
        errors.extend(_check_refs(f"code component {component.component_id}", component.evidence_ids, code_evidence_ids))
    for relation in result.repository.relations:
        if relation.kind not in allowed_relation_kinds:
            errors.append(f"code relation {relation.relation_id}: unsupported relation kind {relation.kind}")
        if relation.source_component_id not in component_ids:
            errors.append(f"code relation {relation.relation_id}: unknown source component {relation.source_component_id}")
        if relation.target_component_id not in component_ids:
            errors.append(f"code relation {relation.relation_id}: unknown target component {relation.target_component_id}")
        errors.extend(_check_refs(f"code relation {relation.relation_id}", relation.evidence_ids, code_evidence_ids))

    for mapping in result.function_mappings:
        if mapping.status not in allowed_component_statuses:
            errors.append(f"function mapping {mapping.function_id}: unsupported component status {mapping.status}")
        if mapping.execution_status not in allowed_execution_statuses:
            errors.append(f"function mapping {mapping.function_id}: unsupported execution status {mapping.execution_status}")
        if mapping.function_id not in paper_function_ids:
            errors.append(f"function mapping: unknown paper function {mapping.function_id}")
        for component_id in mapping.component_ids:
            if component_id not in component_ids:
                errors.append(f"function mapping {mapping.function_id}: unknown code component {component_id}")
        errors.extend(_check_refs(f"function mapping {mapping.function_id}", mapping.evidence_ids, all_evidence_ids))
        errors.extend(_check_refs(f"function mapping {mapping.function_id} integration", mapping.integration_evidence_ids, all_evidence_ids))
        if mapping.status in {"implemented", "partially_implemented", "placeholder"} and not mapping.component_ids:
            errors.append(f"function mapping {mapping.function_id}: status {mapping.status} needs a code component")
        if mapping.status in {"implemented", "partially_implemented", "placeholder"} and not mapping.evidence_ids:
            errors.append(f"function mapping {mapping.function_id}: status {mapping.status} needs code evidence")
        if mapping.status == "external" and not mapping.integration_evidence_ids:
            errors.append(f"function mapping {mapping.function_id}: external status needs integration evidence")
        if mapping.semantic_status not in SEMANTIC_STATUSES:
            errors.append(f"function mapping {mapping.function_id}: unsupported semantic status {mapping.semantic_status}")
        _unique_ids((item.requirement_ref for item in mapping.behavior_checks),
                    f"behavior check in {mapping.function_id}", errors)
        for check in mapping.behavior_checks:
            label = f"behavior check {check.requirement_ref}"
            requirement = requirements_by_ref.get(check.requirement_ref)
            if requirement is None:
                errors.append(f"{label}: unknown requirement")
            elif requirement.function_id != mapping.function_id:
                errors.append(f"{label}: requirement belongs to a different function")
            if check.status not in BEHAVIOR_CHECK_STATUSES:
                errors.append(f"{label}: unsupported status {check.status}")
            errors.extend(_check_refs(label, check.paper_evidence_ids, paper_evidence_ids))
            if requirement is not None and any(ref not in requirement.paper_evidence_ids for ref in check.paper_evidence_ids):
                errors.append(f"{label}: paper evidence does not ground the requirement")
            for reference in check.code_references:
                if reference.packet_sha256 and (reference.component_id, reference.evidence_id, reference.packet_sha256) not in offered_packets:
                    errors.append(f"{label}: citation packet was not recorded as actually offered")
                if reference.component_id not in component_ids:
                    errors.append(f"{label}: unknown code component {reference.component_id}")
                errors.extend(_check_refs(label, [reference.evidence_id], code_evidence_ids))
                evidence = code_evidence_by_id.get(reference.evidence_id)
                component = components_by_id.get(reference.component_id)
                if evidence is not None:
                    if reference.locator and reference.locator != evidence.locator:
                        errors.append(f"{label}: code locator differs from the recorded evidence")
                    if reference.source_hash and reference.source_hash != evidence.source_hash:
                        errors.append(f"{label}: code hash differs from the recorded evidence")
                    if component is not None and not evidence.locator.replace("\\", "/").startswith(
                        component.path.replace("\\", "/") + ":"
                    ):
                        errors.append(f"{label}: component and evidence belong to different source paths")
                    if check.status in ("supported", "contradicted") and not evidence.directly_observed:
                        errors.append(f"{label}: a conclusive check needs directly-read code evidence")
            if check.status in ("supported", "contradicted"):
                if not check.observed_behavior.strip() or not check.paper_evidence_ids or not check.code_references:
                    errors.append(f"{label}: a conclusive check needs observed behavior and paper/code references")
                if any(ref in paper_evidence_by_id and (
                    paper_evidence_by_id[ref].kind != "paper_quote" or not paper_evidence_by_id[ref].quote.strip()
                ) for ref in check.paper_evidence_ids):
                    errors.append(f"{label}: a conclusive check needs original paper quotes")
    for mapping in result.flow_mappings:
        if mapping.status not in allowed_flow_statuses:
            errors.append(f"flow mapping {mapping.relation_id}: unsupported flow status {mapping.status}")
        if mapping.execution_status not in allowed_execution_statuses:
            errors.append(f"flow mapping {mapping.relation_id}: unsupported execution status {mapping.execution_status}")
        if mapping.relation_id not in paper_relation_ids:
            errors.append(f"flow mapping: unknown paper relation {mapping.relation_id}")
        for relation_id in mapping.code_relation_ids:
            if relation_id not in code_relation_ids:
                errors.append(f"flow mapping {mapping.relation_id}: unknown code relation {relation_id}")
        errors.extend(_check_refs(f"flow mapping {mapping.relation_id}", mapping.evidence_ids, all_evidence_ids))
        if mapping.status in {"consistent", "partially_connected", "inconsistent"} and not mapping.evidence_ids:
            errors.append(f"flow mapping {mapping.relation_id}: status {mapping.status} needs connection evidence")
    # This verifies aggregation of recorded statuses, not the truth of the
    # model's interpretation. Legacy mappings stay explicitly unreviewed.
    from fidelity_eva.system_behavior import aggregate_semantic_status

    for mapping in result.function_mappings:
        if mapping.semantic_status in ("consistent", "inconsistent"):
            applicable = [item for item in result.behavior_requirements if item.function_id == mapping.function_id]
            if aggregate_semantic_status(applicable, mapping.behavior_checks) != mapping.semantic_status:
                errors.append(f"function mapping {mapping.function_id}: semantic status is not supported by its checks")
    return errors


# Faults that are about the run's own shape: an identity that does not hold, a
# status outside its contract, a dangling reference. These make the whole result
# unreadable, so they keep the run invalid.
_STRUCTURAL_VALIDATION_PATTERNS = (
    "unsupported status", "unsupported execution status", "unsupported semantic status",
    "unsupported scope decision", "unsupported field", "unsupported evidence contract",
    "unknown function", "unknown paper function", "unknown block", "unknown code relation",
    "unknown relation", "unknown evidence", "evidence ids must be globally unique",
    "outside the paper field", "expectation differs", "does not belong to",
    "must be an object", "must be nonempty strings",
)

# Faults confined to one item: a citation that lacks its quote, a plan whose
# coverage drifted, an id spelled twice. They are recorded in the result and shown
# to the reader; measured on a batch of 86 runs they accounted for all 4,095
# validation errors, and one of them used to discard a whole run of up to 119
# reviewed blocks.
_LOCAL_VALIDATION_PATTERNS = (
    "duplicate id", "required source coverage", "source coverage includes",
    "execution reference", "code quote", "gap lacks", "description is incomplete",
    "retains open execution questions", "evidence roles", "paper anchor",
    "semantic status is not supported", "judgment reference",
)


def split_validation_errors(errors: list[str]) -> tuple[list[str], list[str]]:
    """Sort validation faults into structural and locally contained ones.

    The gate was one-vote-against-all: a single mis-spelled index discarded a run
    that reviewed up to 119 blocks. Structural faults keep that power; local ones
    are reported beside the results they touch.
    """
    structural: list[str] = []
    local: list[str] = []
    for error in errors:
        text = str(error)
        if any(pattern in text for pattern in _STRUCTURAL_VALIDATION_PATTERNS):
            structural.append(text)
        elif any(pattern in text for pattern in _LOCAL_VALIDATION_PATTERNS):
            local.append(text)
        else:
            # An unrecognised fault could be either; treat it as structural so an
            # unknown never silently passes.
            structural.append(text)
    return structural, local


def _from_dataclass(cls: type[Any], raw: dict[str, Any]) -> Any:
    values = {field_name: raw[field_name] for field_name in cls.__dataclass_fields__ if field_name in raw}
    if cls is FunctionMapping:
        values["behavior_checks"] = [
            _from_dataclass(BehaviorCheck, item) for item in _mappings(raw.get("behavior_checks"))
        ]
    elif cls is BehaviorCheck:
        values["code_references"] = [
            _from_dataclass(BehaviorCodeReference, item) for item in _mappings(raw.get("code_references"))
        ]
    elif cls is StageTaskResult:
        values["attempts"] = [_from_dataclass(StageTaskAttempt, item) for item in _mappings(raw.get("attempts"))]
    elif cls is BlockMapping:
        values["commitment_judgments"] = [
            _from_dataclass(CommitmentJudgment, item) for item in _mappings(raw.get("commitment_judgments"))
        ]
    elif cls is PaperBlock:
        values["commitments"] = [
            _from_dataclass(BlockCommitment, item) for item in _mappings(raw.get("commitments"))
        ]
    return cls(**values)


def _unique_ids(values: Any, label: str, errors: list[str]) -> set[str]:
    found: set[str] = set()
    for value in values:
        if not value:
            errors.append(f"{label}: id is empty")
        elif value in found:
            errors.append(f"{label}: duplicate id {value}")
        found.add(value)
    return found


def _check_refs(label: str, refs: list[str], available: set[str]) -> list[str]:
    return [f"{label}: unknown evidence {ref}" for ref in refs if ref not in available]


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _mappings(value: Any) -> list[dict[str, Any]]:
    return [item for item in (value if isinstance(value, list) else []) if isinstance(item, dict)]


def _strings(value: Any) -> list[str]:
    return [item for item in (value if isinstance(value, list) else []) if isinstance(item, str)]


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""
