"""Public API for paper/code system-function and workflow fidelity analysis."""

from fidelity_eva.system_ir import (
    BEHAVIOR_CHECK_STATUSES, BEHAVIOR_REQUIREMENT_FIELDS, BEHAVIOR_SCOPE_DECISIONS,
    SEMANTIC_STATUSES, BehaviorCheck, BehaviorCheckStatus, BehaviorCodeReference,
    BehaviorRequirement, BehaviorScope, SemanticStatus,
    BLOCK_STATUSES,
    BlockMapping, BlockStatus, CodeComponent, CodeProcessRelation, ComponentStatus,
    EvidenceKind, PaperBlock, ExecutionStatus,
    FlowMapping, FlowStatus, FunctionMapping, PaperFlow, PaperFunction,
    PaperProcessRelation, RelationKind, RepositoryIndex, RetrievedCodeSource,
    SystemDescription, SystemEvidence, SystemFidelityResult,
    StageTaskAttempt, StageTaskResult, TaskExecutionStatus, TaskObligation, SemanticAuditRecord,
    system_result_from_dict, system_result_to_dict, validate_system_result,
)
from fidelity_eva.system_behavior import (
    aggregate_semantic_status, behavior_review_scope, build_behavior_requirements,
    parse_behavior_checks, requirements_for_function,
)
from fidelity_eva.system_paper import (
    MAX_PAPER_BLOCKS, MIN_PAPER_BLOCKS, SYSTEM_BLOCK_ASSIGNMENT_PROMPT_VERSION,
    SYSTEM_BLOCK_PROJECTION_PROMPT_VERSION, build_block_assignment_prompt,
    build_block_projection_prompt, parse_block_assignment, parse_block_projection,
    attach_unassigned_block_children, unassigned_block_functions,
    MERGE_REVIEW_MAX_PROMPT_CHARS, REPAIR_MAX_PROMPT_CHARS,
    SYSTEM_DESCRIPTION_MAX_SOURCE_CHARS,
    SYSTEM_DESCRIPTION_PROMPT_VERSION, SYSTEM_EVIDENCE_REPAIR_PROMPT_VERSION,
    SYSTEM_LINK_REVIEW_PROMPT_VERSION, SYSTEM_MERGE_REVIEW_PROMPT_VERSION,
    FunctionMergeReview, LinkReview, PaperExtractionBatch, ParentChildLink, apply_evidence_repair,
    apply_function_merge,
    apply_link_review, build_evidence_repair_prompt, build_link_review_prompt,
    build_merge_review_batches, build_merge_review_prompt,
    build_system_description_batches,
    build_system_description_prompt, merge_system_descriptions,
    parse_evidence_repair, parse_link_review, parse_merge_review,
    parse_system_description_response, quote_is_anchored, unanchored_evidence,
    unattached_function_ids,
)
from fidelity_eva.paper import PaperChunk, build_paper_chunks
from fidelity_eva.system_repository import (
    build_repository_index, corroborate_missing_behavior, corroboration_candidate_limit,
    expand_execution_dependencies, expand_function_candidates,
    file_topic_lines,
    inspect_placeholder_signals,
    propose_flow_mappings, propose_function_mappings, prune_dangling_relations,
    retrieve_component_source,
)
from fidelity_eva.system_review import (
    SYSTEM_BLOCK_REVIEW_PROMPT_VERSION, build_block_assessment_prompt,
    parse_block_assessment,
    SYSTEM_FLOW_REVIEW_PROMPT_VERSION, SYSTEM_FUNCTION_REVIEW_PROMPT_VERSION,
    build_flow_assessment_prompt, build_function_assessment_prompt,
    parse_flow_assessment, parse_function_assessment,
)


from fidelity_eva.execution_state import execution_summary


__all__ = [
    "execution_summary",
    "StageTaskAttempt", "StageTaskResult", "TaskExecutionStatus", "TaskObligation",
    "BehaviorCheck", "BehaviorCheckStatus", "BehaviorCodeReference", "BehaviorRequirement",
    "BehaviorScope", "SemanticStatus", "BEHAVIOR_CHECK_STATUSES", "SEMANTIC_STATUSES",
    "BEHAVIOR_REQUIREMENT_FIELDS", "BEHAVIOR_SCOPE_DECISIONS", "aggregate_semantic_status",
    "behavior_review_scope", "build_behavior_requirements", "parse_behavior_checks",
    "requirements_for_function",
    "CodeComponent", "CodeProcessRelation", "ComponentStatus", "EvidenceKind",
    "ExecutionStatus", "FlowMapping", "FlowStatus", "FunctionMapping", "PaperChunk",
    "PaperExtractionBatch", "FunctionMergeReview",
    "PaperFlow", "PaperFunction", "PaperProcessRelation", "RelationKind",
    "RepositoryIndex", "RetrievedCodeSource", "SystemDescription", "SystemEvidence",
    "SystemFidelityResult", "PaperBlock", "BlockMapping", "BlockStatus",
    "BLOCK_STATUSES", "MAX_PAPER_BLOCKS", "MIN_PAPER_BLOCKS",
    "build_block_projection_prompt", "parse_block_projection",
    "build_block_assignment_prompt", "parse_block_assignment",
    "attach_unassigned_block_children", "unassigned_block_functions", "SYSTEM_BLOCK_ASSIGNMENT_PROMPT_VERSION",
    "build_block_assessment_prompt", "parse_block_assessment",
    "SYSTEM_BLOCK_PROJECTION_PROMPT_VERSION", "SYSTEM_BLOCK_REVIEW_PROMPT_VERSION", "SYSTEM_DESCRIPTION_MAX_SOURCE_CHARS",
    "SYSTEM_DESCRIPTION_PROMPT_VERSION", "SYSTEM_MERGE_REVIEW_PROMPT_VERSION",
    "SYSTEM_EVIDENCE_REPAIR_PROMPT_VERSION",
    "SYSTEM_FLOW_REVIEW_PROMPT_VERSION",
    "SYSTEM_FUNCTION_REVIEW_PROMPT_VERSION", "MERGE_REVIEW_MAX_PROMPT_CHARS",
    "REPAIR_MAX_PROMPT_CHARS", "apply_evidence_repair", "apply_function_merge",
    "build_evidence_repair_prompt", "build_merge_review_batches", "build_merge_review_prompt",
    "parse_evidence_repair", "parse_link_review", "parse_merge_review",
    "quote_is_anchored", "unanchored_evidence", "unattached_function_ids",
    "SYSTEM_LINK_REVIEW_PROMPT_VERSION", "apply_link_review",
    "build_link_review_prompt", "LinkReview",
    "build_flow_assessment_prompt",
    "build_function_assessment_prompt", "build_paper_chunks", "build_repository_index",
    "expand_execution_dependencies", "expand_function_candidates",
    "build_system_description_batches", "build_system_description_prompt",
    "merge_system_descriptions", "parse_flow_assessment",
    "parse_function_assessment", "parse_system_description_response",
    "propose_flow_mappings", "propose_function_mappings",
    "inspect_placeholder_signals", "retrieve_component_source", "file_topic_lines",
    "corroborate_missing_behavior", "corroboration_candidate_limit",
    "system_result_from_dict",
    "system_result_to_dict", "validate_system_result",
]
