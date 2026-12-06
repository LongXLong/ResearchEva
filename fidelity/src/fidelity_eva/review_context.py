"""Shared review state; durable fields are saved by CheckpointStore."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from fidelity_eva.llm.service import LLMInputTokenBudget

@dataclass
class ReviewContext:
    result: Any
    service: Any
    config: Any
    retriever: Any
    progress: Any
    max_workers: int
    usages: list
    task_usages: list
    issues: list
    stage_seconds: dict
    material_selection_records: list
    corroboration_records: list
    behavior_followups: list
    function_candidates: dict
    mapping_by_function: dict
    reviewed_functions: dict = field(default_factory=dict)
    reviewed_blocks: dict = field(default_factory=dict)
    block_inputs: dict = field(default_factory=dict)
    reviewed_flows: dict = field(default_factory=dict)
    flow_signatures: dict = field(default_factory=dict)
    flow_history: list = field(default_factory=list)
    function_error: Any = None
    block_error: Any = None
    retry_log: list = field(default_factory=list)
    retry_ready_at: float | None = None
    retry_ready_utc: str = ""
    retry_pauses: tuple = (15.0, 45.0)
    #: None means "take the configured follow-up allowance" (LLMConfig
    #: .followup_input_tokens). It was hardcoded here, so a case with many
    #: corroboration follow-ups exhausted a fixed 120k and stayed incomplete.
    followup_budget: Any = None
    checkpoint_hook: Any = None
    #: JSON-compatible queues, actions and budget snapshots keyed by block ID.
    search_sessions: dict = field(default_factory=dict)
    reviewed_batches: dict = field(default_factory=dict)
    batch_review_records: list = field(default_factory=list)
    batch_connection_records: list = field(default_factory=list)
    source_review_plans: list = field(default_factory=list)

    def __post_init__(self) -> None:
        """Resolve the follow-up allowance from the run's config.

        Built here rather than at the construction site so a context created
        without an explicit budget (tests, restored runs) still gets one.
        """
        if self.followup_budget is None:
            allowance = int(getattr(self.config, "followup_input_tokens", 0) or 0)
            self.followup_budget = LLMInputTokenBudget(allowance or 1_500_000)
