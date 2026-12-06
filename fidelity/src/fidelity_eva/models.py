"""Shared usage records and serialization for source-based fidelity review."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any


@dataclass
class LLMUsage:
    """Audit record for one LLM-assisted stage."""

    stage: str
    model: str = ""
    prompt_version: str = ""
    cache_hit: bool = False
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    input_chars: int = 0
    output_chars: int = 0
    elapsed_seconds: float = 0.0
    request_timeout_seconds: float = 0.0
    timeout_count: int = 0
    # ``calls`` remains the number of logical client invocations. Transport
    # attempts include retries and JSON/plain-mode fallback separately.
    request_id: str = ""
    segment_id: str = ""
    request_ids: list[str] = field(default_factory=list)
    subject_type: str = ""
    subject_id: str = ""
    phase: str = ""
    round_index: int = 0
    execution_status: str = "completed"
    error_kind: str = ""
    http_attempts: int = 0
    failed_attempts: int = 0
    transport_metrics_available: bool = False
    usage_known: bool = False
    cache_source: str = "none"
    shared_request_id: str = ""
    attempts: list[dict[str, Any]] = field(default_factory=list)


def merge_llm_usage(target: LLMUsage, addition: LLMUsage) -> LLMUsage:
    """Merge request accounting without dropping retries or provenance.

    Empty stage placeholders are neutral. The request ledger remains the
    authority for individual requests; this is a compatibility stage summary.
    """
    if not (addition.request_ids or addition.calls or addition.cache_hit):
        return target
    populated = bool(target.request_ids or target.calls or target.attempts)
    for name in (
        "calls", "input_tokens", "output_tokens", "input_chars", "output_chars",
        "elapsed_seconds", "timeout_count", "http_attempts", "failed_attempts",
    ):
        setattr(target, name, getattr(target, name) + getattr(addition, name))
    target.request_timeout_seconds = max(target.request_timeout_seconds, addition.request_timeout_seconds)
    target.cache_hit = target.cache_hit and addition.cache_hit if populated else addition.cache_hit
    for name in ("transport_metrics_available", "usage_known"):
        setattr(target, name, (getattr(target, name) and getattr(addition, name)) if populated else getattr(addition, name))
    target.request_ids = list(dict.fromkeys([*target.request_ids, *addition.request_ids]))
    target.attempts.extend(dict(item) for item in addition.attempts)
    if not target.request_id:
        target.request_id = addition.request_id
    if not populated:
        target.cache_source = addition.cache_source
    elif target.cache_source != addition.cache_source:
        target.cache_source = "mixed"
    if addition.execution_status != "completed":
        target.execution_status = addition.execution_status
    return target


def to_plain(value: Any) -> Any:
    """Convert dataclasses into JSON-serializable plain objects."""
    if is_dataclass(value):
        return {key: to_plain(item) for key, item in asdict(value).items()}
    if isinstance(value, list):
        return [to_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: to_plain(item) for key, item in value.items()}
    return value
