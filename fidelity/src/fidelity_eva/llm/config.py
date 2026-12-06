"""Configuration for the optional LLM-assisted fidelity stages."""

from __future__ import annotations

from typing import Any

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal


# ``rule_only`` means the LLM is switched off: the transport becomes a disabled
# client and the extraction/report stages refuse to run. ``llm_enhance`` is the
# only mode that performs calls, so it is also the default.
LLMMode = Literal["rule_only", "llm_enhance"]


@dataclass(frozen=True)
class LLMConfig:
    """Vendor-neutral settings for a future LLM endpoint.

    ``model`` defaults to the model name supplied by the project owner.  The
    transport currently targets an OpenAI-compatible ``/chat/completions``
    endpoint; a different provider can be added without changing callers.
    """

    mode: LLMMode = "llm_enhance"
    provider: str = "openai_compat"
    model: str = "gpt-6-luna"
    base_url: str = "https://api.gpt.ge/v1/"
    api_key_env: str = "OPENAI_API_KEY"
    # Buffered requests start another copy after this wait, retaining earlier
    # copies until a valid result wins or the shared total deadline expires.
    timeout_seconds: float = 300.0
    max_retries: int = 2
    temperature: float = 0.0
    stream: bool = False
    stream_include_usage: bool = True
    # Stream inactivity is independent of total generation time. Heartbeats
    # keep the connection live but cannot extend the total response deadline.
    stream_idle_timeout_seconds: float = 120.0
    request_total_timeout_seconds: float = 900.0
    # Extra JSON fields merged into every chat-completions payload (for
    # example {"enable_thinking": false} on gateways whose reasoning tokens
    # count against the caller's max_tokens). Keys the client sets itself
    # (model, messages, stream, temperature, max_tokens, response_format,
    # stream_options) cannot be overridden.
    extra_request_body: dict[str, Any] | None = None
    # Optional whole-run limit, disabled by default. The 15-minute performance
    # target must not stop required review work. Explicit limits still bound
    # in-flight requests and retries by the remaining run time.
    run_deadline_seconds: float | None = None
    #: Whole-run output cap. Left unset on purpose: a run with no configured
    #: budget must never be blocked by one. A batch that needs a ceiling passes
    #: it explicitly -- measured on paper_test, a coarse-capability case reaches
    #: ~200k output tokens, so an explicit 180k stopped runs 2-6 tasks short.
    max_output_tokens_total: int | None = None
    # Caps the whole run on input plus output tokens: the output cap above does
    # not see the ~700k input tokens a case1 follow-up flow spent.
    max_total_tokens: int | None = None
    # Per-block prompt estimate; the response allowance is reserved separately.
    block_review_input_tokens: int = 40_000
    cache_dir: Path | None = None
    cache_mode: Literal["reuse", "refresh", "off"] = "reuse"
    # Assigned once per run/config; refresh services share this isolated cache.
    cache_namespace: str | None = None
    enabled: bool = True
    # Independent paper batches share the run budget and request concurrency limit.
    paper_extract_workers: int = 2
    #: Bounded reviews ground existing candidate contracts, reconcile their
    #: classifications and group duplicate capabilities; they cannot add IDs.
    function_merge_review: bool = True
    #: One model repair per batch after deterministic citation recovery;
    #: repaired quotes must belong to the offered source candidates.
    evidence_repair: bool = True
    #: Verify the paper at block granularity: one code review per coarse
    #: capability instead of one per function.
    block_review: bool = True
    #: The per-function and per-flow reviews stay available for deep dives
    #: into a single block; they are not part of the default block run.
    detailed_review: bool = False
    #: Let a bounded model branch name the files and symbols to read during
    #: corroboration, alongside lexical retrieval. Only subsequently read source is
    #: evidence.
    #:
    #: On by default, on both retrieval paths: the legacy block/function
    #: corroboration reads this directly, and the agent search asks once per block
    #: before its first round (`retrieval_agent.run_block_search`), merging the
    #: picks into the rows it already carries. It was previously derived from the
    #: review mode, so every presence run skipped it and candidate discovery was
    #: lexical only -- measured across the paper corpus the review then saw about
    #: 4% of the indexed symbols, and a capability whose implementation shares no
    #: spelling with the claim came back recorded as missing. This chooses what to
    #: read; reading still goes through the source retriever and judging stays
    #: behind the evidence contracts, so enabling it accepts no claim by itself.
    llm_corroboration: bool = True
    #: At most one citation-only repair per review over already supplied source.
    block_reference_repair: bool = True
    #: One semantic check of every repaired capability quote before it is
    #: allowed back into the verdict. A verbatim quote inside the right row can
    #: still be an unrelated statement, and accepting it would restore an
    #: unproven claim. Left off, repaired quotes are accepted on the repair
    #: prompt's instruction alone.
    block_reference_quote_check: bool = True
    #: Agent retrieval keeps a per-commitment queue under one block review.
    #: Legacy retains the previous bounded corroboration path for comparison.
    retrieval_mode: Literal["agent", "legacy"] = "agent"
    retrieval_max_rounds: int = 2
    retrieval_max_actions: int = 8
    #: Cumulative input allowance shared by planning, re-review and repairs
    #: within one block's retrieval session.
    retrieval_input_tokens: int = 120_000
    #: Cumulative input allowance shared by one block's corroboration follow-ups
    #: (planning, gap search, re-review and gap repairs). A case whose blocks
    #: raise many unconfirmed commitments spends this before the follow-ups
    #: finish, which leaves commitments without a final judgment and the run
    #: incomplete. Measured on paper_test: every completed run stopped 2-6 tasks
    #: short, so this and the output cap below were the binding limits.
    followup_input_tokens: int = 1_500_000
    #: New reviews require an accepted execution certificate per commitment.
    require_commitment_execution: bool = True
    #: Strict agent reviews submit only a small group of related commitments.
    #: Legacy review keeps its original block-sized requests.
    commitment_batch_review: bool = True
    # None inherits the configured block limit; a batch cap is explicit.
    commitment_batch_input_tokens: int | None = None
    commitment_batch_max_commitments: int = 2
    commitment_batch_max_candidates: int = 8
    commitment_batch_workers: int = 2
    # Set by the first service a run builds, and read by every later one: the
    # deadline and the output counter have to survive the stage boundary, and
    # each stage builds its own service object.  The object itself is mutable;
    # only the reference is fixed here.
    run_budget: Any = None

    def __post_init__(self) -> None:
        # Spark-X2 defaults to reasoning; keep the output budget for the answer.
        # Include the policy in config so request/cache identities change too.
        if self.model.lower().startswith("spark-x"):
            extra = dict(self.extra_request_body or {})
            extra.pop("enable_thinking", None)
            extra["thinking"] = {"type": "disabled"}
            object.__setattr__(self, "extra_request_body", extra)
        if type(self.block_review_input_tokens) is not int or self.block_review_input_tokens <= 0:
            raise ValueError("block_review_input_tokens must be a positive integer")
        if self.commitment_batch_input_tokens is None:
            object.__setattr__(self, "commitment_batch_input_tokens", self.block_review_input_tokens)
        if type(self.paper_extract_workers) is not int or not 1 <= self.paper_extract_workers <= 8:
            raise ValueError("paper_extract_workers must be between 1 and 8")
        if self.cache_mode not in {"reuse", "refresh", "off"}:
            raise ValueError("cache_mode must be reuse, refresh, or off")
        if self.retrieval_mode not in {"agent", "legacy"}:
            raise ValueError("retrieval_mode must be agent or legacy")
        for name in ("retrieval_max_rounds", "retrieval_max_actions", "retrieval_input_tokens",
                     "followup_input_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.require_commitment_execution) is not bool:
            raise ValueError("require_commitment_execution must be a boolean")
        if type(self.commitment_batch_review) is not bool:
            raise ValueError("commitment_batch_review must be a boolean")
        for name in ("commitment_batch_input_tokens", "commitment_batch_max_commitments",
                     "commitment_batch_max_candidates"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.commitment_batch_workers) is not int or not 1 <= self.commitment_batch_workers <= 8:
            raise ValueError("commitment_batch_workers must be between 1 and 8")

    @property
    def is_active(self) -> bool:
        """Return whether any LLM stage should be attempted."""
        return self.enabled and self.mode != "rule_only"

    def with_cache_dir(self, cache_dir: Path | str | None) -> "LLMConfig":
        """Return a copy with cache_dir replaced; None keeps the current directory."""
        return replace(
            self,
            cache_dir=Path(cache_dir) if cache_dir is not None else self.cache_dir,
        )
