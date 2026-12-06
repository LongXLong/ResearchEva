"""CLI for source-based system functionality and workflow verification."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from fidelity_eva.llm.cache import PromptCache
from fidelity_eva.llm.client import LLMCallError
from fidelity_eva.llm.config import LLMConfig
from fidelity_eva.progress import NullProgress, ProgressReporter
from fidelity_eva.system_fidelity import system_result_to_dict
from fidelity_eva.system_pipeline import run_system_fidelity_analysis, write_system_fidelity_outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify paper-described system functions and workflows against repository source."
        )
    )
    parser.add_argument("--paper", default=None, help="Path to paper, report, proposal, or algorithm markdown/text.")
    parser.add_argument("--paper-artifact", default=None,
                        help="Use final paper_extraction.json functions, blocks and commitments without re-extraction.")
    parser.add_argument("--retrieval-mode", choices=("agent", "legacy"), default="agent",
                        help="Bounded commitment-directed search, or the previous corroboration policy.")
    parser.add_argument("--retrieval-max-rounds", type=_positive_page_count, default=2)
    parser.add_argument("--retrieval-max-actions", type=_positive_page_count, default=8)
    parser.add_argument("--retrieval-input-tokens", type=_positive_page_count, default=120_000)
    parser.add_argument("--followup-input-tokens", type=_positive_page_count, default=1_500_000,
                        help="Input allowance shared by one block's corroboration follow-ups; "
                             "a case with many unconfirmed commitments exhausts it and stays incomplete")
    parser.add_argument("--block-review-granularity", choices=("commitment", "block"), default="commitment",
                        help="Review related commitments in bounded batches (strict agent mode), or whole blocks.")
    # The block review's per-request input cap also decides the commitment batch cap
    # (see FidelityConfig), so both stages need one knob. Measured on four runs, a
    # 40,000 cap left the review of whole blocks unfinished on repositories with
    # large candidate sets: SCOPE completed 18 of 25 required tasks, GimmBO 33 of 41,
    # and the run then reported as incomplete. The blocks that were never reviewed
    # were the ones carrying the reported gaps, so those gaps were artefacts of the
    # cap rather than findings.
    parser.add_argument("--block-review-input-tokens", type=_positive_page_count, default=40_000,
                        help="Per-request input cap for one block review (default: 40000); "
                             "also the default for --commitment-batch-input-tokens")
    parser.add_argument("--commitment-batch-input-tokens", type=_positive_page_count, default=None,
                        help="Explicit per-request input cap; defaults to the block review input budget")
    parser.add_argument("--commitment-batch-max-commitments", type=_positive_page_count, default=2)
    parser.add_argument("--commitment-batch-max-candidates", type=_positive_page_count, default=16)
    parser.add_argument("--commitment-batch-workers", type=_bounded_worker_count, default=2)
    parser.add_argument("--code-root", default=None, help="Path to the implementation repository.")
    parser.add_argument("--paper-only", action="store_true",
                        help="Extract and ground paper capabilities through final blocks, without reading implementation code.")
    parser.add_argument("--output", default="output/fidelity", help="Output directory for the selected analysis artifacts.")
    parser.add_argument("--checkpoint-dir", default=None,
                        help="Durable stage and task state (default: OUTPUT/.checkpoints).")
    parser.add_argument("--resume", action="store_true",
                        help="Resume the same checkpoint run, inputs, settings and remaining budget.")
    parser.add_argument("--no-checkpoints", action="store_true", help="Disable durable stage snapshots.")
    parser.add_argument("--no-report", action="store_true",
                        help="Write structured JSON but skip the Markdown report.")
    parser.add_argument("--max-pages", type=_positive_page_count, default=None,
                        help=(
                            "For PDF papers, extract at most the first N pages "
                            "(default: 20); other formats are read in full."
                        ))
    parser.add_argument("--print-json", action="store_true",
                        help="Print the selected analysis result JSON to stdout instead of the run summary.")
    parser.add_argument("--quiet", action="store_true",
                        help="Disable per-stage progress logging on stderr.")
    parser.add_argument("--llm-provider", default="openai_compat",
                        help="LLM transport provider. Reserved for future model integration.")
    parser.add_argument("--llm-model", default="gpt-6-luna",
                        help="Model name passed to the LLM endpoint.")
    parser.add_argument("--llm-base-url", default="https://api.gpt.ge/v1/",
                        help="OpenAI-compatible base URL, e.g. an internal gateway.")
    parser.add_argument("--llm-api-key-env", default="OPENAI_API_KEY",
                        help="Environment variable containing the API key.")
    parser.add_argument("--llm-extra-body", default=None,
                        help=(
                            "JSON object merged into every chat-completions payload, "
                            'e.g. \'{"enable_thinking": false}\'. Cannot override fields '
                            "the client sets (model, messages, stream, temperature, "
                            "max_tokens, response_format, stream_options)."
                        ))
    parser.add_argument("--cache-dir", default=None,
                        help="Request cache for recovery (default: OUTPUT/.llm-cache).")
    parser.add_argument("--cache-mode", choices=("reuse", "refresh", "off"), default="reuse",
                        help="reuse existing responses; refresh in a new run namespace; off disables disk cache.")
    parser.add_argument("--review-mode", choices=("presence", "consistency"), default="presence",
                        help="presence reviews coarse capabilities; consistency adds scoped behavior and workflow checks.")
    parser.add_argument("--clear-failed-cache", action="store_true",
                        help=(
                            "Delete negative cache entries in --cache-dir before "
                            "running, so inputs that previously failed are retried."
                        ))
    parser.add_argument("--llm-timeout", type=_positive_seconds, default=300.0,
                        help="Wait before starting a racing copy for non-streaming requests (default: 300 seconds).")
    parser.add_argument("--llm-max-retries", type=int, default=2,
                        help="Number of LLM request retries.")
    stream_options = parser.add_mutually_exclusive_group()
    stream_options.add_argument("--llm-stream", dest="no_llm_stream", action="store_false",
                                help="Enable streaming responses (default: buffered JSON).")
    stream_options.add_argument("--no-llm-stream", action="store_true",
                                help="Use buffered JSON responses (default).")
    parser.set_defaults(no_llm_stream=True)
    parser.add_argument("--no-stream-usage", action="store_true",
                        help="Omit stream_options for gateways that reject include_usage.")
    parser.add_argument("--llm-stream-idle-timeout", type=_positive_seconds, default=120.0,
                        help="Maximum stream read inactivity in seconds (default: 120).")
    parser.add_argument("--llm-total-timeout", type=_positive_seconds, default=900.0,
                        help="Logical request deadline including retries in seconds (default: 900).")
    parser.add_argument("--max-total-tokens", type=_positive_page_count, default=None,
                        help="Whole-run cap on input plus output tokens; the run stops asking once it is spent.")
    parser.add_argument("--max-output-tokens", type=_positive_page_count, default=None,
                        help="Whole-run cap on generated output tokens only.")
    parser.add_argument("--run-deadline-seconds", type=_positive_seconds, default=None,
                        help="Optional whole-run LLM deadline including in-flight requests (default: no limit).")
    args = parser.parse_args(argv)

    output_dir = Path(args.output).resolve()
    if args.cache_dir is None:
        args.cache_dir = str(output_dir / ".llm-cache")
    if not args.paper or (not args.paper_only and not args.code_root):
        parser.error("--paper is required" if args.paper_only else "--paper and --code-root are required")
    paper_path = Path(args.paper).resolve() if args.paper else None
    code_root = Path(args.code_root).resolve() if args.code_root and not args.paper_only else None
    if paper_path is not None and not paper_path.exists():
        parser.error(f"paper path does not exist: {paper_path}")
    if code_root is not None and (not code_root.exists() or not code_root.is_dir()):
        parser.error(f"code root does not exist or is not a directory: {code_root}")

    llm_config = _build_llm_config(args)
    if not args.quiet:
        mode = "paper_only" if args.paper_only else "system_fidelity"
        print(f"analysis={mode} source={Path(__file__).resolve()}", file=sys.stderr)
    if args.clear_failed_cache:
        if llm_config.cache_mode != "reuse":
            print("--clear-failed-cache ignored: only reuse mode reads the existing cache", file=sys.stderr)
        elif llm_config.cache_dir is None:
            print(
                "--clear-failed-cache ignored: --cache-dir is not set",
                file=sys.stderr,
            )
        else:
            cleared = PromptCache(llm_config.cache_dir).clear_failures()
            print(f"cleared {cleared} negative cache entries", file=sys.stderr)
    progress: ProgressReporter | NullProgress = (
        NullProgress() if args.quiet else ProgressReporter()
    )

    try:
        if args.resume and args.no_checkpoints:
            raise ValueError("--resume cannot be used with --no-checkpoints")
        if args.paper_only:
            if args.paper_artifact:
                raise ValueError('--paper-artifact cannot be combined with --paper-only')
            if args.resume:
                raise ValueError('paper-only runs do not support --resume; use a new output and explicit cache settings')
            from fidelity_eva.paper_pipeline import run_paper_extraction
            paper_result = run_paper_extraction(paper_path, llm_config, output_dir, max_pages=args.max_pages)
            progress.finish()
            print(json.dumps(paper_result if args.print_json else {
                'analysis_mode': 'paper_only', 'execution_complete': paper_result['execution_complete'],
                'block_coverage_complete': paper_result['block_coverage_complete'],
                'grounding_complete': paper_result['grounding_complete'],
                'quality_status': paper_result['quality_status'],
                'paper_functions': paper_result['function_count'], 'paper_blocks': paper_result['block_count'],
                'result': str(output_dir / 'paper_extraction.json'),
            }, ensure_ascii=False, indent=2))
            return 0 if paper_result['execution_complete'] else 2
        result = run_system_fidelity_analysis(
            paper_path,
            code_root,
            llm_config,
            max_pages=args.max_pages,
            progress=progress,
            checkpoint_dir=None if args.no_checkpoints else Path(args.checkpoint_dir or output_dir / ".checkpoints"),
            resume=args.resume,
            **({"paper_artifact": args.paper_artifact} if args.paper_artifact else {}),
        )
        paths = write_system_fidelity_outputs(
            result,
            output_dir,
            write_report=not args.no_report,
        )
    except (LLMCallError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if isinstance(exc, LLMCallError):
            if not args.no_checkpoints:
                message = "Use the same inputs and settings with --resume to restore stage state and the remaining budget."
            elif llm_config.cache_mode == "off" or llm_config.cache_dir is None:
                message = "Disk response caching is disabled; a rerun sends new requests."
            elif llm_config.cache_mode == "refresh":
                message = (
                    f"Completed responses are isolated under {llm_config.cache_dir / '.runs'}. "
                    "Rerunning refresh starts a new namespace; to recover one, use reuse with --cache-dir pointing to that namespace."
                )
            else:
                message = (
                    f"Completed requests are cached in {llm_config.cache_dir}. "
                    "Rerun the same command to reuse them; interrupted streams are not accepted as results."
                )
            print(message, file=sys.stderr)
        return 2
    progress.finish()
    if args.print_json:
        print(json.dumps(system_result_to_dict(result), ensure_ascii=False, indent=2))
        return 0
    function_statuses = sorted({item.status for item in result.function_mappings})
    flow_statuses = sorted({item.status for item in result.flow_mappings})
    print(json.dumps({
        "ok": True,
        "analysis_mode": "system_fidelity",
        "review_mode": args.review_mode,
        "behavior_statuses": dict(Counter(item.semantic_status for item in result.function_mappings)),
        "paper_functions": len(result.paper_system.functions),
        "paper_relations": len(result.paper_system.relations),
        "function_mappings": {status: sum(item.status == status for item in result.function_mappings) for status in function_statuses},
        "flow_mappings": {status: sum(item.status == status for item in result.flow_mappings) for status in flow_statuses},
        "paths": paths,
        "run_metadata": result.run_metadata,
    }, ensure_ascii=False, indent=2))
    return 0



def _build_llm_config(args: argparse.Namespace) -> LLMConfig:
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else None
    extra_body = None
    if getattr(args, "llm_extra_body", None):
        try:
            extra_body = json.loads(args.llm_extra_body)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--llm-extra-body is not valid JSON: {exc}")
        if not isinstance(extra_body, dict):
            raise SystemExit("--llm-extra-body must be a JSON object")
    return LLMConfig(
        mode="llm_enhance",
        provider=args.llm_provider,
        model=args.llm_model,
        base_url=args.llm_base_url,
        api_key_env=args.llm_api_key_env,
        extra_request_body=extra_body,
        timeout_seconds=args.llm_timeout,
        max_retries=args.llm_max_retries,
        temperature=0.0,
        stream=not args.no_llm_stream,
        stream_include_usage=not args.no_stream_usage,
        stream_idle_timeout_seconds=args.llm_stream_idle_timeout,
        request_total_timeout_seconds=args.llm_total_timeout,
        max_total_tokens=args.max_total_tokens,
        max_output_tokens_total=args.max_output_tokens,
        run_deadline_seconds=args.run_deadline_seconds,
        cache_dir=cache_dir,
        cache_mode=getattr(args, "cache_mode", "reuse"),
        block_review=True,
        detailed_review=getattr(args, "review_mode", "presence") == "consistency",
        function_merge_review=True,
        # Model-driven material selection is part of the default flow, not a deep
        # review option, and it runs on both retrieval paths. It was bound to the
        # consistency mode, so every presence run skipped it and candidate
        # discovery was lexical only -- measured across the paper corpus the
        # review then saw about 4% of the indexed symbols, and a capability whose
        # implementation shares no spelling with the claim came back recorded as
        # missing. Selection only chooses what to read; reading goes through the
        # source retriever and judging stays behind the evidence contracts.
        llm_corroboration=True,
        retrieval_mode=getattr(args, "retrieval_mode", "agent"),
        retrieval_max_rounds=getattr(args, "retrieval_max_rounds", 2),
        retrieval_max_actions=getattr(args, "retrieval_max_actions", 8),
        retrieval_input_tokens=getattr(args, "retrieval_input_tokens", 120_000),
        block_review_input_tokens=getattr(args, "block_review_input_tokens", 40_000),
        followup_input_tokens=getattr(args, "followup_input_tokens", 1_500_000),
        commitment_batch_review=getattr(args, "block_review_granularity", "commitment") == "commitment",
        commitment_batch_input_tokens=getattr(args, "commitment_batch_input_tokens", None),
        commitment_batch_max_commitments=getattr(args, "commitment_batch_max_commitments", 2),
        commitment_batch_max_candidates=getattr(args, "commitment_batch_max_candidates", 16),
        commitment_batch_workers=getattr(args, "commitment_batch_workers", 2),
        enabled=True,
    )


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("timeout must be a positive finite number") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("timeout must be a positive finite number")
    return seconds


def _positive_page_count(value: str) -> int:
    """Parse the PDF page limit while rejecting slicing-ambiguous values."""
    try:
        pages = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("max-pages must be a positive integer") from exc
    if pages < 1:
        raise argparse.ArgumentTypeError("max-pages must be a positive integer")
    return pages


def _bounded_worker_count(value: str) -> int:
    workers = _positive_page_count(value)
    if workers > 8:
        raise argparse.ArgumentTypeError("commitment-batch-workers must be between 1 and 8")
    return workers


if __name__ == "__main__":
    raise SystemExit(main())
