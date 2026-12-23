"""Command line interface for effectiveness evaluation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from effectiveness_eva.core import LLMClient, PipelineContext, WorkingMemory
from effectiveness_eva.core.llm import FIRST_TOKEN_FLOOR_SECONDS
from effectiveness_eva.core.proxy import configure_proxy_environment
from effectiveness_eva.stages.phase0_to_plan.runner import run_to_plan
from effectiveness_eva.core.logging_utils import EffectivenessLogFormatter, run_log

DEFAULT_SOURCE_CHARS = 480000


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run effectiveness evaluation pipeline.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--proposal", help="Path to proposal, report, or plan file.")
    inputs.add_argument("--paper", help="Evaluate one PDF through the production paper workflow.")
    parser.add_argument("--plan-only", action="store_true", help="Generate a proposal plan without assessing a paper.")
    parser.add_argument("--resume", action="store_true", help="Reuse compatible stage checkpoints in paper mode.")
    parser.add_argument("--reference-model", help="Independent original-experiment annotation model; defaults to --model.")
    parser.add_argument("--alignment-model", help="Independent plan comparison model; defaults to --model.")
    parser.add_argument("--max-source-chars", type=int, default=DEFAULT_SOURCE_CHARS, help="Explicit source character budget; oversize papers fail preflight.")
    parser.add_argument("--annotation-tokens", type=int, default=16000)
    parser.add_argument("--alignment-tokens", type=int, default=16000)
    parser.add_argument("--planning-tokens", type=int, default=24000)
    parser.add_argument("--idea-tokens", type=int, default=4000, help="Independent research idea extraction output budget.")
    parser.add_argument("--request-timeout", type=int, default=600, help="Model request timeout in seconds.")
    parser.add_argument("--reasoning-gate", action="store_true",
                        help="Paper modes: stream every answer and record its first-token time; the plan "
                             "judge re-requests answers that start without a reasoning pause.")
    parser.add_argument("--judge-first-token-floor", type=float, default=FIRST_TOKEN_FLOOR_SECONDS,
                        help="With --reasoning-gate: seconds the plan judge's first token must wait; 0 records "
                             "first tokens without re-requesting.")
    parser.add_argument("--output", default="output/effectiveness", help="Output directory.")
    parser.add_argument("--no-llm", action="store_true", help="Run deterministic stages only.")
    parser.add_argument("--model", help="LLM model name, or EFFECTIVENESS_MODEL/OPENAI_MODEL; default gpt-6-sol.")
    parser.add_argument("--api-key", help="LLM API key.")
    parser.add_argument("--base-url", help="OpenAI-compatible API URL, or OPENAI_BASE_URL.")
    parser.add_argument("--proxy-url", help="HTTP proxy URL for subprocess network access.")
    parser.add_argument("--no-proxy", action="store_true", help="Bypass environment and system proxies for this process.")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)
    if args.judge_first_token_floor < 0:
        parser.error("--judge-first-token-floor cannot be negative")

    console = logging.StreamHandler()
    console.setFormatter(EffectivenessLogFormatter(args.api_key))
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, handlers=[console])

    configure_proxy_environment(proxy_url=args.proxy_url, disabled=args.no_proxy)
    if args.paper:
        return _run_system_paper(args, parser)
    if args.resume:
        parser.error("--resume requires --paper")
    if min(args.planning_tokens, args.request_timeout) < 1:
        parser.error("Timeout and token budgets must be positive")
    proposal = Path(args.proposal).resolve()
    if not proposal.is_file():
        parser.error("Proposal file not found")
    output = Path(args.output).resolve()
    llm = None if args.no_llm else LLMClient(
        api_key=args.api_key, model=args.model, base_url=args.base_url,
        request_timeout_seconds=args.request_timeout, cache_dir=output / "llm_cache",
    )
    context = PipelineContext(proposal_path=proposal, output_dir=output, llm=llm,
                              allow_plan_fallback=args.no_llm, plan_max_tokens=args.planning_tokens)
    with run_log(output, EffectivenessLogFormatter(args.api_key)):
        wm = WorkingMemory()
        wm.start_phase("to_plan")
        run_to_plan(wm, context, output / "to_plan")
        wm.mark_checkpoint("to_plan")
        wm.save(output / "wm_state.json")
    return 0


def _judge_floor(args, judge: bool) -> float | None:
    """Only the judge waits for a reasoning pause, and only when its floor is positive."""
    return (args.judge_first_token_floor or None) if args.reasoning_gate and judge else None


def _run_system_paper(args, parser):
    from effectiveness_eva.paper_workflow import run_paper_assessment

    if args.no_llm or args.plan_only:
        parser.error("Paper assessment requires a model. Use --proposal for offline planning.")
    if min(args.request_timeout, args.max_source_chars, args.idea_tokens, args.planning_tokens,
           args.annotation_tokens, args.alignment_tokens) < 1:
        parser.error("Source, timeout and token budgets must be positive")
    output = Path(args.output).resolve()
    def client(role, model, judge=False):
        return LLMClient(api_key=args.api_key, base_url=args.base_url, model=model,
                         request_timeout_seconds=args.request_timeout, cache_dir=output / "llm_cache" / role,
                         stream=args.reasoning_gate, first_token_floor=_judge_floor(args, judge))
    with run_log(output, EffectivenessLogFormatter(args.api_key)):
        result = run_paper_assessment(Path(args.paper).resolve(), output,
            planning_client=client("planning", args.model),
            reference_client=client("author", args.reference_model or args.model),
            alignment_client=client("assessment", args.alignment_model or args.model, judge=True),
            resume=args.resume, idea_tokens=args.idea_tokens, planning_tokens=args.planning_tokens,
            annotation_tokens=args.annotation_tokens, alignment_tokens=args.alignment_tokens,
            max_source_chars=args.max_source_chars)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 130 if result["status"] == "paused" else 1


if __name__ == "__main__":
    raise SystemExit(main())
