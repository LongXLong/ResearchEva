"""Command line interface for effectiveness evaluation."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from effectiveness_eva.core import LLMClient, Pipeline, PipelineContext
from effectiveness_eva.core.llm import FIRST_TOKEN_FLOOR_SECONDS
from effectiveness_eva.core.proxy import configure_proxy_environment
from effectiveness_eva.core.workspace import prepare_isolated_workspace
from effectiveness_eva.stages import STAGE_ORDER
from effectiveness_eva.paper_evaluation import DEFAULT_SOURCE_CHARS
from effectiveness_eva.core.logging_utils import EffectivenessLogFormatter, public_log_text, run_log

HIDDEN_OPTIONS = ("--api-key", "--base-url", "--proxy-url")


def _code_version() -> dict:
    """Commit and working-tree state of the code that produced a run."""
    root = Path(__file__).resolve().parents[2]
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                                  timeout=10, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    changes = git("status", "--porcelain", "--", "src", "long_term_memory")
    return {"git_commit": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_code_changes": None if changes is None else bool(changes)}


def _public_command(argv: list[str]) -> list[str]:
    command, hide_next = [], False
    for item in argv:
        if hide_next:
            command.append("[redacted]")
        elif item.startswith(tuple(f"{option}=" for option in HIDDEN_OPTIONS)):
            command.append(item.split("=", 1)[0] + "=[redacted]")
        else:
            command.append(item)
        hide_next = not hide_next and item in HIDDEN_OPTIONS
    return command


def _trail(output: Path, **record) -> None:
    """Append one event to the run's invocation history; it is never rewritten."""
    output.mkdir(parents=True, exist_ok=True)
    record = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), **record}
    with (output / "invocations.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run effectiveness evaluation pipeline.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--proposal", help="Path to proposal, report, or plan file.")
    inputs.add_argument("--paper", help="Evaluate one PDF through the production paper workflow.")
    inputs.add_argument("--paper-manifest", help="Raw PDF manifest for preparation, or prepared manifest for evaluation.")
    parser.add_argument("--code-root", help="Implementation root, required for code/execution stages.")
    parser.add_argument("--plan-only", action="store_true", help="Run only proposal-to-plan, without a code repository.")
    parser.add_argument("--experiment-e3", action="store_true", help="Run E3: use author experiments as the external reference for generated plans.")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare E3 research boundaries locally, without model calls.")
    parser.add_argument("--validate-only", action="store_true", help="Check prepared paper materials locally, without model calls.")
    parser.add_argument("--materials-dir", help="Material output directory; without --prepare-only, prepare and evaluate each paper in sequence.")
    parser.add_argument("--selection-map", help="Reviewed PDF paragraph boundary annotations.")
    parser.add_argument("--resume", action="store_true", help="Reuse validated compatible papers and stages; recompute failed or changed stages.")
    parser.add_argument("--workers", type=int, default=1, help="E3 papers evaluated concurrently from a prepared manifest.")
    parser.add_argument("--reference-only", action="store_true", help="E3: annotate original experiments and screen eligibility only; later runs reuse them with --resume.")
    parser.add_argument("--summary-only", action="store_true", help="E3: rebuild the summary of every manifest paper from saved results, without model calls.")
    parser.add_argument("--limit", type=int, help="Evaluate the first N papers.")
    parser.add_argument("--paper-id", action="append", help="Evaluate specific stable paper IDs; repeatable.")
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
    parser.add_argument("--data-roots", nargs="*", default=[], help="Optional dataset or baseline roots.")
    parser.add_argument("--output", default="output/effectiveness", help="Output directory.")
    parser.add_argument("--workspace-root", help="Workspace directory. Defaults to <output>/workspace.")
    parser.add_argument("--no-isolated-workspace", action="store_true", help="Use code-root directly.")
    parser.add_argument("--no-llm", action="store_true", help="Run deterministic stages only.")
    parser.add_argument("--model", help="LLM model name, or EFFECTIVENESS_MODEL/OPENAI_MODEL; default gpt-6-sol.")
    parser.add_argument("--api-key", help="LLM API key.")
    parser.add_argument("--base-url", help="OpenAI-compatible API URL, or OPENAI_BASE_URL.")
    parser.add_argument("--proxy-url", help="HTTP proxy URL for subprocess network access.")
    parser.add_argument("--no-proxy", action="store_true", help="Bypass environment and system proxies for this process.")
    parser.add_argument("--force", action="store_true", help="Force rerun completed phases.")
    parser.add_argument("--start-from", help="Start from a specific phase.")
    parser.add_argument("--stop-after", help="Stop after a specific phase.")
    parser.add_argument("--phase", help="Run one phase only.")
    parser.add_argument("--sandbox-type", default="subprocess", choices=["subprocess", "docker"])
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)
    if args.judge_first_token_floor < 0:
        parser.error("--judge-first-token-floor cannot be negative")

    console = logging.StreamHandler()
    console.setFormatter(EffectivenessLogFormatter(args.api_key))
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, handlers=[console])

    configure_proxy_environment(proxy_url=args.proxy_url, disabled=args.no_proxy)
    if args.paper or args.paper_manifest:
        return _run_papers(args, parser, list(sys.argv[1:] if argv is None else argv))
    if (args.experiment_e3 or args.prepare_only or args.validate_only or args.resume or args.selection_map
            or args.reference_only or args.workers != 1):
        parser.error("Paper preparation/resume options require --paper or --paper-manifest")
    stage_order = _select_stage_order(args.phase, args.start_from, args.stop_after)
    if args.plan_only:
        if args.phase or args.start_from or args.stop_after:
            parser.error("--plan-only defines the to_plan stage; omit other stage selectors")
        stage_order = [STAGE_ORDER[0]]
    needs_code = any(name != "to_plan" for name, _ in stage_order)
    if needs_code and not args.code_root:
        parser.error("Selected stages require --code-root; proposal-only planning supports --plan-only")
    proposal_path = Path(args.proposal).resolve()
    source_code_root = Path(args.code_root).resolve() if args.code_root else None
    output_dir = Path(args.output).resolve()
    if not proposal_path.exists():
        raise FileNotFoundError(f"proposal not found: {proposal_path}")
    if source_code_root and not source_code_root.exists():
        raise FileNotFoundError(f"code root not found: {source_code_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    workspace_root = Path(args.workspace_root).resolve() if args.workspace_root else output_dir / "workspace"
    if not needs_code or args.no_isolated_workspace:
        code_root = source_code_root
        active_workspace_root = None
    else:
        code_root = prepare_isolated_workspace(
            source_code_root=source_code_root,
            output_dir=output_dir,
            workspace_root=workspace_root,
            force=args.force,
        )
        active_workspace_root = workspace_root

    llm = None
    if not args.no_llm:
        llm_kwargs = {"model": args.model, "base_url": args.base_url,
                      "request_timeout_seconds": args.request_timeout,
                      "cache_dir": output_dir / "llm_cache"}
        if args.api_key:
            llm_kwargs["api_key"] = args.api_key
        llm = LLMClient(**llm_kwargs)

    ctx = PipelineContext(
        proposal_path=proposal_path,
        code_root=code_root,
        source_code_root=source_code_root,
        workspace_root=active_workspace_root,
        isolate_workspace=needs_code and not args.no_isolated_workspace,
        data_roots=[Path(item).resolve() for item in args.data_roots],
        output_dir=output_dir,
        llm=llm,
        force=args.force,
        resume_existing_state=bool(args.start_from),
        sandbox_type=args.sandbox_type,
        max_retries=args.max_retries,
        timeout_seconds=args.timeout,
        plan_max_tokens=args.planning_tokens,
    )
    Pipeline(ctx).run(stage_order=stage_order)
    return 0


def _run_papers(args, parser: argparse.ArgumentParser, command: list[str]) -> int:
    from effectiveness_eva.paper_materials import atomic_json, prepare_papers
    from effectiveness_eva.paper_evaluation import rebuild_summary, run_paper_batch, validate_materials

    if not args.experiment_e3:
        if (args.paper_manifest or args.prepare_only or args.validate_only or args.selection_map or args.materials_dir
                or args.reference_only or args.summary_only or args.workers != 1):
            parser.error("Dataset material operations require --experiment-e3; normal assessment uses --paper")
        return _run_system_paper(args, parser)

    if args.phase or args.start_from or args.stop_after or args.plan_only or args.code_root or args.force:
        parser.error("Paper mode uses per-paper tasks and validated stage checkpoints; omit legacy code/stage flags")
    if args.prepare_only and args.validate_only:
        parser.error("Select one local operation: --prepare-only or --validate-only")
    if min(args.request_timeout, args.max_source_chars, args.idea_tokens, args.annotation_tokens, args.alignment_tokens,
           args.planning_tokens, args.workers) < 1:
        parser.error("Timeout, worker and token/source budgets must be positive")
    if args.workers > 1 and (args.materials_dir or args.paper):
        parser.error("--workers above 1 reads a prepared manifest: run --prepare-only first, then pass its manifest without --materials-dir")
    materials_dir = Path(args.materials_dir or (Path(args.output) / "materials")).resolve()
    manifest = Path(args.paper_manifest).resolve() if args.paper_manifest else None
    if args.paper:
        import hashlib
        pdf = Path(args.paper).resolve()
        paper_id = "paper_" + hashlib.sha256(pdf.read_bytes()).hexdigest()[:16]
        manifest = materials_dir / "source_manifest.json"
        atomic_json(manifest, {"papers": [{"paper_id": paper_id, "paper_pdf": str(pdf)}]})
    if args.prepare_only:
        with run_log(materials_dir, EffectivenessLogFormatter(args.api_key)):
            report = prepare_papers(manifest, materials_dir,
                                    Path(args.selection_map).resolve() if args.selection_map else None,
                                    limit=args.limit, paper_ids=args.paper_id)
        print(json.dumps({**report, "manifest": str(materials_dir / "manifest.json")}, ensure_ascii=False, indent=2))
        return 0
    if args.validate_only:
        report = validate_materials(manifest, max_source_chars=args.max_source_chars)
        print(json.dumps({k: v for k, v in report.items() if k != "source_sizes"}, ensure_ascii=False, indent=2))
        return 0
    if args.summary_only:
        report = rebuild_summary(manifest, Path(args.output).resolve())
        print(json.dumps({key: report[key] for key in ("status", "case_count", "completed_count", "excluded_count",
                                                        "failed_count", "consistency")}, ensure_ascii=False, indent=2))
        return 0
    if args.no_llm:
        parser.error("Use --prepare-only for local checks; paper evaluation requires model calls")
    output = Path(args.output).resolve()

    def client(role: str, model: str | None, judge: bool = False) -> LLMClient:
        # Only the judge's verdicts depend on which relay backend answers.
        return LLMClient(api_key=args.api_key, base_url=args.base_url, model=model,
                         request_timeout_seconds=args.request_timeout,
                         cache_dir=output / "llm_cache" / role, stream=args.reasoning_gate,
                         first_token_floor=_judge_floor(args, judge))

    integrated = bool(args.materials_dir or args.paper)
    _trail(output, event="start", command=_public_command(command), **_code_version())
    try:
        with run_log(output, EffectivenessLogFormatter(args.api_key)):
            report = run_paper_batch(manifest, output,
                planning_client=client("planning", args.model),
                reference_client=client("reference", args.reference_model or args.model),
                alignment_client=client("alignment", args.alignment_model or args.model, judge=True),
                resume=args.resume, limit=args.limit, paper_ids=args.paper_id,
                max_source_chars=args.max_source_chars, annotation_tokens=args.annotation_tokens,
                alignment_tokens=args.alignment_tokens, planning_tokens=args.planning_tokens, idea_tokens=args.idea_tokens,
                materials_dir=materials_dir if integrated else None,
                selection_map=Path(args.selection_map).resolve() if args.selection_map else None,
                workers=args.workers, reference_only=args.reference_only)
    except BaseException as exc:
        _trail(output, event="finish", status="error",
               error=public_log_text(f"{type(exc).__name__}: {exc}", args.api_key or ""))
        raise
    _trail(output, event="finish", status=report["status"], ok=report["ok"],
           **{key: report[key] for key in ("case_count", "completed_count", "excluded_count", "failed_count")})
    print(json.dumps({"ok": report["ok"], "status": report["status"],
                      "case_count": report["case_count"], "completed_count": report["completed_count"],
                      "excluded_count": report["excluded_count"], "failed_count": report["failed_count"],
                      "output_dir": str(output), "summary": str(output / "summary.json")}, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 130 if report["status"] == "paused" else 1


def _judge_floor(args, judge: bool) -> float | None:
    """Only the judge waits for a reasoning pause, and only when its floor is positive."""
    return (args.judge_first_token_floor or None) if args.reasoning_gate and judge else None


def _run_system_paper(args, parser):
    from effectiveness_eva.paper_workflow import run_paper_assessment

    if args.no_llm or args.phase or args.start_from or args.stop_after or args.plan_only or args.code_root or args.force:
        parser.error("Paper assessment requires model tasks; code execution uses the existing --proposal pipeline")
    if args.limit is not None or args.paper_id:
        parser.error("Batch selectors require --experiment-e3")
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


def _select_stage_order(
    phase: str | None,
    start_from: str | None,
    stop_after: str | None,
) -> list[tuple[str, object]]:
    phase_names = [name for name, _runner in STAGE_ORDER]
    if phase:
        if phase not in phase_names:
            raise ValueError(f"unknown phase: {phase}")
        return [(name, runner) for name, runner in STAGE_ORDER if name == phase]

    start_idx = phase_names.index(start_from) if start_from else 0
    stop_idx = phase_names.index(stop_after) if stop_after else len(STAGE_ORDER) - 1
    if stop_idx < start_idx:
        raise ValueError("stop phase comes before start phase")
    return list(STAGE_ORDER[start_idx:stop_idx + 1])


if __name__ == "__main__":
    raise SystemExit(main())
