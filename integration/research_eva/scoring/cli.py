"""Standalone offline entry point for composite scoring.

Examples:
  python -m research_eva.scoring.cli --task TASK --fidelity-run R1 \
      --effectiveness-run R2 --novelty-run R3 --out score.json
"""
from __future__ import annotations
import argparse
import json
import os
import sys

from . import store
from .aggregate import validate_weights
from .service import LazyNoveltyJudge, compute, effective_config, error_result, novelty_model_binding
from .report import render_markdown
from .sources import bind
from .util import public_error


def _weights(value: str) -> dict:
    parts = [part.strip() for part in str(value).split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Weights must use F,E,N format, e.g. 0.3333333333,0.3333333333,0.3333333334")
    return validate_weights({"fidelity": float(parts[0]), "effectiveness": float(parts[1]), "novelty": float(parts[2])})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate composite scores from completed three-module artifacts")
    parser.add_argument("--task", required=True, help="Task ID")
    parser.add_argument("--fidelity-run", required=True)
    parser.add_argument("--effectiveness-run", required=True)
    parser.add_argument("--novelty-run", required=True)
    parser.add_argument("--weights", type=_weights, default=None, help="F,E,N; positive and summing to 1")
    parser.add_argument("--novelty-credential", default="", help="Saved model credential ID")
    parser.add_argument("--novelty-model", default="", help="Novelty scoring model; leave empty for service default")
    parser.add_argument("--novelty-base-url", default="", help="Offline endpoint override")
    parser.add_argument("--novelty-api-key-env", default="", help="Read the key from this environment variable; never put the key on the command line")
    parser.add_argument("--out", default="", help="Output JSON path")
    parser.add_argument("--markdown", default="", help="Output Markdown report path")
    parser.add_argument("--save-record", action="store_true", help="Also save a workbench scoring record")
    args = parser.parse_args(argv)

    store.init()
    weights = args.weights or validate_weights(None)
    config = {
        "source_runs": {"fidelity": args.fidelity_run, "effectiveness": args.effectiveness_run,
                        "novelty": args.novelty_run},
        "weights": weights,
        "novelty": {"credential_id": args.novelty_credential, "model": args.novelty_model},
    }
    override = None
    if args.novelty_base_url or args.novelty_api_key_env:
        key = os.environ.get(args.novelty_api_key_env, "") if args.novelty_api_key_env else ""
        override = {"base_url": args.novelty_base_url,
                    "model": args.novelty_model,
                    "api_key": key}
    try:
        binding = bind(args.task, config["source_runs"])
        config = effective_config(args.task, config)
        if override:
            config["model_binding"] = novelty_model_binding(args.task, config, override=override)
        judge = LazyNoveltyJudge(config["novelty"], override=override,
                                 frozen_binding=config["model_binding"])
        result = compute(args.task, config, judge=judge)
    except Exception as exc:
        result = error_result(args.task, config, exc)
    markdown = render_markdown(result)
    if args.save_record:
        if result.get("config_signature"):
            config = {**config, "config_signature": result["config_signature"]}
        record = store.create(args.task, config, source_fingerprint=result.get("source_fingerprint") or "",
                              rule_version=result.get("rule_version") or "")
        result["score_id"] = record["id"]
        store.write_result(args.task, record["id"], result, markdown)
        store.update(record["id"], status="completed" if "error" not in result else "failed",
                     result=json.dumps(result, ensure_ascii=False), error=result.get("error", ""))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as handle:
            handle.write(markdown)
    if not args.out and not args.markdown:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("error"):
        print("Scoring failed: " + result["error"], file=sys.stderr)
        return 1
    total = result.get("total") or {}
    print(f"Total status={total.get('status')} formal={total.get('score')} candidate={total.get('candidate_score')}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
