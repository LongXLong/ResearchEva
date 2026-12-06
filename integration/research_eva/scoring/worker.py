"""Background worker for one persisted score record."""
from __future__ import annotations
import os
import sys

from .. import storage as s
from . import store
from .report import render_markdown
from .service import LazyNoveltyJudge, compute, error_result
from .util import public_error


def main(score_id: str) -> int:
    store.init()
    record = store.get(score_id)
    config = record.get("config") or {}
    store.update(score_id, status="running", worker_pid=os.getpid())
    try:
        judge = LazyNoveltyJudge(config.get("novelty") or {}, frozen_binding=config.get("model_binding"))
        result = compute(record["task_id"], config, judge=judge)
        result["score_id"] = score_id
        debug = (result.get("novelty") or {}).pop("_novelty_debug", None)
        if debug is not None:
            directory = store.output_dir(record["task_id"], score_id)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "novelty_debug.json").write_text(__import__("json").dumps(debug, ensure_ascii=False, indent=2), encoding="utf-8")
        markdown = render_markdown(result)
        store.write_result(record["task_id"], score_id, result, markdown)
        store.update(score_id, status="completed", result=__import__("json").dumps(result, ensure_ascii=False),
                     error="", worker_pid=None)
        return 0
    except Exception as exc:  # infrastructure or validation error, recorded explicitly
        result = error_result(record["task_id"], config, exc)
        result["score_id"] = score_id
        try:
            store.write_result(record["task_id"], score_id, result, render_markdown(result))
        except Exception:
            pass
        store.update(score_id, status="failed", result=__import__("json").dumps(result, ensure_ascii=False),
                     error=public_error(exc), worker_pid=None)
        return 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m research_eva.scoring.worker <score_id>", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
