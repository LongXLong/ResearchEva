"""HTTP entry points for composite scoring (reads only published module runs)."""
from __future__ import annotations
import json
import subprocess
import sys

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from .. import storage as s, runs as r
from . import store
from .aggregate import validate_weights
from .effectiveness import plan_requirements
from .report import render_markdown
from .constants import RULE_VERSION
from .service import config_signature, effective_config
from .sources import bind

router = APIRouter(prefix="/api")


def _summary(record: dict) -> dict:
    result = record.get("result") or {}
    total = result.get("total") or {}
    return {
        "id": record["id"], "task_id": record["task_id"], "status": record["status"], "job_status": record["status"],
        "created": record["created"], "updated": record["updated"], "error": record.get("error"),
        "rule_version": record.get("rule_version"), "source_fingerprint": record.get("source_fingerprint"),
        "source_runs": (record.get("config") or {}).get("source_runs"),
        "weights": (record.get("config") or {}).get("weights"),
        "total": {"formal_module_count": total.get("formal_module_count"), "module_statuses": total.get("module_statuses"), "status": total.get("status"), "score": total.get("score"),
                  "display": total.get("display"), "candidate_score": total.get("candidate_score"),
                  "candidate_display": total.get("candidate_display"), "prompt": total.get("prompt"),
                  "blockers": total.get("blockers"), "reasons": total.get("reasons")},
        "modules": {module: {"status": (result.get(module) or {}).get("status"),
                             "score": (result.get(module) or {}).get("score"),
                             "display": (result.get(module) or {}).get("display"),
                             "candidate_score": (result.get(module) or {}).get("candidate_score"),
                             "candidate_display": (result.get(module) or {}).get("candidate_display"),
                             "reasons": (result.get(module) or {}).get("reasons")}
                    for module in ("fidelity", "effectiveness", "novelty")},
        "paper": result.get("paper"),
        "input_sha256": result.get("input_sha256"),
        "scored_at": result.get("scored_at"),
    }


def _reconcile(task_id: str) -> None:
    import psutil
    for record in store.list_for_task(task_id):
        if record["status"] != "running":
            continue
        try:
            alive = bool(record.get("worker_pid")) and psutil.Process(record["worker_pid"]).is_running()
        except (psutil.Error, TypeError):
            alive = False
        if not alive:
            store.update(record["id"], status="interrupted", error="Scoring supervisor exited; artifacts retained. Create a new scoring record to retry")


@router.get("/evaluations/{tid}/scores")
def list_scores(tid: str):
    s.get_task(tid)
    _reconcile(tid)
    return {"items": [_summary(record) for record in store.list_for_task(tid)]}


@router.get("/evaluations/{tid}/scores/applicability")
def list_applicability(tid: str, source_run_id: str = ""):
    s.get_task(tid)
    return {"items": store.list_applicability(tid, source_run_id or None)}


@router.post("/evaluations/{tid}/scores/applicability")
def add_applicability(tid: str, body: dict):
    s.get_task(tid)
    run_id = str(body.get("source_run_id") or "").strip()
    requirement_id = str(body.get("requirement_id") or "").strip()
    decision = str(body.get("decision") or "").strip()
    if not run_id or not requirement_id:
        raise ValueError("source_run_id and requirement_id are required")
    run = r.get(run_id, tid)
    if run["module"] != "effectiveness" or run["mode"] != "paper":
        raise ValueError("Applicability review accepts only paper effectiveness runs")
    output = r.run_dir(run) / "output"
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    valid_ids = {str(item.get("experiment_id")) for item in plan_requirements(plan)}
    if requirement_id not in valid_ids:
        raise ValueError("Validation requirement does not belong to this effectiveness run")
    record = store.add_applicability(
        tid, source_run_id=run_id, requirement_id=requirement_id, decision=decision,
        reason=str(body.get("reason") or ""), evidence=str(body.get("evidence") or ""),
        reviewer=str(body.get("reviewer") or ""))
    return {"record": record, "items": store.list_applicability(tid, run_id)}


@router.get("/evaluations/{tid}/scores/{sid}")
def get_score(tid: str, sid: str):
    record = store.get(sid, tid)
    return record


@router.get("/evaluations/{tid}/scores/{sid}/report")
def score_report(tid: str, sid: str, format: str = "md"):
    record = store.get(sid, tid)
    result = record.get("result")
    if not result:
        raise HTTPException(409, "Scoring result not generated yet")
    if format == "json":
        return Response(json.dumps(result, ensure_ascii=False, indent=2), media_type="application/json")
    return Response(render_markdown(result), media_type="text/markdown")


@router.post("/evaluations/{tid}/scores")
def create_score(tid: str, body: dict):
    s.get_task(tid)
    source_runs = body.get("source_runs") or {}
    for module in ("fidelity", "effectiveness", "novelty"):
        if not str(source_runs.get(module) or "").strip():
            raise ValueError("Explicitly select all three source runs")
    weights = validate_weights(body.get("weights"))
    novelty = body.get("novelty") if isinstance(body.get("novelty"), dict) else {}
    config = {
        "source_runs": {module: str(source_runs[module]).strip() for module in ("fidelity", "effectiveness", "novelty")},
        "weights": weights,
        "novelty": {"credential_id": str(novelty.get("credential_id") or "").strip(),
                    "model": str(novelty.get("model") or "").strip()},
        "re_evaluate": body.get("re_evaluate") is True,
    }
    # Validate the explicit runs and their paper identities before creating a record.
    binding = bind(tid, config["source_runs"])
    config = effective_config(tid, config)
    signature = config_signature(config)
    config["config_signature"] = signature
    if not config["re_evaluate"]:
        existing = store.latest_reusable(tid, source_fingerprint=binding["source_fingerprint"],
                                         config_signature=signature, rule_version=RULE_VERSION)
        if existing:
            return {"reused": True, "record": existing, "summary": _summary(existing)}
    record = store.create(tid, config, source_fingerprint=binding["source_fingerprint"],
                          rule_version=RULE_VERSION)
    directory = store.output_dir(tid, record["id"])
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with (directory / "worker.log").open("ab") as log:
            subprocess.Popen([sys.executable, "-m", "research_eva.scoring.worker", record["id"]],
                             cwd=str(s.task_dir(tid)), env=r.environment(), stdout=log, stderr=log,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as exc:
        store.update(record["id"], status="failed", error="Scoring worker failed to start: " + str(exc))
        raise HTTPException(500, "Scoring worker failed to start")
    return {"reused": False, "record": store.get(record["id"], tid), "summary": _summary(store.get(record["id"], tid))}
