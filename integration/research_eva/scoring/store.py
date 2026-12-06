"""Append-only score records and manual effectiveness applicability reviews."""
from __future__ import annotations
import json
from uuid import uuid4

from .. import storage as s

SCHEMA = """
CREATE TABLE IF NOT EXISTS composite_scores (
  id TEXT PRIMARY KEY, task_id TEXT NOT NULL, status TEXT NOT NULL,
  created TEXT, updated TEXT, config TEXT, result TEXT, error TEXT DEFAULT '',
  worker_pid INTEGER, worker_birth REAL, rule_version TEXT, source_fingerprint TEXT
);
CREATE INDEX IF NOT EXISTS composite_scores_by_task ON composite_scores(task_id, created);
CREATE TABLE IF NOT EXISTS score_applicability (
  id TEXT PRIMARY KEY, task_id TEXT NOT NULL, source_run_id TEXT NOT NULL,
  requirement_id TEXT NOT NULL, decision TEXT NOT NULL, reason TEXT NOT NULL,
  evidence TEXT, reviewer TEXT NOT NULL, created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS applicability_by_run ON score_applicability(source_run_id, requirement_id, created);
"""


def init() -> None:
    with s.connect() as db:
        db.executescript(SCHEMA)


def _row(row) -> dict | None:
    if row is None:
        return None
    value = dict(row)
    for key in ("config", "result"):
        if value.get(key):
            try:
                value[key] = json.loads(value[key])
            except json.JSONDecodeError:
                value[key] = {} if key == "config" else None
    return value


def create(task_id: str, config: dict, *, source_fingerprint: str, rule_version: str) -> dict:
    rid = uuid4().hex
    stamp = s.now()
    with s.connect() as db:
        db.execute("""INSERT INTO composite_scores
            (id,task_id,status,created,updated,config,error,rule_version,source_fingerprint)
            VALUES(?,?,?,?,?,?,?,?,?)""",
                   (rid, task_id, "queued", stamp, stamp, json.dumps(config, ensure_ascii=False),
                    "", rule_version, source_fingerprint))
    return get(rid, task_id)


def get(score_id: str, task_id: str | None = None) -> dict:
    with s.connect() as db:
        row = db.execute("SELECT * FROM composite_scores WHERE id=?", (score_id,)).fetchone()
    value = _row(row)
    if not value or (task_id and value["task_id"] != task_id):
        raise ValueError("Scoring record not found or does not belong to this task")
    return value


def update(score_id: str, **fields) -> None:
    fields["updated"] = s.now()
    with s.connect() as db:
        db.execute("UPDATE composite_scores SET " + ",".join(f"{key}=?" for key in fields) + " WHERE id=?",
                   (*fields.values(), score_id))


def list_for_task(task_id: str) -> list[dict]:
    with s.connect() as db:
        rows = db.execute("SELECT * FROM composite_scores WHERE task_id=? ORDER BY created DESC,rowid DESC",
                          (task_id,)).fetchall()
    return [_row(row) for row in rows]


def latest_reusable(task_id: str, *, source_fingerprint: str, config_signature: str,
                    rule_version: str) -> dict | None:
    for record in list_for_task(task_id):
        if record["status"] != "completed" or not record.get("result"):
            continue
        if record.get("source_fingerprint") != source_fingerprint or record.get("rule_version") != rule_version:
            continue
        config = record.get("config") or {}
        # Records created before the applicability snapshot / model binding
        # existed are historical results, not reusable inputs for this rule set.
        if "applicability_snapshot" not in config or "model_binding" not in config:
            continue
        if config.get("config_signature") != config_signature:
            continue
        return record
    return None


def output_dir(task_id: str, score_id: str):
    return s.task_dir(task_id) / "scores" / score_id


def write_result(task_id: str, score_id: str, result: dict, markdown: str) -> None:
    directory = output_dir(task_id, score_id)
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in (("score.json", json.dumps(result, ensure_ascii=False, indent=2)),
                       ("score.md", markdown)):
        target = directory / name
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_text(text, encoding="utf-8")
        temp.replace(target)


def add_applicability(task_id: str, *, source_run_id: str, requirement_id: str, decision: str,
                      reason: str, evidence: str, reviewer: str) -> dict:
    if decision not in {"included", "excluded"}:
        raise ValueError("Applicability review decision must be included or excluded")
    for field, value in (("Requirement ID", requirement_id), ("Reason", reason), ("Evidence", evidence), ("Reviewer", reviewer)):
        if not str(value or "").strip():
            raise ValueError(f"Applicability review must record {field}")
    record = {"id": uuid4().hex, "task_id": task_id, "source_run_id": source_run_id,
              "requirement_id": requirement_id, "decision": decision, "reason": reason,
              "evidence": evidence, "reviewer": reviewer, "created": s.now()}
    with s.connect() as db:
        db.execute("""INSERT INTO score_applicability
            (id,task_id,source_run_id,requirement_id,decision,reason,evidence,reviewer,created)
            VALUES(?,?,?,?,?,?,?,?,?)""",
                   tuple(record[key] for key in ("id", "task_id", "source_run_id", "requirement_id",
                                                 "decision", "reason", "evidence", "reviewer", "created")))
    return record


def list_applicability(task_id: str, source_run_id: str | None = None) -> list[dict]:
    query = "SELECT * FROM score_applicability WHERE task_id=?"
    params: list = [task_id]
    if source_run_id:
        query += " AND source_run_id=?"
        params.append(source_run_id)
    query += " ORDER BY created,rowid"
    with s.connect() as db:
        return [dict(row) for row in db.execute(query, params)]


def latest_applicability(task_id: str, source_run_id: str) -> dict[str, dict]:
    latest = {}
    for record in list_applicability(task_id, source_run_id):
        latest[record["requirement_id"]] = record
    return latest
