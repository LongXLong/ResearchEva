"""Bind a score record to explicit runs and the exact artifacts it read.

The binding is deliberately strict: a caller must name one run per module, and
the task/paper identity is verified before any score can be published.
"""
from __future__ import annotations
import json
from pathlib import Path

from .. import storage as s, runs as r
from .util import sha256_file, read_json, digest


def _inside_output(output: Path, value: str) -> Path:
    """Archived novelty summaries store absolute paths; they must still resolve
    inside this exact run's evaluation directory."""
    path = Path(str(value))
    if path.is_absolute():
        try:
            resolved = path.resolve()
            resolved.relative_to(output.resolve())
            return resolved
        except (OSError, ValueError) as exc:
            raise ValueError("Source artifact reference escapes this run's output directory") from exc
    try:
        return s.inside(output, value)
    except ValueError as exc:
        raise ValueError("Source artifact reference escapes this run's output directory") from exc


def _file_record(path: Path, label: str) -> dict:
    if not path.is_file():
        raise ValueError(f"Missing {label}: {path.name}")
    return {"path": path.name, "sha256": sha256_file(path), "size": path.stat().st_size}


def fidelity_binding(run: dict) -> dict:
    output = r.run_dir(run) / "output"
    raw, paths = s.committed(output)  # verifies manifest schema and every published hash
    scoring = (raw.get("run_metadata") or {}).get("fidelity_scoring") or {}
    manifest = (raw.get("run_metadata") or {}).get("input_manifest") or {}
    files = {name: {"path": p.relative_to(output).as_posix(), "sha256": sha256_file(p)}
             for name, p in paths.items()}
    return {
        "module": "fidelity",
        "output": str(output),
        "run_status": run["status"],
        "policy_version": scoring.get("policy_version"),
        "raw": raw,
        "files": files,
        "paper_sha256": manifest.get("paper_raw_sha256") or (raw.get("run_metadata") or {}).get("paper_sha256"),
        "paper_sha256_kind": "input_manifest.paper_raw_sha256" if manifest.get("paper_raw_sha256") else "run_metadata.paper_sha256",
    }


def effectiveness_binding(run: dict) -> dict:
    output = r.run_dir(run) / "output"
    names = ("result.json", "plan.json", "author_experiments.json", "assessment.json", "paper_source.json")
    files = {}
    for name in names:
        path = output / name
        if not path.is_file():
            raise ValueError(f"Missing effectiveness artifact: {name}")
        files[name] = _file_record(path, "Effectiveness artifact")
    for optional in ("provenance.json", "report.md"):
        if (output / optional).is_file():
            files[optional] = _file_record(output / optional, "Effectiveness artifact")
    source = read_json(output / "paper_source.json", {})
    provenance = read_json(output / "provenance.json", {})
    result = read_json(output / "result.json", {})
    return {
        "module": "effectiveness",
        "output": str(output),
        "run_status": run["status"],
        "mode": run["mode"],
        "result": result,
        "plan": read_json(output / "plan.json", {}),
        "assessment": read_json(output / "assessment.json", {}),
        "author_experiments": read_json(output / "author_experiments.json", {}),
        "paper_source": source,
        "files": files,
        "paper_sha256": source.get("pdf_sha256") or provenance.get("pdf_sha256"),
        "paper_sha256_kind": "paper_source.pdf_sha256" if source.get("pdf_sha256") else "provenance.pdf_sha256",
    }


def novelty_binding(run: dict) -> dict:
    output = r.run_dir(run) / "output"
    evaluation = output / "evaluation"
    summary = read_json(evaluation / "summary.json", {})
    if not summary:
        raise ValueError("Missing novelty assessment summary.json")
    cases = summary.get("cases") or []
    candidates = []
    for case in cases:
        if case.get("error"):
            continue
        path = _inside_output(evaluation, str(case.get("result_file") or ""))
        data = read_json(path, {})
        candidates.append((case, path, data))
    if len(candidates) != 1:
        raise ValueError(f"Novelty run must contain exactly one scorable case; found {len(candidates)}")
    case, result_path, data = candidates[0]
    report_path = _inside_output(evaluation, str(case.get("report_json") or ""))
    files = {
        "summary.json": _file_record(evaluation / "summary.json", "Novelty assessment summary"),
        "result.json": {"path": result_path.relative_to(output).as_posix(), "sha256": sha256_file(result_path)},
        "report.json": {"path": report_path.relative_to(output).as_posix(), "sha256": sha256_file(report_path)},
    }
    identity_path = output / "space_identity.json"
    if identity_path.is_file():
        files["space_identity.json"] = _file_record(identity_path, "Landscape identity")
    identity = read_json(identity_path, {})
    input_source = data.get("input_source") or {}
    return {
        "module": "novelty",
        "output": str(output),
        "run_status": run["status"],
        "build_status": run["build_status"],
        "evaluation_status": run["evaluation_status"],
        "summary": summary,
        "case": case,
        "result": data,
        "report": read_json(report_path, {}),
        "files": files,
        "space_identity": identity,
        "paper_sha256": input_source.get("sha256"),
        "paper_sha256_kind": "input_source.sha256",
    }


def bind(task_id: str, source_runs: dict) -> dict:
    task = s.get_task(task_id)
    inputs = json.loads(task.get("inputs") or "{}")
    materials = s.task_dir(task_id) / "materials"
    paper_rel = inputs.get("paper") or ""
    paper_path = s.inside(materials, paper_rel) if paper_rel else None
    if not paper_path or not paper_path.is_file():
        raise ValueError("Task has no selected verifiable paper PDF")
    task_paper_sha = sha256_file(paper_path)

    result = {
        "task_id": task_id,
        "task_paper": paper_rel,
        "task_paper_sha256": task_paper_sha,
        "modules": {},
        "identity_errors": [],
        "identity_consistent": False,
    }
    for module in ("fidelity", "effectiveness", "novelty"):
        rid = str((source_runs or {}).get(module) or "").strip()
        if not rid:
            raise ValueError(f"Explicitly select a source run for {module}")
        run = r.get(rid, task_id)
        if run["module"] != module:
            raise ValueError(f"Run {rid} is not a {module} run")
        run_record = {k: run.get(k) for k in ("id", "module", "mode", "status", "created", "updated",
                                             "build_status", "evaluation_status")}
        try:
            binding = {"fidelity": fidelity_binding, "effectiveness": effectiveness_binding,
                       "novelty": novelty_binding}[module](run)
        except Exception as exc:
            # A failed or interrupted run may have no published artifacts.  It
            # is still bound explicitly and reported as unscorable, not hidden.
            binding = {"module": module, "output": str(r.run_dir(run) / "output"),
                       "run_status": run["status"], "mode": run["mode"],
                       "files": {}, "paper_sha256": None, "paper_sha256_kind": "",
                       "load_error": str(exc)}
        binding.update({"run_id": rid, "task_id": task_id, "mode": run["mode"], "run": run_record})
        result["modules"][module] = binding
        if binding.get("load_error"):
            result["identity_errors"].append(f"{module} source artifacts unreadable: {binding['load_error']}")
            continue
        source_sha = binding.get("paper_sha256")
        if not source_sha:
            result["identity_errors"].append(f"{module} did not record a paper content hash ({binding.get('paper_sha256_kind')})")
        elif source_sha != task_paper_sha:
            result["identity_errors"].append(
                f"{module} paper hash differs from the task: source {source_sha[:12]}..., task {task_paper_sha[:12]}...")
    result["identity_consistent"] = not result["identity_errors"]
    result["paper_sha256"] = task_paper_sha
    result["source_fingerprint"] = digest({
        module: {"run_id": item["run_id"], "files": item["files"]}
        for module, item in result["modules"].items()
    })
    return result
