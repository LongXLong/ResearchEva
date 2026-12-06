"""Reusable production paper workflow; E3 adds its own comparison and statistics."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import time
from pathlib import Path

from effectiveness_eva.core.context import PipelineContext
from effectiveness_eva.core.logging_utils import task_label
from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.paper_source import atomic_json, digest, read_pdf_paragraphs
from effectiveness_eva.paper_understanding import extract_idea, planning_input
from effectiveness_eva.stages.phase0_to_plan.runner import run_to_plan

logger = logging.getLogger(__name__)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def client_identity(client) -> dict:
    floor = getattr(client, "first_token_floor", None)
    return {"model": client.model, "base_url": client.base_url,
            "reasoning_gate": f"first-token-floor-{floor:g}s" if floor else None}


def stage(state, name, artifact, operation, state_path, *, fingerprint, provenance, resume):
    """Reuse business-validated artifacts, with per-stage dependency identities."""
    checkpoint_path = artifact.parent / "stage_checkpoints.json"
    try:
        checkpoint = read_json(checkpoint_path)
        records = checkpoint.get("stages", {}) if checkpoint.get("version") == 1 else {}
        if not isinstance(records, dict):
            records = {}
    except (OSError, ValueError, TypeError, AttributeError):
        records = {}
    state.update(status="running", active_stage=name)
    if resume:
        entry = records.get(name, {})
        try:
            origin = entry.get("provenance", {}) if isinstance(entry, dict) else {}
            valid = (isinstance(origin, dict) and isinstance(origin.get("client"), dict)
                and origin["client"].get("model") == provenance["client"]["model"]
                and isinstance(origin["client"].get("base_url"), str)
                and origin.get("max_tokens") == provenance["max_tokens"]
                and origin["client"].get("reasoning_gate") == provenance["client"].get("reasoning_gate")
                and isinstance(origin.get("request_timeout_seconds"), (int, float))
                and origin["request_timeout_seconds"] > 0)
            if (isinstance(entry, dict) and entry.get("fingerprint") == fingerprint and valid
                    and entry.get("artifact_sha256") == hashlib.sha256(artifact.read_bytes()).hexdigest()):
                value = read_json(artifact)
                if isinstance(value, dict):
                    state.setdefault("stages", {})[name] = {**entry, "status": "completed", "reused": True}
                    state.pop("error", None)
                    atomic_json(state_path, state)
                    logger.info("%s | Reusing validated artifact.", task_label(name))
                    return value
        except (OSError, ValueError, TypeError):
            pass
    records.pop(name, None)
    atomic_json(checkpoint_path, {"version": 1, "stages": records})
    state.setdefault("stages", {})[name] = {"status": "running"}
    atomic_json(state_path, state)
    started = time.monotonic()
    logger.info("%s | Started.", task_label(name))
    try:
        value = operation()
        atomic_json(artifact, value)
        entry = {"fingerprint": fingerprint,
                 "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(), "provenance": provenance}
        records[name] = entry
        atomic_json(checkpoint_path, {"version": 1, "stages": records})
        state["stages"][name].update(status="completed", reused=False, **entry)
        state.pop("error", None)
        atomic_json(state_path, state)
        logger.info("%s | Completed: elapsed=%.1fs.", task_label(name), time.monotonic() - started)
        return value
    except (Exception, KeyboardInterrupt) as exc:
        status = "paused" if isinstance(exc, KeyboardInterrupt) else "failed"
        state.update(status=status, error=f"{type(exc).__name__}: {exc}")
        state["stages"][name]["status"] = status
        atomic_json(state_path, state)
        raise


def stage_provenance(client, tokens):
    return {"client": client_identity(client), "max_tokens": tokens,
            "request_timeout_seconds": client.request_timeout_seconds}


def idea_revision() -> str:
    from effectiveness_eva import paper_understanding
    from effectiveness_eva.core.contracts import ResearchIdea, api_schema
    from effectiveness_eva.core.research_rules import RESEARCH_RULES
    # The paragraph-ID enum is large, so the wire-schema rule shapes the request too.
    return digest({"implementation": inspect.getsource(paper_understanding),
                   "research_rules": RESEARCH_RULES,
                   "source_validation": inspect.getsource(paper_understanding.source_index),
                   "schema": ResearchIdea.model_json_schema(),
                   "wire_schema": inspect.getsource(api_schema)})


def generation_revision() -> str:
    from effectiveness_eva.stages.phase0_to_plan import runner
    from effectiveness_eva.core import contracts
    from effectiveness_eva.core import research_rules
    files = [Path(runner.__file__), Path(contracts.__file__), Path(research_rules.__file__),
             *sorted(runner.LTM_DIR.rglob("*.json"))]
    return digest({"planner_inputs": [(str(p.relative_to(runner.LTM_DIR)) if p.is_relative_to(runner.LTM_DIR) else p.name,
                    hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],
                   "paper_planning": inspect.getsource(generate_plan)})


def generate_plan(idea: dict, folder: Path, client, max_tokens: int) -> dict:
    """Use the shared memory planner with the compact idea as its only input."""
    from effectiveness_eva.plan_alignment import generated_experiments
    idea_path = folder / "planning_input.json"
    atomic_json(idea_path, planning_input(idea))
    wm = WorkingMemory()
    ctx = PipelineContext(proposal_path=idea_path, output_dir=folder, llm=client,
                          allow_plan_fallback=False, isolate_workspace=False, plan_max_tokens=max_tokens)
    run_to_plan(wm, ctx, folder / "to_plan")
    document = read_json(folder / "to_plan/evaluation_plan.json")
    links = {entry["experiment_id"]: entry for entry in document["structured_plan"].get("experiment_interface", [])}
    for experiment in generated_experiments(document["structured_plan"]):
        if (not isinstance(experiment.get("factors"), dict) or not experiment["factors"]
                or not isinstance(experiment.get("procedure"), list) or not experiment["procedure"]
                or not links.get(experiment["experiment_id"], {}).get("claim_ids") or not experiment.get("expected_evidence")):
            raise ValueError("Generated experiments require factors, procedure, claim links and expected evidence")
    wm.mark_checkpoint("to_plan", "completed")
    wm.save(folder / "wm_state.json")
    return document


def ensure_planning_exports(idea: dict, document: dict, folder: Path) -> None:
    """Restore derived planning files locally from the validated canonical plan."""
    from effectiveness_eva.stages.phase0_to_plan.runner import REQUIRED_PLAN_LIST_KEYS, render_evaluation_plan_markdown
    compact = planning_input(idea)
    atomic_json(folder / "planning_input.json", compact)
    atomic_json(folder / "to_plan/evaluation_plan.json", document)
    wm = WorkingMemory()
    path = folder / "wm_state.json"
    expected = {"plan_version": document["schema_version"],
                "proposal_text": json.dumps(compact, ensure_ascii=False, indent=2),
                **{key: document["structured_plan"][key] for key in REQUIRED_PLAN_LIST_KEYS},
                "domain_routing": document["domain_routing"]}
    try:
        wm.load(path)
        saved = wm.get_node("evaluation_plan", document["schema_version"]) or {}
        if wm.is_phase_completed("to_plan") and all(saved.get(k) == v for k, v in expected.items()):
            return
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    # A changed or missing plan state must not retain execution facts from an old plan.
    wm = WorkingMemory()
    wm.upsert("evaluation_plan", document["schema_version"], {
        **expected, "long_term_memory": document["long_term_memory"],
        "generated_plan_markdown": render_evaluation_plan_markdown(
            expected["proposal_text"], document["structured_plan"], document["domain_routing"])},
        step="phase0_to_plan", merge_strategy="override")
    wm.mark_checkpoint("to_plan", "completed")
    wm.save(path)


def run_paper_assessment(pdf: Path, folder: Path, *, planning_client, reference_client,
                         alignment_client, resume=False, idea_tokens=4000,
                         planning_tokens=24000, annotation_tokens=16000, alignment_tokens=16000,
                         max_source_chars=480000) -> dict:
    """Production: evaluate author experiments against independently generated requirements."""
    from effectiveness_eva.plan_alignment import annotate_paper_with_recovery, assess_author_plan, render_assessment_report, semantic_revisions
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / "state.json"
    if state_path.exists() and not resume:
        raise ValueError("Paper output exists; use --resume or a new output directory")
    if state_path.exists() and read_json(state_path).get("workflow") != "paper_assessment":
        raise ValueError("Output belongs to another workflow; select a new system assessment directory")
    state = {"workflow": "paper_assessment", "status": "running", "active_stage": "pdf_parsing", "stages": {}}
    for client in (planning_client, reference_client, alignment_client):
        client.cache_reads_enabled = False
    atomic_json(state_path, state)
    atomic_json(folder / "result.json", {"ok": False, "status": "running", "workflow": "paper_assessment"})
    (folder / "report.md").write_text("# Paper Effectiveness Assessment\n\nThis paper is being processed. Conclusions will be published on completion.\n", encoding="utf-8")
    try:
        revisions = semantic_revisions()
        pdf_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()
        source_path = folder / "paper_source.json"
        parser_revision = digest(inspect.getsource(read_pdf_paragraphs))
        try:
            source = read_json(source_path)
        except (OSError, ValueError):
            source = {}
        if not isinstance(source, dict):
            source = {}
        if (source.get("pdf_sha256") != pdf_hash or source.get("parser_revision") != parser_revision
                or source.get("paragraphs_digest") != digest(source.get("paragraphs"))):
            logger.info("PDF parsing | Reading source text.")
            source = {"paper_id": pdf.stem, "paper_pdf": str(pdf), "pdf_sha256": pdf_hash,
                      "parser_revision": parser_revision, "paragraphs": read_pdf_paragraphs(pdf)}
            source["paragraphs_digest"] = digest(source["paragraphs"])
            atomic_json(source_path, source)
            logger.info("PDF parsing | Completed: paragraphs=%d.", len(source["paragraphs"]))
        else:
            logger.info("PDF parsing | Reusing verified source records.")
        if sum(len(p["text"]) for p in source["paragraphs"]) > max_source_chars:
            raise ValueError("Paper exceeds max-source-chars; review the explicit source budget")
        idea = stage(state, "idea_extraction", folder / "idea.json",
            lambda: extract_idea(planning_client, source["paragraphs"], idea_tokens), state_path,
            fingerprint=digest([digest(source), idea_revision(), planning_client.model, idea_tokens]),
            provenance=stage_provenance(planning_client, idea_tokens), resume=resume)
        plan = stage(state, "plan_generation", folder / "plan.json",
            lambda: generate_plan(idea, folder, planning_client, planning_tokens), state_path,
            fingerprint=digest([planning_input(idea), generation_revision(), inspect.getsource(generate_plan),
                                planning_client.model, planning_tokens]),
            provenance=stage_provenance(planning_client, planning_tokens), resume=resume)
        state["active_stage"] = "planning_exports"
        atomic_json(state_path, state)
        ensure_planning_exports(idea, plan, folder)
        experiments = stage(state, "reference_annotation", folder / "author_experiments.json",
            lambda: annotate_paper_with_recovery(reference_client, source, annotation_tokens), state_path,
            fingerprint=digest([digest(source), revisions["reference_annotation"], reference_client.model, annotation_tokens]),
            provenance=stage_provenance(reference_client, annotation_tokens), resume=resume)
        assessment = stage(state, "author_plan_assessment", folder / "assessment.json",
            lambda: assess_author_plan(alignment_client, source, experiments, plan["structured_plan"], alignment_tokens, idea=idea), state_path,
            fingerprint=digest([digest(source), planning_input(idea), experiments, plan["structured_plan"],
                revisions["author_plan_assessment"], alignment_client.model, alignment_tokens]),
            provenance=stage_provenance(alignment_client, alignment_tokens), resume=resume)
        state["active_stage"] = "report_generation"
        atomic_json(state_path, state)
        (folder / "report.md").write_text(render_assessment_report(assessment, experiments, plan["structured_plan"]), encoding="utf-8")
        result = {"ok": True, "status": "completed", "workflow": "paper_assessment",
                  "report": str(folder / "report.md"), "assessment": str(folder / "assessment.json")}
        atomic_json(folder / "result.json", result)
        atomic_json(folder / "provenance.json", {"workflow": "paper_assessment", "pdf_sha256": pdf_hash,
            "stages": {name: value["provenance"] for name, value in state["stages"].items()},
            "requested_clients": {role: client_identity(client) for role, client in (
                ("planning", planning_client), ("author", reference_client), ("assessment", alignment_client))}})
        state.update(status="completed", active_stage=None)
        atomic_json(state_path, state)
        return result
    except (Exception, KeyboardInterrupt) as exc:
        status = "paused" if isinstance(exc, KeyboardInterrupt) else "failed"
        state.update(status=status, error=f"{type(exc).__name__}: {exc}")
        atomic_json(state_path, state)
        (folder / "report.md").write_text(f"# Paper Effectiveness Assessment\n\nStatus: {status}; stage: {task_label(state['active_stage'])}.\n", encoding="utf-8")
        logger.error("Paper assessment | Stage=%s; reason=%s; use --resume to continue.", task_label(state["active_stage"]), exc)
        result = {"ok": False, "status": status, "stage": state["active_stage"], "error": state["error"]}
        atomic_json(folder / "result.json", result)
        return result
