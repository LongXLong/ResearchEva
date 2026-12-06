"""E3-only dataset orchestration and external-reference consistency statistics."""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import logging
import statistics
import threading
from collections import Counter
from pathlib import Path

from effectiveness_eva.core.logging_utils import CURRENT_PAPER, task_label
from effectiveness_eva.paper_materials import MATERIAL_VERSION, SAFE_ID, atomic_json, digest, iter_prepared_papers, research_paragraphs
from effectiveness_eva.plan_alignment import (
    annotate_reference, compare_plan, new_experiments,
    reference_prompt_payload, render_alignment_report, render_exclusion_report,
)
from effectiveness_eva.paper_understanding import extract_idea, planning_input
from effectiveness_eva.paper_workflow import (
    stage as _stage, client_identity as _client_identity, generate_plan, ensure_planning_exports,
    generation_revision as _generation_revision, idea_revision, stage_provenance,
)

logger = logging.getLogger(__name__)
VALIDATION_ATTEMPTS = 3


def _sample_until_valid(operation, attempts: int = VALIDATION_ATTEMPTS):
    """A sampled annotation or comparison may break a structural check; ask again before failing the paper."""
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except ValueError as exc:
            if attempt == attempts or "output validation failed" not in str(exc):
                raise
            logger.warning("Schema validation failed; retrying (%d/%d): %s.", attempt, attempts, str(exc)[:300])
    raise AssertionError("unreachable")
BATCH_VERSION = "e3-paper-plan-batch-v7-agreed-standard"
DEFAULT_SOURCE_CHARS = 480000
STATUS_LABELS = {"completed": "Completed", "excluded": "Excluded", "reference_ready": "Reference experiments ready",
                 "failed": "Failed", "paused": "Paused", "pending": "Pending"}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluation_revisions() -> dict[str, str]:
    from effectiveness_eva.plan_alignment import semantic_revisions
    return semantic_revisions()


PAPER_ARTIFACTS = ("idea.json", "planning_input.json", "wm_state.json", "plan.json", "reference_experiments.json", "alignment.json",
                   "report.md", "provenance.json", "case_result.json", "stage_checkpoints.json")
# A paper without new experiments of its own ends after reference annotation.
EXCLUDED_ARTIFACTS = ("reference_experiments.json", "report.md", "case_result.json", "stage_checkpoints.json")
FINISHED_ARTIFACTS = {"completed": PAPER_ARTIFACTS, "excluded": EXCLUDED_ARTIFACTS}


def _completed_result(folder: Path, fingerprint: str) -> dict | None:
    """Only a finished (compared or excluded), version-compatible paper is resumable."""
    try:
        state = _read(folder / "state.json")
        if not isinstance(state, dict):
            return None
        required = FINISHED_ARTIFACTS.get(state.get("status"))
        if required is None or state.get("fingerprint") != fingerprint:
            return None
        checksums = state.get("artifacts", {})
        if not isinstance(checksums, dict):
            return None
        for name in required:
            if checksums.get(name) != hashlib.sha256((folder / name).read_bytes()).hexdigest():
                return None
        result = _read(folder / "case_result.json")
        return result if (isinstance(result, dict) and result.get("status") == state["status"]
                          and result.get("paper_id") == folder.name) else None
    except (OSError, ValueError, TypeError):
        return None


def validate_materials(manifest_path: Path, *, max_source_chars: int = DEFAULT_SOURCE_CHARS,
                       papers: list[dict] | None = None) -> dict:
    """Run the same all-input integrity gate used before billable requests."""
    manifest = _read(manifest_path)
    if manifest.get("schema_version") != MATERIAL_VERSION:
        raise ValueError("Use prepare-papers materials before paper evaluation")
    if manifest.get("preparation_status") in {"preparing", "paused", "failed"}:
        raise ValueError("Material preparation is incomplete; finish preparation before evaluation")
    if "expected_paper_count" in manifest and len(manifest.get("papers", [])) != manifest["expected_paper_count"]:
        raise ValueError("Prepared manifest does not contain the expected paper count")
    papers = manifest.get("papers", []) if papers is None else papers
    if not papers:
        raise ValueError("Paper manifest is empty")
    ids = [p["paper_id"] for p in papers]
    if len(set(ids)) != len(ids) or any(not SAFE_ID.fullmatch(p) for p in ids):
        raise ValueError("Paper IDs must be unique, safe directory names")
    return _validate_paper_materials(papers, max_source_chars)


def _validate_paper_materials(papers: list[dict], max_source_chars: int) -> dict:
    """Validate prepared artifacts independently of a batch manifest's progress."""
    sizes = []
    for paper in papers:
        if paper.get("status") != "prepared":
            raise ValueError(f"Paper material requires review: {paper['paper_id']}")
        for field in ("generation_source", "reference_source", "paper_pdf", "partition_audit"):
            if not Path(paper[field]).is_file():
                raise FileNotFoundError(f"Missing {field}: {paper['paper_id']}")
        reference = _read(Path(paper["reference_source"]))
        generation = Path(paper["generation_source"]).read_text(encoding="utf-8")
        if reference.get("paper_id") != paper["paper_id"]:
            raise ValueError("Reference source identity differs from the manifest")
        paragraph_ids = [p["paragraph_id"] for p in reference["paragraphs"]]
        if not paragraph_ids or len(set(paragraph_ids)) != len(paragraph_ids):
            raise ValueError("Reference paragraph IDs must be unique and non-empty")
        if hashlib.sha256(Path(paper["paper_pdf"]).read_bytes()).hexdigest() != paper["pdf_sha256"]:
            raise ValueError(f"PDF changed after preparation: {paper['paper_id']}")
        if digest(reference) != paper["reference_digest"] or hashlib.sha256(Path(paper["generation_source"]).read_bytes()).hexdigest() != paper["generation_sha256"]:
            raise ValueError(f"Materials changed after review; prepare again: {paper['paper_id']}")
        research_paragraphs(paper, reference)
        reference_size = len(json.dumps(reference_prompt_payload(reference), ensure_ascii=False))
        if reference_size > max_source_chars or len(generation) > max_source_chars:
            raise ValueError(f"Source exceeds max-source-chars: {paper['paper_id']}; review and raise the explicit budget")
        if len(generation.strip()) < 1000:
            raise ValueError("Generation source contains too little research content")
        sizes.append({"paper_id": paper["paper_id"], "generation_characters": len(generation),
                      "reference_prompt_characters": reference_size})
    return {"valid": True, "paper_count": len(papers), "unique_pdf_count": len({p["pdf_sha256"] for p in papers}),
            "max_source_chars": max_source_chars, "source_sizes": sizes}


PAPER_BINS = tuple(range(0, 100, 10))  # paper consistency in 10-point bins; the top bin includes 100%


def _rate_bin(rate: float) -> int:
    return min(int(round(rate * 100, 6)) // 10 * 10, 90)


def _domain_group(path) -> str:
    """Report domains at the taxonomy's second level, which gives about 10-20 groups here."""
    parts = [part.strip() for part in str(path or "").split("/") if part.strip()]
    return parts[1] if len(parts) > 1 else (parts[0] if parts else "Awaiting annotation")


def write_summary(output_dir: Path, paper_count: int, cases: list[dict], status: str,
                  reference_only: bool = False) -> dict:
    """Publish E3 statistics: each original experiment is consistent or not, and each paper scores the
    share of its compared experiments judged consistent."""
    completed = [c for c in cases if c["status"] == "completed"]
    excluded = [c for c in cases if c["status"] == "excluded"]
    ready = [c for c in cases if c["status"] == "reference_ready"]
    domains: dict[str, dict] = {}
    categories: dict[str, dict] = {}
    rows = []
    for case in completed:
        group = _domain_group(case["domain"])
        domain = domains.setdefault(group, {"paper_count": 0, "experiment_count": 0, "consistent_count": 0,
                                            "papers_at_least_75": 0})
        domain["paper_count"] += 1
        domain["papers_at_least_75"] += case["consistency_rate"] >= .75
        for experiment in case["experiments"]:
            domain["experiment_count"] += 1
            domain["consistent_count"] += experiment["consistent"]
            category = categories.setdefault(experiment["category"], {"experiment_count": 0, "consistent_count": 0})
            category["experiment_count"] += 1
            category["consistent_count"] += experiment["consistent"]
            rows.append({"paper_id": case["paper_id"], "domain": group, **experiment})
    rates = sorted(case["consistency_rate"] for case in completed)
    bins = Counter(_rate_bin(rate) for rate in rates)
    consistency = {"experiment_count": len(rows), "consistent_experiment_count": sum(r["consistent"] for r in rows),
                   "paper_rate_mean": sum(rates) / len(rates) if rates else None,
                   "paper_rate_median": statistics.median(rates) if rates else None,
                   "papers_at_least_75": sum(rate >= .75 for rate in rates),
                   "paper_bins": {f"{b}-{b + 10}%": bins[b] for b in PAPER_BINS}}
    document = {"schema_version": BATCH_VERSION,
                "ok": status == "completed" and len(completed) + len(excluded) + len(ready) == paper_count,
                "status": status, "case_count": paper_count, "completed_count": len(completed),
                "excluded_count": len(excluded), "failed_count": sum(c["status"] == "failed" for c in cases),
                "compared_experiment_count": len(rows), "consistency": consistency,
                "by_domain": domains, "by_experiment_category": categories,
                "excluded_papers": [{k: c.get(k) for k in ("paper_id", "title", "dataset_direction", "reason")} for c in excluded],
                "cases": cases}
    if reference_only:
        document["reference_ready_count"] = len(ready)
    atomic_json(output_dir / "summary.json", document)

    def share(part, whole):
        return f"{part / whole:.1%}" if whole else "—"

    def percent(value):
        return "—" if value is None else f"{value:.1%}"
    consistent = consistency["consistent_experiment_count"]
    lines = ["# Experiment Plan Alignment Summary", "",
             f"Papers: {paper_count}; comparisons completed: {len(completed)}; excluded: {len(excluded)}; failed: {document['failed_count']}.",
             "Each experiment newly conducted in the paper is judged as aligned or unaligned. Alignment requires a generated experiment that tests the same core claim and serves the same research objective. The paper-level rate is the proportion of aligned reference experiments.", "",
             "Details: [By paper](paper_dimension.md) | [By experiment](experiment_dimension.md) | [Experiment records](experiments.csv)", "",
             "## Overall Results", "", "|Metric|Result|", "|---|---:|",
             f"|Aligned reference experiments|{consistent}/{len(rows)} ({share(consistent, len(rows))})|",
             f"|Mean paper-level alignment rate|{percent(consistency['paper_rate_mean'])}|",
             f"|Median paper-level alignment rate|{percent(consistency['paper_rate_median'])}|",
             f"|Papers with alignment rate >=75%|{consistency['papers_at_least_75']}/{len(rates)} ({share(consistency['papers_at_least_75'], len(rates))})|",
             "", "## Paper-Level Alignment Distribution", "", "Bins span 10 percentage points; the highest bin includes 100%. Cumulative percentages count papers at or above the bin's lower bound.", "",
             "|Alignment rate|Papers|Percentage|Cumulative|Distribution|", "|---|---:|---:|---:|---|"]
    peak, cumulative = max(bins.values(), default=0), 0
    for low in reversed(PAPER_BINS):
        cumulative += bins[low]
        bar = "█" * round(30 * bins[low] / peak) if peak else ""
        lines.append(f"|{low}%～{low + 10}%|{bins[low]}|{share(bins[low], len(rates))}|{share(cumulative, len(rates))}|{bar}|")
    lines += ["", "## Results by Domain", "", "Domains use the second level of the memory taxonomy.", "",
              "|Domain|Papers|Experiments|Aligned experiments|Papers with alignment rate >=75%|", "|---|---:|---:|---:|---:|"]
    lines += [f"|{name}|{v['paper_count']}|{v['experiment_count']}|{share(v['consistent_count'], v['experiment_count'])}|"
              f"{v['papers_at_least_75']}|" for name, v in sorted(domains.items())]
    lines += ["", "## Results by Experiment Category", "", "|Category|Experiments|Aligned|Alignment rate|", "|---|---:|---:|---:|"]
    lines += [f"|{name}|{v['experiment_count']}|{v['consistent_count']}|{share(v['consistent_count'], v['experiment_count'])}|"
              for name, v in sorted(categories.items())]
    lines += ["", "## Paper Status", "", "|Paper|Domain|Status|Alignment rate|Report|", "|---|---|---|---:|---|"]
    for case in cases:
        report = f"[Report]({case['paper_id']}/report.md)" if case["status"] in ("completed", "excluded") else "Pending"
        rate = (f"{case['consistency_rate']:.0%}（{sum(e['consistent'] for e in case['experiments'])}/{len(case['experiments'])}）"
                if case["status"] == "completed" else "")
        lines.append(f"|{case['paper_id']}|{_domain_group(case['domain']) if case.get('domain') else ''}|"
                     f"{STATUS_LABELS.get(case['status'], case['status'])}|{rate}|{report}|")
    if excluded:
        lines += ["", "## Papers Requiring Replacement", "", "|Paper|Title|Dataset area|Reason|", "|---|---|---|---|"]
        lines += [f"|{c['paper_id']}|{c.get('title') or ''}|{c.get('dataset_direction') or ''}|{c['reason']}|" for c in excluded]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    label = lambda experiment: "Consistent" if experiment["consistent"] else "Inconsistent"
    paper_lines = ["# Results by Paper", "", "|Paper/domain|Experiment|Alignment judgment|", "|---|---|---|"]
    for case in completed:
        for index, experiment in enumerate(case["experiments"], 1):
            owner = f"{case['paper_id']}/{_domain_group(case['domain'])}" if index == 1 else ""
            paper_lines.append(f"|{owner}|Experiment {index}: {experiment['category']}, {experiment['name']}|{label(experiment)}|")
    (output_dir / "paper_dimension.md").write_text("\n".join(paper_lines) + "\n", encoding="utf-8")
    experiment_lines = ["# Results by Experiment", "", "|Category|Experiment|Alignment judgment|", "|---|---|---|"]
    for name in sorted(categories):
        members = [r for r in rows if r["category"] == name]
        for index, row in enumerate(members):
            experiment_lines.append(f"|{name if index == 0 else ''}|{row['paper_id']}（{row['domain']}）：{row['name']}|{label(row)}|")
    (output_dir / "experiment_dimension.md").write_text("\n".join(experiment_lines) + "\n", encoding="utf-8")
    with (output_dir / "experiments.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["paper_id", "domain", "experiment_id", "category", "name", "consistent"])
        for row in rows:
            writer.writerow([row["paper_id"], row["domain"], row["experiment_id"], row["category"], row["name"], int(row["consistent"])])
    return document


def rebuild_summary(manifest_path: Path, output_dir: Path) -> dict:
    """Publish the summary of every manifest paper from its saved result, without model requests.

    A batch writes the summary of the papers it selected; papers run in separate
    invocations (e.g. per reference model) are summarized together here.
    """
    papers = _read(manifest_path).get("papers", [])
    cases = []
    for paper in papers:
        folder = output_dir / paper["paper_id"]
        try:
            state = _read(folder / "state.json")
        except (OSError, ValueError):
            state = {}
        result = _completed_result(folder, state.get("fingerprint")) if isinstance(state, dict) else None
        if result is None and isinstance(state, dict) and state.get("status") in ("failed", "paused"):
            result = {"paper_id": paper["paper_id"], "status": state["status"],
                      "stage": state.get("active_stage"), "error": state.get("error")}
        cases.append(result or {"paper_id": paper["paper_id"], "status": "pending"})
    statuses = [case["status"] for case in cases]
    status = "failed" if any(s in ("failed", "paused", "pending") for s in statuses) else "completed"
    return write_summary(output_dir, len(papers), cases, status)


def run_paper_batch(manifest_path: Path, output_dir: Path, *, planning_client,
                    reference_client, alignment_client, resume: bool = False,
                    limit: int | None = None, paper_ids: list[str] | None = None,
                    max_source_chars: int = DEFAULT_SOURCE_CHARS, annotation_tokens: int = 16000,
                    alignment_tokens: int = 16000, planning_tokens: int = 24000, idea_tokens: int = 4000,
                    materials_dir: Path | None = None,
                    selection_map: Path | None = None, workers: int = 1,
                    reference_only: bool = False) -> dict:
    manifest = _read(manifest_path)
    if materials_dir is None and manifest.get("schema_version") != MATERIAL_VERSION:
        raise ValueError("Use prepare-papers materials before paper evaluation")
    papers = manifest.get("papers") or manifest.get("records", [])
    all_ids = [p["paper_id"] for p in papers]
    if len(set(all_ids)) != len(all_ids) or any(not SAFE_ID.fullmatch(p) for p in all_ids):
        raise ValueError("Paper IDs must be unique, safe directory names")
    if paper_ids:
        if not set(paper_ids) <= set(all_ids):
            raise ValueError("Requested paper IDs are absent from the manifest")
        papers = [p for p in papers if p["paper_id"] in paper_ids]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        papers = papers[:limit]
    if not papers:
        raise ValueError("Selected batch is empty")
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers > 1 and materials_dir is not None:
        raise ValueError("Concurrent papers read prepared materials; prepare them first with --prepare-only")
    output_dir = output_dir.resolve()
    # Prepared-only evaluation retains its all-input preflight. Integrated runs
    # validate each newly prepared paper before its evaluation requests.
    if materials_dir is None:
        validate_materials(manifest_path, max_source_chars=max_source_chars, papers=papers)
    elif (materials_dir / "manifest.json").resolve() == manifest_path.resolve():
        raise ValueError("Integrated preparation requires a materials directory separate from the source manifest")
    for paper in papers:
        existing_state = output_dir / paper["paper_id"] / "state.json"
        if existing_state.exists() and _read(existing_state).get("workflow") not in (None, "experiment_e3"):
            raise ValueError("Output belongs to another workflow; select a separate experiment directory")
        if existing_state.exists() and not resume:
            raise ValueError("Output already has case checkpoints; use --resume or a new output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    revision = _generation_revision()
    evaluation_revisions = _evaluation_revisions()
    from effectiveness_eva.core import contracts, llm, document_repair
    comparison_revision = digest([hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (Path(__file__), Path(__file__).with_name("plan_alignment.py"), Path(contracts.__file__),
         Path(llm.__file__), Path(document_repair.__file__))])
    clients = {"planning": planning_client, "reference": reference_client, "alignment": alignment_client}
    for client in clients.values():
        client.cache_reads_enabled = False
    def fingerprint(p: dict) -> str:
        return digest({"version": BATCH_VERSION,
        "paper_metadata": p,
        "generation_source": p["generation_sha256"], "reference_source": p["reference_digest"],
        "pdf": p["pdf_sha256"], "material_fingerprint": p["material_fingerprint"],
        "generation_revision": revision, "idea_revision": idea_revision(), "comparison_revision": comparison_revision,
        "evaluation_revisions": evaluation_revisions,
        "clients": {role: _client_identity(c) for role, c in clients.items()},
        "timeouts": {role: c.request_timeout_seconds for role, c in clients.items()},
        "tokens": [idea_tokens, planning_tokens, annotation_tokens, alignment_tokens]})

    fingerprints = {p["paper_id"]: fingerprint(p) for p in papers} if materials_dir is None else {}
    results: dict[str, dict] = {}
    lock = threading.RLock()
    # Set by a pause; running papers stop at their next stage boundary.
    stop = threading.Event()
    if resume and materials_dir is None:
        for paper in papers:
            result = _completed_result(output_dir / paper["paper_id"], fingerprints[paper["paper_id"]])
            if result:
                results[paper["paper_id"]] = result

    def summary(status: str) -> dict:
        with lock:
            cases = [results.get(p["paper_id"], {"paper_id": p["paper_id"], "status": "pending"}) for p in papers]
            return write_summary(output_dir, len(papers), cases, status, reference_only)

    def record(paper_id: str, result: dict) -> None:
        with lock:
            results[paper_id] = result
            summary("running")

    def check_stop() -> None:
        if stop.is_set():
            raise KeyboardInterrupt()

    def process(index: int, paper: dict, prepared_papers=None) -> str:
        """Run one paper to a finished, failed or paused state; return that status."""
        paper_id = paper["paper_id"]
        context = CURRENT_PAPER.set(paper_id)
        logger.info("Paper processing | Starting %d/%d: %s.", index, len(papers), paper_id)
        folder = output_dir / paper_id
        folder.mkdir(parents=True, exist_ok=True)
        state_path = folder / "state.json"
        state = {"paper_id": paper_id, "workflow": "experiment_e3", "status": "running", "active_stage": None,
                 "fingerprint": fingerprints.get(paper_id), "stages": {}}
        try:
            if prepared_papers is not None:
                state["active_stage"] = "material_preparation"
                state["stages"]["material_preparation"] = {"status": "running"}
                if not state_path.exists() or _read(state_path).get("status") not in FINISHED_ARTIFACTS:
                    atomic_json(state_path, state)
                paper = next(prepared_papers)
                if paper["paper_id"] != paper_id:
                    raise ValueError("Prepared paper order differs from evaluation order")
                _validate_paper_materials([paper], max_source_chars)
                if index == len(papers):
                    # Publish the full material manifest as soon as its last
                    # paper is ready; evaluation completion remains separate.
                    next(prepared_papers, None)
                state["stages"]["material_preparation"]["status"] = "completed"
                state["fingerprint"] = fingerprint(paper)
                if resume:
                    completed = _completed_result(folder, state["fingerprint"])
                    if completed:
                        logger.info("Paper processing | Reusing completed paper: %s.", paper_id)
                        record(paper_id, completed)
                        return completed["status"]
            generation_path = Path(paper["generation_source"])
            generation_hash = hashlib.sha256(generation_path.read_bytes()).hexdigest()
            source = _read(Path(paper["reference_source"]))
            base = {"version": BATCH_VERSION, "materials": paper["material_fingerprint"]}
            atomic_json(state_path, state)
            (folder / "report.md").write_text("# Experiment Plan Alignment\n\nThis paper is being reevaluated. The report will be published on completion.\n", encoding="utf-8")
            check_stop()
            # Reference annotation reads the paper, never the generated plan, and
            # decides eligibility before any generation request is spent.
            reference = _stage(state, "reference_annotation", folder / "reference_experiments.json",
                lambda: _sample_until_valid(lambda: annotate_reference(reference_client, source, annotation_tokens)), state_path,
                fingerprint=digest({"input": paper["reference_digest"],
                    "implementation": evaluation_revisions["reference_annotation"],
                    "model": reference_client.model, "max_tokens": annotation_tokens}),
                provenance=stage_provenance(reference_client, annotation_tokens), resume=resume)
            compared = new_experiments(reference)
            if not compared:
                case_result = {"paper_id": paper_id, "status": "excluded", "title": paper.get("title"),
                               "dataset_direction": paper.get("direction"), "domain": None,
                               "reason": "All reference experiments review prior work; the paper reports no newly conducted experiments",
                               "retrospective_experiment_count": len(reference["experiments"])}
                (folder / "report.md").write_text(render_exclusion_report(paper_id, reference, paper) + "\n", encoding="utf-8")
                atomic_json(folder / "case_result.json", case_result)
                state.update(status="excluded", active_stage=None,
                             artifacts={name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                                        for name in EXCLUDED_ARTIFACTS})
                state.pop("error", None)
                atomic_json(state_path, state)
                record(paper_id, case_result)
                logger.info("Paper processing | Excluded: all reference experiments review prior work; replacement required.")
                return "excluded"
            if reference_only:
                state.update(status="reference_ready", active_stage=None)
                atomic_json(state_path, state)
                (folder / "report.md").write_text("# Experiment Plan Alignment\n\nReference experiments are ready; plan generation and comparison are pending.\n", encoding="utf-8")
                record(paper_id, {"paper_id": paper_id, "status": "reference_ready", "title": paper.get("title"),
                                  "dataset_direction": paper.get("direction"), "domain": None,
                                  "new_experiment_count": len(compared),
                                  "retrospective_experiment_count": len(reference["experiments"]) - len(compared)})
                return "reference_ready"
            check_stop()
            idea_source = research_paragraphs(paper, source)
            idea = _stage(state, "idea_extraction", folder / "idea.json",
                lambda: extract_idea(planning_client, idea_source, idea_tokens), state_path,
                fingerprint=digest([generation_hash, idea_revision(), planning_client.model, idea_tokens]),
                provenance=stage_provenance(planning_client, idea_tokens), resume=resume)
            check_stop()
            # Only the extracted idea reaches routing, memory selection and planning.
            plan_document = _stage(state, "plan_generation", folder / "plan.json",
                lambda: generate_plan(idea, folder, planning_client, planning_tokens), state_path,
                fingerprint=digest({"input": planning_input(idea), "implementation": revision,
                    "validation": inspect.getsource(generate_plan), "model": planning_client.model,
                    "max_tokens": planning_tokens}),
                provenance=stage_provenance(planning_client, planning_tokens), resume=resume)
            state["active_stage"] = "planning_exports"
            atomic_json(state_path, state)
            ensure_planning_exports(idea, plan_document, folder)
            check_stop()
            plan = plan_document["structured_plan"]
            alignment = _stage(state, "plan_alignment", folder / "alignment.json",
                lambda: _sample_until_valid(lambda: compare_plan(alignment_client, source, reference, plan, alignment_tokens, idea=idea)),
                state_path,
                fingerprint=digest({"source": paper["reference_digest"], "reference": digest(reference), "plan": digest(plan),
                    "research_idea": planning_input(idea),
                    "implementation": evaluation_revisions["plan_alignment"],
                    "model": alignment_client.model, "max_tokens": alignment_tokens}),
                provenance=stage_provenance(alignment_client, alignment_tokens), resume=resume)
            state["active_stage"] = "report_generation"
            state["stages"]["report_generation"] = {"status": "running"}
            atomic_json(state_path, state)
            logger.info("Report generation | Started.")
            (folder / "report.md").write_text(render_alignment_report(paper_id, alignment, reference, plan, source, paper) + "\n", encoding="utf-8")
            origins = {role: state["stages"][stage]["provenance"] for role, stage in (
                ("planning", "plan_generation"), ("reference", "reference_annotation"), ("alignment", "plan_alignment"))}
            atomic_json(folder / "provenance.json", {**base, "generation_sha256": generation_hash,
                "reference_source_digest": digest(source), "workflow": "experiment_e3",
                "idea": state["stages"]["idea_extraction"]["provenance"],
                "clients": {role: origin["client"] for role, origin in origins.items()},
                "request_timeout_seconds": {role: origin["request_timeout_seconds"] for role, origin in origins.items()},
                "stages": origins,
                "requested_clients": {role: _client_identity(client) for role, client in clients.items()}})
            originals = {e["experiment_id"]: e for e in compared}
            # The domain follows the long-term memory taxonomy chosen by routing.
            case_result = {"paper_id": paper_id, "status": "completed", "consistency_rate": alignment["consistency_rate"],
                "title": paper.get("title"), "dataset_direction": paper.get("direction"),
                "domain": plan_document["domain_routing"].get("domain_path", "Awaiting annotation"),
                "domain_routing": plan_document["domain_routing"],
                "retrospective_experiment_count": len(reference["experiments"]) - len(compared),
                "experiments": [{"experiment_id": a["reference_experiment_id"],
                                 "name": originals[a["reference_experiment_id"]]["name"],
                                 "category": originals[a["reference_experiment_id"]]["category"],
                                 "consistent": a["consistent"]}
                                for a in alignment["alignments"]]}
            atomic_json(folder / "case_result.json", case_result)
            state["stages"]["report_generation"]["status"] = "completed"
            state.update(status="completed", active_stage=None, consistency_rate=alignment["consistency_rate"],
                         artifacts={name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                                    for name in PAPER_ARTIFACTS})
            state.pop("error", None)
            atomic_json(state_path, state)
            record(paper_id, case_result)
            logger.info("Report generation | Completed: paper=%s, aligned experiments=%.0f%%.", paper_id, 100 * alignment["consistency_rate"])
            return "completed"
        except (Exception, KeyboardInterrupt) as exc:
            status = "paused" if isinstance(exc, KeyboardInterrupt) else "failed"
            if status == "paused":
                stop.set()
            with lock:
                finished = results.get(paper_id, {}).get("status") in FINISHED_ARTIFACTS
            if not finished:
                state.update(status=status, error=f"{type(exc).__name__}: {exc}")
                if state.get("active_stage") in state["stages"]:
                    state["stages"][state["active_stage"]]["status"] = status
                atomic_json(state_path, state)
                (folder / "report.md").write_text("# Experiment Plan Alignment\n\nThis paper is not yet complete. "
                    f"Status: {status}; stage: {state.get('active_stage')}.\n", encoding="utf-8")
                failure = {"paper_id": paper_id, "status": status, "stage": state.get("active_stage"),
                           "error": f"{type(exc).__name__}: {exc}"}
                if status == "failed":
                    record(paper_id, failure)
                else:
                    with lock:
                        results[paper_id] = failure
            log = logger.warning if status == "paused" else logger.error
            log("Paper processing | %s: paper=%s, stage=%s; reason=%s; state saved; --resume reuses completed stages.",
                "Paused" if status == "paused" else "Failed", paper_id, task_label(state.get("active_stage")),
                f"{type(exc).__name__}: {exc}")
            return status
        finally:
            CURRENT_PAPER.reset(context)

    summary("running")
    pending = [(index, paper) for index, paper in enumerate(papers, 1) if paper["paper_id"] not in results]
    for index, paper in enumerate(papers, 1):
        if paper["paper_id"] in results:
            logger.info("Paper processing | Reusing completed paper %d/%d: %s.", index, len(papers), paper["paper_id"])
    if workers == 1:
        prepared_papers = iter_prepared_papers(manifest_path, materials_dir, selection_map,
            paper_ids=[p["paper_id"] for p in papers]) if materials_dir is not None else None
        for index, paper in pending:
            status = process(index, paper, prepared_papers)
            # A failed preparation ends the material stream; a pause ends the batch.
            if status == "paused" or (status == "failed" and results[paper["paper_id"]]["stage"] == "material_preparation"):
                if prepared_papers is not None:
                    prepared_papers.close()
                break
    else:
        queue = list(pending)

        def worker() -> None:
            while not stop.is_set():
                with lock:
                    if not queue:
                        return
                    index, paper = queue.pop(0)
                process(index, paper)

        threads = [threading.Thread(target=worker, name=f"paper-worker-{n + 1}", daemon=True)
                   for n in range(min(workers, len(queue)))]
        logger.info("Paper processing | Concurrent run: workers=%d, pending papers=%d.", len(threads), len(queue))
        for thread in threads:
            thread.start()
        try:
            while any(thread.is_alive() for thread in threads):
                for thread in threads:
                    thread.join(.5)
        except KeyboardInterrupt:
            stop.set()
            logger.warning("Paper processing | Pause requested: active papers will finish the current stage and save state; press Ctrl+C again to exit immediately.")
            try:
                while any(thread.is_alive() for thread in threads):
                    for thread in threads:
                        thread.join(.5)
            except KeyboardInterrupt:
                logger.warning("Paper processing | Exiting immediately; incomplete stages will rerun with --resume.")
    with lock:
        statuses = [results.get(p["paper_id"], {}).get("status", "pending") for p in papers]
    status = "paused" if stop.is_set() else "failed" if "failed" in statuses or "pending" in statuses else "completed"
    logger.info("Paper processing | Batch finished: papers=%d, comparisons completed=%d, excluded=%d, failed=%d, status=%s.", len(papers),
                statuses.count("completed"), statuses.count("excluded"), statuses.count("failed"), STATUS_LABELS.get(status, status))
    return summary(status)
