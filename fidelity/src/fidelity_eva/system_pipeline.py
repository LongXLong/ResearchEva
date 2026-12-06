"""System-function and workflow fidelity pipeline.

The pipeline keeps paper extraction, repository discovery, function assessment,
and workflow assessment as separate bounded stages. It uses targeted source reads
and never executes the analyzed repository.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone, timedelta
from dataclasses import replace
from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from uuid import uuid4

from fidelity_eva import system_fidelity
from fidelity_eva.system_paper import (
    complete_block_coverage, ensure_block_commitments, separate_data_handling_blocks,
)
from fidelity_eva.paper_projection import (
    normalize_capabilities, project_function_commitments, project_paper_capabilities,
)
from fidelity_eva.paper_artifact import load_paper_artifact
from fidelity_eva.artifacts import publish_result
from fidelity_eva.run_results import build_run_metadata, _chunk_metadata
from fidelity_eva.checkpoints import CheckpointStore, digest
from fidelity_eva.batch_review_execution import batch_enabled, review_commitment_batches, retry_commitment_batches
from fidelity_eva.review_stages import (
    ReviewContext, retry_blocks, corroborate_blocks, corroborate_functions,
    review_flows, flow_dependency_signature, MAX_FLOW_COMPONENTS,
    CORROBORATION_SOURCE_CHARS, CORROBORATION_COMPONENT_CHARS,
)
from fidelity_eva.review_scheduler import _request_context, _failed_task_usage, _review_tasks
from fidelity_eva.source_retrieval import SourceRetriever, TARGETED_SOURCE_CHARS
from fidelity_eva.system_report import (
    case_label,
    _safe_name,
    _consistency_label,
    _cn_number,
    _display_path,
    _one_line,
    _boundary_under_review,
    _overall_verdict,
    _closing_statement,
    _verdict_summary,
    _location_cell,
    _display_locations,
    _report_items,
    _subject_line,
    _implementation_sentence,
    _trim_excluded_sections,
    _scope_note_lines,
    _render_report_item,
    render_system_fidelity_report,
    _md,
)
from fidelity_eva.execution_state import flow_scope, ExecutionTracker, project_execution
from fidelity_eva.llm.client import build_client
from fidelity_eva.llm.config import LLMConfig
from fidelity_eva.llm.service import LLMFidelityService
from fidelity_eva.models import LLMUsage, to_plain
from fidelity_eva.paper import load_paper_system_sections
from fidelity_eva.progress import Progress, stage
from fidelity_eva.repo_scan import scan_repository
from fidelity_eva.run_manifest import capture_inputs, verify_inputs, evaluator_identity, effective_run_settings, cache_sampling_summary, file_sha256


MAX_REVIEW_WORKERS = 2
MAX_FUNCTION_CANDIDATES = 4
#: Components one block review may carry: the union of its functions' candidates.
MAX_BLOCK_CANDIDATES = 12
#: Growth steps for the candidate caps. A larger index has a longer ranked
#: tail, so a fixed cap -- not the packet budget, which trims fairly and keeps
#: every candidate visible -- would decide what a review can ever see. One
#: extra slot per 500 indexed symbols tracks the index, and the caps stay low
#: enough that the packet budget remains the real bound.
FUNCTION_CANDIDATE_STEP = 1_000
BLOCK_CANDIDATE_STEP = 500
SCALED_FUNCTION_CANDIDATE_CAP = 8
SCALED_BLOCK_CANDIDATE_CAP = 24


def function_candidate_limit(indexed_components: int) -> int:
    return min(
        SCALED_FUNCTION_CANDIDATE_CAP,
        MAX_FUNCTION_CANDIDATES + indexed_components // FUNCTION_CANDIDATE_STEP,
    )


def block_candidate_limit(indexed_components: int) -> int:
    return min(
        SCALED_BLOCK_CANDIDATE_CAP,
        MAX_BLOCK_CANDIDATES + indexed_components // BLOCK_CANDIDATE_STEP,
    )
#: Pauses before each in-run retry pass for blocks a gateway failure left open.
BLOCK_RETRY_PAUSES = (15.0, 45.0)




def run_system_fidelity_analysis(
    paper_path: Path | str,
    code_root: Path | str,
    llm_config: LLMConfig,
    *,
    max_pages: int | None = None,
    llm_client: Any = None,
    progress: Progress | None = None,
    max_workers: int = MAX_REVIEW_WORKERS,
    frozen_paper_result: system_fidelity.SystemFidelityResult | None = None,
    paper_artifact: Path | str | None = None,
    checkpoint_dir: Path | str | None = None,
    resume: bool = False,
) -> system_fidelity.SystemFidelityResult:
    """Run with optional durable checkpoints; resume keeps the original budget."""
    if resume and checkpoint_dir is None:
        raise ValueError("resume requires checkpoint_dir")
    manager = CheckpointStore(checkpoint_dir, resume=resume) if checkpoint_dir is not None else nullcontext(None)
    with manager as checkpoint:
        return _run_system_fidelity_analysis(paper_path, code_root, llm_config, max_pages=max_pages,
                                            llm_client=llm_client, progress=progress, max_workers=max_workers,
                                            frozen_paper_result=frozen_paper_result, paper_artifact=paper_artifact, checkpoint=checkpoint)


def _run_system_fidelity_analysis(
    paper_path, code_root, llm_config, *, max_pages, llm_client, progress, max_workers,
    frozen_paper_result, paper_artifact, checkpoint,
) -> system_fidelity.SystemFidelityResult:
    """Run the explicit, evidence-centered system-fidelity mode."""
    run_started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    run_id = uuid4().hex
    if checkpoint is not None and checkpoint.resume:
        run_id, started_utc = checkpoint.meta["run_id"], checkpoint.meta["started_utc"]
    paper_raw_start = file_sha256(Path(paper_path))
    artifact = load_paper_artifact(paper_artifact, paper_path) if paper_artifact is not None else None
    if artifact is not None and frozen_paper_result is not None:
        raise ValueError("paper_artifact and frozen_paper_result are mutually exclusive")
    if artifact is not None:
        frozen_paper_result = artifact.result
        frozen_paper_result.run_metadata["paper_sha256"] = artifact.paper_extracted_sha256
        if max_pages is None:
            max_pages = artifact.metadata.get("pdf_page_limit")
    llm_config = replace(llm_config, run_budget=None, cache_namespace=run_id if llm_config.cache_mode == "refresh" else None)
    client = llm_client or build_client(llm_config)
    service = LLMFidelityService(client, llm_config, progress=progress)
    execution = ExecutionTracker()
    if artifact is not None:
        execution.plan("paper_artifact_load", "paper_document", artifact.sha256)
        execution.finish("paper_artifact_load", "paper_document", artifact.sha256, "completed")
    service.execution_tracker = execution
    stage_seconds: dict[str, float] = {}
    usages: list[LLMUsage] = []
    task_usages: list[dict[str, Any]] = []
    issues: list[str] = []
    material_selection_records: list[dict[str, Any]] = []
    corroboration_records: list[dict[str, Any]] = []
    behavior_followups: list[dict[str, Any]] = []

    mark = time.perf_counter()
    with stage("paper_system_section_load", progress):
        selection = load_paper_system_sections(Path(paper_path), max_pages)
    if artifact is not None and selection.source_sha256 != artifact.paper_extracted_sha256:
        raise ValueError("paper-artifact extracted text does not match the current paper conversion")
    paper_batches = system_fidelity.build_system_description_batches(
        selection.source_spans,
        selection.chunks,
    )
    included_paper_span_ids = [span_id for batch in paper_batches for span_id in batch.span_ids]
    omitted_paper_span_count = len(selection.source_spans) - len(included_paper_span_ids)
    stage_seconds["paper_system_section_load"] = time.perf_counter() - mark

    pre_scanned = None
    if checkpoint is not None:
        # Validate both the file set and bytes before replay or any new request.
        pre_scanned = scan_repository(Path(code_root))
        initial_repository = system_fidelity.build_repository_index(pre_scanned)
        identity = {"inputs": capture_inputs(Path(paper_path), selection.source_sha256, initial_repository,
                                              paper_raw_sha256=paper_raw_start),
                    "paper_path": str(Path(paper_path).resolve()), "code_root": str(Path(code_root).resolve()),
                    "evaluator_source": evaluator_identity()["source_sha256"],
                    "settings": effective_run_settings(llm_config, max(1, min(int(max_workers), MAX_REVIEW_WORKERS))),
                    "max_pages": max_pages,
                    "frozen_paper": digest(frozen_paper_result.paper_system) if frozen_paper_result else None,
                    "paper_artifact": artifact.sha256 if artifact is not None else None}
        checkpoint.bind(identity, run_id=run_id, started_utc=started_utc)
        checkpoint.attach(service)
        if checkpoint.done("final"):
            result = deepcopy(checkpoint.state["result"])
            result.run_metadata["checkpoint_recovery"] = checkpoint_metadata(checkpoint, service)
            from fidelity_eva.final_scoring import apply_v5_scoring
            apply_v5_scoring(result)
            project_execution(result)
            return result

    if frozen_paper_result is None:
        for batch in paper_batches:
            execution.plan("paper_system_extract", "paper_batch", batch.batch_id)
    else:
        execution.plan("paper_system_extract", "paper_document", selection.source_sha256)
    mark = time.perf_counter()
    with stage("paper_system_extract", progress):
        if checkpoint is not None and checkpoint.state is not None:
            paper_system = deepcopy(checkpoint.state["result"].paper_system)
            usage = LLMUsage(stage="paper_system_extract", calls=0)
            extraction_issues = []
            if frozen_paper_result is not None:
                paper_batches = []
        elif frozen_paper_result is not None:
            if frozen_paper_result.run_metadata.get("paper_sha256") != selection.source_sha256:
                raise ValueError("Frozen Paper IR belongs to different extracted paper content.")
            paper_system = deepcopy(frozen_paper_result.paper_system)
            selected_text = "\n".join(item.text for item in selection.source_spans)
            if any(item.kind == "paper_quote" and not system_fidelity.quote_is_anchored(item.quote, selected_text)
                   for item in paper_system.evidence):
                raise ValueError("Frozen Paper IR contains a quote unanchored in the current selected paper.")
            usage = LLMUsage(stage="paper_system_extract", calls=0, cache_source="frozen_paper_ir")
            extraction_issues = ["Paper IR is frozen; this is a code-review experiment, not full-flow fresh extraction."]
            paper_batches = []
        else:
            with _request_context(service, "paper_document", selection.source_sha256, "extraction"):
                paper_system, usage, extraction_issues = service.extract_paper_system_description(
                    selection.source_spans, selection.chunks, paper_batches,
                )
    if frozen_paper_result is not None:
        execution.finish("paper_system_extract", "paper_document", selection.source_sha256, "completed", reason_code="frozen_paper_ir", usage=usage)
    else:
        for row in service.paper_batch_results:
            execution.finish("paper_system_extract", "paper_batch", row["batch_id"], row.get("execution_status", "unknown"), reason_code=row.get("reason_code", ""), usage=row.get("usage"))
    usages.append(usage)
    task_usages.append({
        "subject_type": "paper_document",
        "subject_id": selection.source_sha256,
        "usage": to_plain(usage),
    })
    issues.extend(extraction_issues)
    paper_system.paper_locator = str(Path(paper_path).resolve())
    paper_system.caveats.extend(selection.caveats)
    if omitted_paper_span_count:
        paper_system.caveats.append(
            f"{omitted_paper_span_count} selected paper sentence spans did not fit the system-extraction context budget."
        )
    stage_seconds["paper_system_extract"] = time.perf_counter() - mark

    execution.plan("repository_scan_and_index", "repository", str(Path(code_root).resolve()))
    mark = time.perf_counter()
    with stage("repository_scan_and_index", progress):
        snapshot = pre_scanned or scan_repository(Path(code_root))
        repository = system_fidelity.build_repository_index(snapshot)
        input_manifest = capture_inputs(Path(paper_path), selection.source_sha256, repository, paper_raw_sha256=paper_raw_start)
        if checkpoint is not None:
            input_manifest = checkpoint.meta["identity"]["inputs"]
    stage_seconds["repository_scan_and_index"] = time.perf_counter() - mark
    execution.finish("repository_scan_and_index", "repository", repository.root, "completed")
    # Extraction runs per paper batch, so it only deduplicates within one batch.
    # Across batches the same promise arrives worded twice, and each copy would
    # become its own review unit and its own follow-up work. Fold restatements
    # together before anything downstream is planned or measured from them.
    if artifact is None:
        paper_system, normalization_issues = normalize_capabilities(paper_system)
        issues.extend(normalization_issues)
    applicability_exclusions = [
        f"{function.name} ({function.function_id}; basis: {function.applicability_basis})"
        for function in paper_system.functions
        if function.code_review_applicability == "not_applicable"
    ]
    scope_notes = [
        "Static call paths are repository candidates, not evidence of actual execution.",
        "Tests, documentation, configuration, and data files are indexed by role and are not behavioral evidence.",
        "This analysis did not execute any program in the target repository.",
    ]
    if applicability_exclusions:
        scope_notes.append(
            "Merged review found that the following capabilities do not require implementation in this repository; excluded from code review: "
            + "；".join(applicability_exclusions)
        )
    # Last point before the repository is handed to the result. Every internal
    # producer of relations has had its chance by now, and at least one of them can
    # name a component an earlier merge replaced: GeoVisA11y's four runs were
    # rejected twice for "code relation CR_x: unknown target component CC_y" even
    # after the prune inside build_repository_index and merge_targeted_scan. Pruning
    # here makes the reported index self-consistent whatever the pipeline did, which
    # is the property the validator actually checks.
    system_fidelity.prune_dangling_relations(repository)
    result = system_fidelity.SystemFidelityResult(
        paper_system=paper_system,
        repository=repository,
        scope_notes=scope_notes,
        behavior_requirements=system_fidelity.build_behavior_requirements(paper_system),
        stage_tasks=execution.tasks,
        execution_scope={"recording": "native", "block_review": llm_config.block_review,
                         "commitment_batch_review": bool(llm_config.commitment_batch_review
                             and llm_config.retrieval_mode == "agent" and not llm_config.detailed_review),
                         "detailed_review": llm_config.detailed_review, "paper_document_id": selection.source_sha256,
                         "paper_source": "paper_artifact" if artifact else "frozen_paper_ir" if frozen_paper_result is not None else "fresh_extraction",
                         **({"paper_artifact_sha256": artifact.sha256} if artifact is not None else {}),
                         "paper_batch_ids": [batch.batch_id for batch in paper_batches]},
    )
    if checkpoint is not None and checkpoint.state is not None:
        result = deepcopy(checkpoint.state["result"])
        paper_system, repository = result.paper_system, result.repository
        execution.tasks = result.stage_tasks
        execution._by_id = {task.task_id: task for task in execution.tasks}
    execution.plan_reviews(result, llm_config)
    execution.plan("paper_block_project", "paper_document", selection.source_sha256,
                   obligation="required" if llm_config.block_review else "disabled",
                   reason_code="" if llm_config.block_review else "mode_disabled")

    initial_function_mappings = system_fidelity.propose_function_mappings(
        paper_system,
        repository,
    )
    initial_function_mappings = system_fidelity.expand_function_candidates(
        paper_system,
        snapshot,
        repository,
        initial_function_mappings,
    )
    # The shortlist is computed either way; recording it keeps one paper
    # function traceable to the code the run looked at for it, even in block
    # mode, where the per-function verdicts stay unset on purpose.
    result.function_candidates = list(initial_function_mappings)
    mapping_by_function = {item.function_id: item for item in initial_function_mappings}
    component_by_id = {item.component_id: item for item in repository.components}
    indexed_components = len(repository.components)
    retrieved_by_component: dict[str, tuple[system_fidelity.RetrievedCodeSource, system_fidelity.SystemEvidence]] = {}
    retrieved_limits: dict[str, int] = {}
    dependency_records: list[dict[str, Any]] = []

    retriever = SourceRetriever(repository, issues, dependency_records,
                                expand_dependencies=llm_config.detailed_review)
    retrieve, execution_rows = retriever.retrieve, retriever.execution_rows
    retrieved_by_component = retriever.retrieved_by_component
    retrieved_limits = retriever.retrieved_limits

    # Load shared candidate source once, so functions that share an implementation
    # region do not pay repeated file reads or produce duplicate evidence IDs.
    function_candidates: dict[str, list[tuple[
        system_fidelity.CodeComponent,
        system_fidelity.RetrievedCodeSource,
        system_fidelity.SystemEvidence,
    ]]] = {}
    for function in paper_system.functions:
        mapping = mapping_by_function[function.function_id]
        rows = execution_rows(mapping.component_ids[:function_candidate_limit(indexed_components)],
                              "paper_function", function.function_id)
        function_candidates[function.function_id] = rows

    # Block verification is the default granularity: one review per coarse
    # capability, with the functions inside it kept as evidence detail. The
    # per-function and per-flow reviews stay behind detailed_review for deep
    # dives into a single block.
    worker_count = max(1, min(int(max_workers), MAX_REVIEW_WORKERS))
    retry_log: list[int] = []
    review_ctx = ReviewContext(result, service, llm_config, retriever, progress, worker_count,
                              usages, task_usages, issues, stage_seconds, material_selection_records,
                              corroboration_records, behavior_followups, function_candidates, mapping_by_function,
                              retry_log=retry_log, retry_pauses=BLOCK_RETRY_PAUSES)
    if checkpoint is not None:
        checkpoint.restore_context(review_ctx)
    result.execution_scope["commitment_batch_review"] = bool(batch_enabled(review_ctx))
    def checkpoint_phase(name):
        if name != "final":
            result.run_metadata.update(run_id=run_id, started_utc=started_utc,
                                       task_usage=task_usages, issues=issues,
                                       request_ledger=[to_plain(row) for row in service.request_usage_records()],
                                       source_evidence_packets=service.source_packet_records(),
                                       behavior_corroboration_reviews=behavior_followups,
                                       corroboration_reviews=corroboration_records,
                                       corroboration_material_selection=material_selection_records,
                                       paper_selection={"extraction_batches": service.paper_batch_results},
                                       run_manifest=effective_run_settings(llm_config, worker_count))
            result.run_metadata["commitment_batch_reviews"] = to_plain(review_ctx.batch_review_records)
            result.run_metadata["batch_connection_reviews"] = to_plain(review_ctx.batch_connection_records)
            execution.link_packets(result.run_metadata["source_evidence_packets"])
            project_execution(result)
        if checkpoint is not None:
            checkpoint.save(name, checkpoint.context_state(review_ctx))
    def run_phase(name, action):
        if checkpoint is None or not checkpoint.done(name):
            action()
            checkpoint_phase(name)
    review_ctx.checkpoint_hook = checkpoint_phase
    if checkpoint is not None and not checkpoint.done("indexed"):
        checkpoint_phase("indexed")
    execution.plan_reviews(result, llm_config)
    if llm_config.block_review:
        if checkpoint is None or not checkpoint.done("projected"):
            mark = time.perf_counter()
            with stage("paper_block_project", progress):
                if artifact is not None:
                    blocks = project_function_commitments(paper_system, deepcopy(artifact.result.blocks))
                    block_usage = LLMUsage(stage="paper_block_project", calls=0, cache_source="paper_artifact")
                    projection = None
                else:
                    with _request_context(service, "paper_document", selection.source_sha256, "projection"):
                        projection = project_paper_capabilities(service, paper_system)
                        blocks, block_usage = projection.blocks, projection.block_usage
            usages.append(block_usage)
            task_usages.append({
                "subject_type": "paper_document",
                "subject_id": selection.source_sha256,
                "usage": to_plain(block_usage),
            })
            issues.extend(projection.issues if projection is not None else artifact.metadata.get("issues") or [])
            result.standalone_function_ids = []
            result.run_metadata["block_assignment_standalone_ids"] = list(projection.standalone_ids) if projection else []
            result.run_metadata["presence_fallback_block_ids"] = projection.fallback_ids if projection else []
            result.run_metadata["data_handling_block_ids"] = list(projection.data_handling_ids) if projection else []
            if projection is not None:
                usages.append(projection.assignment_usage)
            result.blocks = blocks
            execution.finish("paper_block_project", "paper_document", selection.source_sha256, "completed", usage=block_usage,
                             reason_code="paper_artifact" if artifact else "")
            for block in blocks:
                execution.plan("paper_block_review_initial", "paper_block", block.block_id, requirement_refs=[r.requirement_ref for r in result.behavior_requirements if r.function_id in block.function_ids and r.scope_decision != "excluded"])
            execution.plan_reviews(result, llm_config)
            stage_seconds["paper_block_project"] = time.perf_counter() - mark
            checkpoint_phase("projected")
        else:
            blocks = result.blocks

        block_inputs: dict[str, tuple[Any, ...]] = {}
        for block in blocks:
            rows: list[tuple[Any, Any, Any]] = []
            seen_components: set[str] = set()
            # Round-robin across the block's functions: taking the union in
            # function order let the first functions crowd out the rest, and a
            # capability whose code sits behind a later function lost its
            # evidence entirely.
            per_function = [function_candidates.get(fn, []) for fn in block.function_ids]
            index = 0
            while any(index < len(rows_for_fn) for rows_for_fn in per_function):
                for rows_for_fn in per_function:
                    if index >= len(rows_for_fn):
                        continue
                    component, source, evidence = rows_for_fn[index]
                    if component.component_id in seen_components:
                        continue
                    seen_components.add(component.component_id)
                    rows.append((component, source, evidence))
                index += 1
            block_inputs[block.block_id] = (
                block, paper_system.functions, paper_system.evidence,
                retriever.initial_block_rows(
                    [row[0].component_id for row in rows[:block_candidate_limit(indexed_components)]],
                    [mapping_by_function[fn].component_ids for fn in block.function_ids
                     if fn in mapping_by_function],
                    block.block_id,
                ),
            )

        def block_error(block_id, status, exc):
            return system_fidelity.BlockMapping(
                block_id=block_id,
                status="insufficient_evidence",
                rationale=f"Block review request did not complete: {str(exc)[:500]}",
                execution_status=status,
            )

        review_ctx.block_error = block_error
        if checkpoint is None or not checkpoint.done("block_initial"):
            review_ctx.block_inputs = block_inputs
            mark = time.perf_counter()
            with stage("paper_block_review", progress):
                if batch_enabled(review_ctx):
                    review_commitment_batches(review_ctx, blocks)
                else:
                    review_ctx.reviewed_blocks = _review_tasks(
                        block_inputs, service.assess_paper_block, block_error,
                        subject_type="paper_block", max_workers=worker_count,
                        usages=usages, task_usages=task_usages, issues=issues,
                    )
            review_ctx.retry_ready_at = time.monotonic() + (review_ctx.retry_pauses[0] if review_ctx.retry_pauses else 0.0)
            review_ctx.retry_ready_utc = (datetime.now(timezone.utc) + timedelta(seconds=review_ctx.retry_pauses[0] if review_ctx.retry_pauses else 0.0)).isoformat()
            stage_seconds["paper_block_review_initial"] = time.perf_counter() - mark
            result.block_mappings = [review_ctx.reviewed_blocks[b.block_id] for b in blocks]
            checkpoint_phase("block_initial")
        if not llm_config.detailed_review:
            run_phase("block_retry", lambda: retry_commitment_batches(review_ctx)
                      if batch_enabled(review_ctx) else retry_blocks(review_ctx))
            run_phase("block_strengthening", lambda: corroborate_blocks(review_ctx))
            if batch_enabled(review_ctx):
                from fidelity_eva.batch_connections import review_batch_connections
                run_phase("batch_connections", lambda: review_batch_connections(review_ctx))

    def function_error(function_id, status, exc):
        candidate = mapping_by_function[function_id]
        return system_fidelity.FunctionMapping(
            function_id=function_id,
            component_ids=list(candidate.component_ids),
            evidence_ids=list(candidate.evidence_ids),
            rationale=f"Semantic review request did not complete: {str(exc)[:500]}",
            execution_status=status,
            semantic_status="insufficient_evidence",
            behavior_checks=[system_fidelity.BehaviorCheck(
                item.requirement_ref, "insufficient_evidence", reason="Review request did not complete.",
                open_questions=["A completed source-grounded review is still required."],
            ) for item in system_fidelity.requirements_for_function(result.behavior_requirements, function_id)],
        )

    if llm_config.detailed_review:
        if checkpoint is None or not checkpoint.done("function_initial"):
            mark = time.perf_counter()
            reviewed_functions = _review_tasks(
                {function.function_id: (function, paper_system.evidence, function_candidates[function.function_id],
                                        system_fidelity.requirements_for_function(result.behavior_requirements, function.function_id))
                 for function in sorted(paper_system.functions, key=lambda function: system_fidelity.behavior_review_scope(function)[0] != "in_scope")
                 if system_fidelity.behavior_review_scope(function)[0] != "excluded"},
                service.assess_system_function, function_error,
                subject_type="paper_function", max_workers=worker_count,
                usages=usages, task_usages=task_usages, issues=issues,
                recover_budget=True,
            )
            for function in paper_system.functions:
                scope, scope_reason = system_fidelity.behavior_review_scope(function)
                if scope == "excluded":
                    # The recorded reason carries the basis: experimental
                    # validation, or an applicability decision with its quotes.
                    reviewed_functions[function.function_id] = system_fidelity.FunctionMapping(
                        function.function_id, rationale=scope_reason,
                    )
                mapping = reviewed_functions[function.function_id]
                candidate_mapping = mapping_by_function[function.function_id]
                if mapping.status == "insufficient_evidence" and not mapping.component_ids:
                    mapping.component_ids = list(candidate_mapping.component_ids)
                    mapping.evidence_ids = list(dict.fromkeys([
                        *candidate_mapping.evidence_ids,
                        *(row[2].evidence_id for row in function_candidates[function.function_id]),
                    ]))
                    if candidate_mapping.component_ids:
                        mapping.rationale = (mapping.rationale + " " if mapping.rationale else "") + "The component IDs remain retrieval candidates, not confirmed mappings."
            stage_seconds["system_function_review_initial"] = time.perf_counter() - mark
            result.function_mappings = [reviewed_functions[f.function_id] for f in paper_system.functions]
            review_ctx.reviewed_functions = reviewed_functions
            review_ctx.function_error = function_error
            checkpoint_phase("function_initial")
        review_ctx.function_error = function_error
        run_phase("first_source_reviews", lambda: corroborate_functions(review_ctx, first_only=True))
        def initial_flows():
            review_flows(review_ctx)
            review_ctx.flow_signatures = {r.relation_id: flow_dependency_signature(result, r, retriever)
                                          for r in paper_system.relations}
        run_phase("flow_initial", initial_flows)
        if llm_config.block_review:
            run_phase("block_retry", lambda: retry_blocks(review_ctx))
            run_phase("block_strengthening", lambda: corroborate_blocks(review_ctx))
        run_phase("function_strengthening", lambda: corroborate_functions(review_ctx, first_only=False))
        def refresh_flows():
            changed = {r.relation_id for r in paper_system.relations
                       if review_ctx.flow_signatures[r.relation_id] != flow_dependency_signature(result, r, retriever)}
            if changed:
                review_ctx.flow_history = [{"relation_id": m.relation_id, "initial_mapping": to_plain(m),
                                           "previous_mapping": to_plain(m), "previous_signature": review_ctx.flow_signatures[m.relation_id],
                                           "current_signature": flow_dependency_signature(result, next(r for r in paper_system.relations if r.relation_id == m.relation_id), retriever)}
                                           for m in result.flow_mappings if m.relation_id in changed]
                review_flows(review_ctx, relation_ids=changed)
        run_phase("flow_refresh", refresh_flows)
    flow_history = review_ctx.flow_history

    def aggregate_blocks() -> None:
        # Pair by block_id, not by position: the batch path filters block_mappings
        # down to the blocks it reviewed, so the two lists can differ in length or
        # order, and a positional zip wrote one block's semantic status onto
        # another's.
        by_id = {mapping.block_id: mapping for mapping in result.block_mappings}
        for block in result.blocks:
            mapping = by_id.get(block.block_id)
            if mapping is None:
                continue
            requirements = [item for item in result.behavior_requirements if item.function_id in block.function_ids]
            checks = [check for item in result.function_mappings if item.function_id in block.function_ids
                      for check in item.behavior_checks]
            mapping.semantic_status = system_fidelity.aggregate_semantic_status(requirements, checks)
            relevant = {item.relation_id for item in paper_system.relations
                        if item.source_function_id in block.function_ids or item.target_function_id in block.function_ids}
            flows = [item for item in result.flow_mappings if item.relation_id in relevant
                     and flow_scope(next(r for r in paper_system.relations if r.relation_id == item.relation_id), paper_system)[0] != "excluded"]
            if any(item.status == "inconsistent" and item.execution_status == "completed" for item in flows):
                mapping.semantic_status = "inconsistent"
            elif mapping.semantic_status == "consistent" and any(
                item.status != "consistent" or item.execution_status != "completed" for item in flows
            ):
                mapping.semantic_status = "insufficient_evidence"

    aggregate_blocks()
    if not result.blocks and not llm_config.detailed_review:
        result.function_mappings = [system_fidelity.FunctionMapping(
            item.function_id, rationale="Presence mode did not project a block; detailed review was not scheduled.",
        ) for item in paper_system.functions]
        result.flow_mappings = [system_fidelity.FlowMapping(item.relation_id) for item in paper_system.relations]

    result.run_metadata = build_run_metadata(review_ctx, run_id=run_id, started_utc=started_utc,
                                            run_started=run_started, selection=selection,
                                            paper_batches=paper_batches, snapshot=snapshot,
                                            frozen_paper_result=frozen_paper_result, max_pages=max_pages,
                                            included_paper_span_ids=included_paper_span_ids,
                                            omitted_paper_span_count=omitted_paper_span_count)
    input_changes = verify_inputs(input_manifest, Path(paper_path), repository)
    if artifact is not None:
        result.run_metadata["paper_source"] = "paper_artifact"
        result.run_metadata["paper_artifact"] = {"path": artifact.path, "sha256": artifact.sha256,
                                               "source_quality": artifact.metadata}
        try:
            if file_sha256(Path(artifact.path)) != artifact.sha256:
                input_changes.append({"path": artifact.path, "reason": "paper_artifact_changed_during_run"})
        except OSError:
            input_changes.append({"path": artifact.path, "reason": "paper_artifact_unreadable_at_completion"})
    result.run_metadata["input_manifest"] = {**input_manifest, "changes_during_run": input_changes}
    result.run_metadata["run_manifest"] = {
        "run_id": run_id, "evaluator": evaluator_identity(),
        **effective_run_settings(llm_config, worker_count),
        "sampling": cache_sampling_summary(result.run_metadata["request_ledger"]),
    }
    if input_changes:
        issues.append("Inputs changed during the run; results require rechecking against a frozen snapshot.")
        changed_paths = {row["path"] for row in input_changes}
        for mapping in result.function_mappings:
            for check in mapping.behavior_checks:
                if "paper" in changed_paths or any(reference.locator.rsplit(":", 1)[0].replace("\\", "/") in changed_paths
                                                   for reference in check.code_references):
                    check.status = "insufficient_evidence"
                    check.open_questions.append("Input changed during review; repeat against frozen inputs.")
            mapping.semantic_status = system_fidelity.aggregate_semantic_status(
                system_fidelity.requirements_for_function(result.behavior_requirements, mapping.function_id), mapping.behavior_checks,
            )
        aggregate_blocks()
    execution.link_packets(result.run_metadata["source_evidence_packets"])
    project_execution(result)
    # The last mutation of the index happens after the result object exists:
    # expand_function_candidates runs past the construction site, and it appends
    # relations to the very repository the result holds. A prune before
    # construction therefore ran too early, which is why GeoVisA11y stayed invalid
    # across three attempts. This is the final point before validation, so the index
    # the validator sees is the index the caller receives.
    system_fidelity.prune_dangling_relations(result.repository)
    from fidelity_eva.final_scoring import apply_v5_scoring
    apply_v5_scoring(result)
    validation_errors = system_fidelity.validate_system_result(result)
    if validation_errors:
        result.scope_notes.append("Structured-result validation found reference or status issues; see run_metadata.validation_errors.")
        result.run_metadata["validation_errors"] = validation_errors
    execution.link_packets(result.run_metadata["source_evidence_packets"])
    project_execution(result)
    from fidelity_eva.semantic_audit import validation_boundary
    result.run_metadata["validation_boundary"] = validation_boundary(result)
    if checkpoint is not None:
        result.run_metadata["checkpoint_recovery"] = checkpoint_metadata(checkpoint, service)
        checkpoint_phase("final")
    return result


def checkpoint_metadata(checkpoint, service):
    records = checkpoint.records()
    return {"directory": str(checkpoint.directory.resolve()), "resumed": checkpoint.resume,
            "segments": checkpoint.meta["segments"], "completed_phases": list(checkpoint.completed),
            "unknown_request_outcomes": [row["request_id"] for row in records if row["state"] == "started"],
            "budget": {"input_tokens_charged_or_reserved": service._run_budget.input_tokens,
                       "output_tokens_charged_or_reserved": service._run_budget.output_tokens},
            "policy": "same inputs/source/settings; original deadline includes downtime; unknown outcomes are not resent"}


def write_system_fidelity_outputs(
    result: system_fidelity.SystemFidelityResult,
    output_dir: Path | str,
    *,
    write_report: bool = True,
) -> dict[str, str]:
    """Persist the complete structured result and a report derived from it."""
    from fidelity_eva.final_scoring import apply_v5_scoring
    apply_v5_scoring(result)
    project_execution(result)
    return publish_result(result, Path(output_dir), render_system_fidelity_report(result) if write_report else None)
