"""Assemble run metadata from the same review context used by checkpoints."""
from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
from typing import Any
from fidelity_eva.models import to_plain


def _packet_with_digest(packet: dict[str, Any]) -> dict[str, Any]:
    """Add the digest that answers "did two runs send the same material?".

    The digest covers each offered row's identity, source text and truncation
    flag, in order. Comparing two runs' packets by eye cannot separate a
    re-ordered packet from a re-selected one, and a re-ordered packet is a
    different prompt with a different cache key.
    """
    material = [[row.get("component_id"), row.get("source_hash"), row.get("truncated"),
                 row.get("path"), row.get("locator")] for row in packet.get("offered") or []]
    digest = hashlib.sha256(json.dumps(material, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return {**packet, "packet_sha256": digest.hexdigest()}

def _chunk_metadata(selection: Any, included_span_ids: list[str]) -> list[dict[str, Any]]:
    """Outline of the Markdown chunks, with how much of each reached the model."""
    included = set(included_span_ids)
    sentences_by_chunk: dict[str, set[str]] = {}
    for span in selection.source_spans:
        if span.kind != "sentence":
            continue
        key = span.section_id or span.section_label
        sentences_by_chunk.setdefault(key, set()).add(span.span_id)
    rows: list[dict[str, Any]] = []
    for chunk in selection.chunks:
        ids = sentences_by_chunk.get(chunk.chunk_id, set())
        rows.append({
            **chunk.outline_row(),
            "shown_sentences": len(ids & included),
            "omitted_for_context_budget": len(ids - included),
        })
    return rows

def build_run_metadata(ctx, *, run_id, started_utc, run_started, selection,
                       paper_batches, snapshot, frozen_paper_result, max_pages,
                       included_paper_span_ids, omitted_paper_span_count):
    result, service, llm_config = ctx.result, ctx.service, ctx.config
    repository = result.repository
    stage_seconds, task_usages, usages, issues = ctx.stage_seconds, ctx.task_usages, ctx.usages, ctx.issues
    material_selection_records = ctx.material_selection_records
    corroboration_records, behavior_followups = ctx.corroboration_records, ctx.behavior_followups
    flow_history, retry_log = ctx.flow_history, ctx.retry_log
    dependency_records = ctx.retriever.dependency_records
    retrieved_by_component = ctx.retriever.retrieved_by_component
    batch_results_by_id = {row["batch_id"]: row for row in service.paper_batch_results}
    if issues:
        result.scope_notes.append("Some extraction, retrieval, or review stages require attention; see run_metadata.issues.")
    return {
        "run_id": run_id,
        "started_utc": started_utc,
        "elapsed_seconds": round(time.perf_counter() - run_started, 3),
        "stage_seconds": {key: round(value, 3) for key, value in stage_seconds.items()},
        "model": llm_config.model,
        "analysis_mode": "system_fidelity",
        "sampling_kind": "fixed_paper_ir_code_review" if frozen_paper_result is not None else "end_to_end",
        "paper_sha256": selection.source_sha256,
        "block_review_retry_passes": len(retry_log),
        "corroboration_material_selection": material_selection_records,
        "corroboration_reviews": corroboration_records,
        "retrieval_sessions": {key: {name: to_plain(value) for name, value in session.items() if name != "rows"}
                               for key, session in getattr(ctx, "search_sessions", {}).items()},
        "behavior_corroboration_reviews": behavior_followups,
        "commitment_batch_reviews": to_plain(ctx.batch_review_records),
        "source_review_plans": to_plain(ctx.source_review_plans),
        "batch_connection_reviews": to_plain(ctx.batch_connection_records),
        "flow_refresh_history": flow_history,
        "flow_dependency_refreshes": flow_history,
        "source_evidence_packets": [_packet_with_digest(packet)
                                    for packet in service.source_packet_records()],
        "paper_selection": {
            "selection_policy": selection.selection_policy,
            "source_sentence_count": selection.source_sentence_count,
            "excluded_sentence_span_ids": selection.excluded_sentence_span_ids,
            "selected_sections": selection.selected_sections,
            "omitted_sections": selection.omitted_sections,
            "section_decisions": selection.section_decisions,
            "omitted_operation_sentences": selection.omitted_operation_sentences,
            "omission_review": selection.omission_review,
            "selected_sentence_spans": len(selection.source_spans),
            "included_sentence_span_ids": included_paper_span_ids,
            "extraction_batches": [
                {"batch_id": batch.batch_id, "chunk_id": batch.chunk_id,
                 "chunk_ids": batch.chunk_ids, "span_ids": batch.span_ids,
                 "sentence_count": len(batch.spans), "prompt_chars": len(batch.prompt),
                 **batch_results_by_id[batch.batch_id]}
                for batch in paper_batches
            ],
            "omitted_for_context_budget": omitted_paper_span_count,
            "blocks": [
                {
                    "block_id": block.block_id,
                    "name": block.name,
                    "purpose": block.purpose,
                    "function_ids": list(block.function_ids),
                    "evidence_ids": list(block.evidence_ids),
                    **({"status": mapping.status,
                        "entry_points": list(mapping.entry_points),
                        "code_locations": list(mapping.code_locations),
                        "inputs": list(mapping.inputs),
                        "outputs": list(mapping.outputs),
                        "rationale": mapping.rationale}
                       if (mapping := next((item for item in result.block_mappings
                                            if item.block_id == block.block_id), None))
                       else {}),
                }
                for block in result.blocks
            ],
            "text_backend": selection.text_backend,
            "chunks": _chunk_metadata(selection, included_paper_span_ids),
            "function_merge_review": (
                service.paper_merge_review.as_row()
                if getattr(service, "paper_merge_review", None) is not None
                else None
            ),
            "merge_batches": list(getattr(service, "paper_merge_batch_results", [])),
            "evidence_recovery": list(getattr(service, "paper_evidence_recovery", [])),
            "pending_functions": to_plain(result.paper_system.pending_functions),
            "grounding_audit": to_plain(result.paper_system.grounding_audit),
            "max_pages": max_pages,
        },
        "repository_hash": repository.repository_hash,
        "execution_dependencies": dependency_records,
        "retrieved_source_packets": [{"component_id": component_id,
                                      "evidence_id": evidence.evidence_id,
                                      "source_hash": source.source_hash,
                                      "line_ranges": source.line_ranges,
                                      "priority_lines": source.priority_lines,
                                      "statement_ranges": source.statement_ranges,
                                      "truncated": source.truncated}
                                     for component_id, (source, evidence) in retrieved_by_component.items()],
        "repository_scan": {
            "file_count": snapshot.file_count,
            "source_file_count": snapshot.source_file_count,
            "languages": snapshot.languages,
            "entry_candidates": snapshot.entry_candidates,
            "scan_truncated": snapshot.scan_truncated,
            "omitted_file_count": snapshot.omitted_file_count,
            "index_limits": repository.scan_limits,
        },
        "usage": [to_plain(item) for item in usages],
        "task_usage": task_usages,
        "request_ledger": [dict(to_plain(row), run_id=run_id) for row in
                           getattr(service, "request_usage_records", lambda: [])()],
        "issues": issues,
    }
