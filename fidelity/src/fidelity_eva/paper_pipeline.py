"""A reproducible paper-only run through the production capability blocks."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import zipfile

from fidelity_eva.llm.client import LLMCallError, build_client
from fidelity_eva.llm.service import LLMFidelityService
from fidelity_eva.models import to_plain
from fidelity_eva.paper import DEFAULT_MAX_PAGES, locate_paper_system_sections, read_document_text_with_backend
from fidelity_eva.paper_projection import project_paper_capabilities
from fidelity_eva.run_manifest import effective_run_settings, evaluator_identity, file_sha256
from fidelity_eva.system_behavior import behavior_review_scope
from fidelity_eva.system_ir import SystemDescription
from fidelity_eva.system_paper import build_system_description_batches


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(to_plain(value), ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


class RecordingPaperService(LLMFidelityService):
    """Persist each logical call, including failures, without transport credentials."""

    def __init__(self, client, config, output):
        super().__init__(client, config)
        self.output = Path(output)
        self.paper_calls = []
        self._paper_call_lock = threading.Lock()

    def _complete_json_cached(self, *args, **kwargs):
        with self._paper_call_lock:
            record = {'index': len(self.paper_calls) + 1, 'status': 'started',
                      **{key: deepcopy(kwargs.get(key)) for key in
                         ('stage', 'prompt_version', 'input_value', 'system', 'prompt')}}
            self.paper_calls.append(record)
        path = self.output / 'calls' / f"call_{record['index']:03d}.json"
        _write_json(path, record)
        try:
            raw, usage = super()._complete_json_cached(*args, **kwargs)
        except Exception as exc:
            record.update(status='failed', error=f'{type(exc).__name__}: {str(exc)[:500]}')
            _write_json(path, record)
            raise
        record.update(status='completed', response=to_plain(raw), usage=to_plain(usage))
        _write_json(path, record)
        return raw, usage


def run_paper_extraction(paper_path, config, output_dir, *, max_pages=None, llm_client=None):
    """Extract, ground, merge and project; never scan an implementation repository."""
    paper, output = Path(paper_path).resolve(), Path(output_dir).resolve()
    if any((output / name).exists() for name in ('paper_extraction.json', 'paper_source.md', 'calls')):
        raise ValueError('paper-only output already contains a run; choose a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    raw_hash = file_sha256(paper)
    page_limit = (max_pages or DEFAULT_MAX_PAGES) if paper.suffix.lower() == '.pdf' else None
    pdf_total_pages = None
    if page_limit is not None:
        import fitz
        with fitz.open(paper) as document:
            pdf_total_pages = document.page_count
    text, backend = read_document_text_with_backend(paper, page_limit)
    selection = locate_paper_system_sections(text, text_backend=backend)
    batches = build_system_description_batches(selection.source_spans, selection.chunks)
    (output / 'paper_source.md').write_text(text, encoding='utf-8')
    evaluator = evaluator_identity()
    source_root = Path(__file__).resolve().parent
    with zipfile.ZipFile(output / 'evaluator_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source_root.rglob('*.py')):
            archive.write(path, path.relative_to(source_root).as_posix())
    _write_json(output / 'paper_selection.json', {
        'source_sha256': selection.source_sha256, 'source_spans': to_plain(selection.source_spans),
        'batches': [{'batch_id': b.batch_id, 'chunk_ids': b.chunk_ids, 'span_ids': b.span_ids} for b in batches],
        'excluded_sentence_span_ids': selection.excluded_sentence_span_ids,
    })
    service = RecordingPaperService(llm_client if llm_client is not None else build_client(config), config, output)
    description, projection = SystemDescription(), None
    issues, stages = [], []
    stage_name = 'paper_extraction'
    try:
        description, _, extraction_issues = service.extract_paper_system_description(
            selection.source_spans, selection.chunks, batches)
        issues.extend(extraction_issues)
        _write_json(output / 'paper_system.json', description)
        stages.append({'stage': stage_name, 'execution_status': 'completed' if all(
            row['execution_status'] == 'completed' for row in service.paper_batch_results) else 'partial'})
        stage_name = 'paper_blocks'
        projection = project_paper_capabilities(service, description)
        issues.extend(projection.issues)
        stages.append({'stage': stage_name, 'execution_status': 'completed'})
    except (LLMCallError, ValueError) as exc:
        stages.append({'stage': stage_name, 'execution_status': 'failed', 'error': str(exc)[:500]})
        issues.append(f'{stage_name}: {exc}')
    blocks = projection.blocks if projection else []
    eligible = {f.function_id for f in description.functions if behavior_review_scope(f)[0] != 'excluded'}
    membership = Counter(fid for block in blocks for fid in block.function_ids)
    unassigned = sorted(eligible - membership.keys())
    repeated = sorted(fid for fid, count in membership.items() if count > 1)
    unknown_members = sorted(membership.keys() - eligible)
    unsupported = [f.function_id for f in description.functions
                   if f.function_id in eligible and f.evidence_status != 'supported']
    known_evidence = {e.evidence_id for e in description.evidence}
    unsupported_commitments = [f'{block.block_id}:{commitment.commitment_id}' for block in blocks
                               for commitment in block.commitments
                               if not commitment.evidence_ids or not set(commitment.evidence_ids) <= known_evidence]
    blocks_without_commitments = [block.block_id for block in blocks if not block.commitments]
    coverage_complete = projection is not None and not (unassigned or repeated or unknown_members)
    execution_complete = (projection is not None and all(row['execution_status'] == 'completed' for row in stages)
                          and all(row['status'] == 'completed' for row in service.paper_calls)
                          and all(row['execution_status'] == 'completed' for row in service.paper_merge_batch_results))
    try:
        inputs_unchanged = file_sha256(paper) == raw_hash
    except OSError:
        inputs_unchanged = False
    execution_complete = execution_complete and inputs_unchanged
    diagnostics = description.extraction_diagnostics
    unresolved_relations = [d for d in diagnostics if d.get('kind') in {'invalid_relation', 'relation_evidence_gap'}]
    grounding_complete = bool(description.functions) and not (
        unsupported or description.pending_functions or unresolved_relations or unsupported_commitments
        or blocks_without_commitments)
    usages = service.request_usage_records()
    result = {
        'schema_version': '1.0', 'analysis_mode': 'paper_only',
        'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'execution_complete': execution_complete, 'block_coverage_complete': coverage_complete,
        'grounding_complete': grounding_complete,
        'quality_status': 'reviewed' if execution_complete and coverage_complete and grounding_complete
                          and not (projection and projection.fallback_ids) else 'needs_review',
        'paper_path': str(paper), 'paper_sha256': raw_hash, 'extracted_text_sha256': selection.source_sha256,
        'inputs_unchanged': inputs_unchanged, 'text_backend': backend, 'pdf_page_limit': page_limit,
        'pdf_total_pages': pdf_total_pages,
        'pdf_pages_read': min(page_limit, pdf_total_pages) if pdf_total_pages is not None else None,
        'source_sentence_count': selection.source_sentence_count,
        'selected_sentence_count': len(selection.source_spans),
        'excluded_sentence_span_ids': selection.excluded_sentence_span_ids,
        'run_settings': effective_run_settings(config, 0), 'evaluator': evaluator,
        'stages': stages, 'extraction_batches': service.paper_batch_results,
        'merge_batches': service.paper_merge_batch_results,
        'logical_call_count': len(service.paper_calls),
        'http_attempts': sum(u.http_attempts for u in usages),
        'transport_metrics_available': all(u.transport_metrics_available for u in usages),
        'input_tokens': sum(u.input_tokens for u in usages), 'output_tokens': sum(u.output_tokens for u in usages),
        'usage_known': all(u.usage_known for u in usages), 'request_usage': to_plain(usages),
        'function_count': len(description.functions), 'block_count': len(blocks),
        'pending_function_ids': [f.function_id for f in description.pending_functions],
        'unreviewed_function_ids': unsupported, 'unassigned_function_ids': unassigned,
        'duplicate_memberships': repeated, 'unknown_block_members': unknown_members,
        'unsupported_commitments': unsupported_commitments,
        'blocks_without_commitments': blocks_without_commitments,
        'fallback_block_ids': projection.fallback_ids if projection else [],
        'evidence_recovery': service.paper_evidence_recovery,
        'merge_review': service.paper_merge_review.as_row() if service.paper_merge_review else None,
        'link_review': service.paper_link_review.as_row() if service.paper_link_review else None,
        'paper_system': asdict(description), 'blocks': to_plain(blocks), 'issues': issues,
    }
    _write_json(output / 'paper_system.json', description)
    _write_json(output / 'paper_blocks.json', blocks)
    _write_json(output / 'paper_candidates_before_review.json', service.paper_candidates_before_review)
    _write_json(output / 'paper_extraction.json', result)
    return result
