"""Bounded input identities and effective run settings; never store credentials."""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_inputs(paper: Path, extracted_sha256: str, repository: Any, *, paper_raw_sha256: str | None = None) -> dict[str, Any]:
    root = Path(repository.root).resolve()
    rows = []
    for relative in sorted(set(repository.files), key=lambda value: value.replace("\\", "/")):
        normalized = relative.replace("\\", "/")
        path = root / relative
        row: dict[str, Any] = {"path": normalized}
        try:
            resolved = path.resolve(strict=True)
            if root not in resolved.parents or path.is_symlink():
                raise ValueError("outside scanner source boundary or symlink")
            row["sha256"] = file_sha256(resolved)
            row["status"] = "read"
        except (OSError, ValueError):
            row["status"] = "unreadable_or_outside_boundary"
        rows.append(row)
    identity = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "paper_raw_sha256": paper_raw_sha256 or file_sha256(paper), "paper_extracted_sha256": extracted_sha256,
        "repository_content_sha256": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
        "fingerprint_kind": "sorted_scanned_relative_paths_and_file_bytes",
        "scope": "scanner-listed files only; not a whole repository digest",
        "scan_limits": list(repository.scan_limits), "files": rows,
        "complete_scanned_content": all(row["status"] == "read" for row in rows),
        "legacy_repository_fingerprint_kind": "path_size_mtime_scan_fingerprint",
    }


def verify_inputs(manifest: dict[str, Any], paper: Path, repository: Any) -> list[dict[str, str]]:
    changes = []
    try:
        if file_sha256(paper) != manifest["paper_raw_sha256"]:
            changes.append({"path": "paper", "reason": "paper_changed_during_run"})
    except OSError:
        changes.append({"path": "paper", "reason": "paper_unreadable_at_completion"})
    root = Path(repository.root).resolve()
    initial = {row["path"]: row.get("sha256") for row in manifest["files"]}
    for relative, expected in initial.items():
        if not expected:
            continue
        try:
            path = root / relative
            resolved = path.resolve(strict=True)
            actual = file_sha256(resolved) if root in resolved.parents and not path.is_symlink() else None
        except OSError:
            actual = None
        if actual != expected:
            changes.append({"path": relative, "reason": "scanned_file_changed_or_unreadable"})
    for evidence in repository.evidence:
        if not evidence.directly_observed or not evidence.source_hash:
            continue
        # Source evidence locators end in :start-end, including Windows-safe relative paths.
        relative = evidence.locator.rsplit(":", 1)[0].replace("\\", "/")
        if relative in initial:
            if initial[relative] and evidence.source_hash != initial[relative]:
                changes.append({"path": relative, "reason": "source_evidence_differs_from_initial_manifest"})
            continue
        # Files discovered while the run was under way never entered the initial
        # manifest: targeted rescans and bounded discovery read them after it was
        # written. Their evidence still carries the hash of the bytes that were
        # actually read, so the same completeness promise can be checked for
        # them too -- silently exempting them used to leave the input-integrity
        # guarantee with a blind spot exactly where the run learned something new.
        try:
            path = root / relative
            resolved = path.resolve(strict=True)
            actual = file_sha256(resolved) if root in resolved.parents and not path.is_symlink() else None
        except OSError:
            actual = None
        if actual is not None and actual != evidence.source_hash:
            changes.append({"path": relative, "reason": "discovered_file_changed_after_read"})
    return list({(row["path"], row["reason"]): row for row in changes}.values())


def evaluator_identity() -> dict[str, Any]:
    source_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(source_root.rglob("*.py")):
        digest.update(path.relative_to(source_root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    identity: dict[str, Any] = {"source_sha256": digest.hexdigest(), "git_commit": None, "source_dirty": None}
    try:
        def git(*args: str) -> str:
            return subprocess.run(["git", *args], cwd=source_root, capture_output=True, text=True,
                                  check=True, timeout=5).stdout.strip()
        identity["git_commit"] = git("rev-parse", "HEAD")
        identity["source_dirty"] = bool(git("status", "--porcelain", "--untracked-files=normal", "--", "."))
    except (OSError, subprocess.SubprocessError):
        pass
    return identity


def effective_run_settings(config: Any, max_workers: int) -> dict[str, Any]:
    from fidelity_eva.llm import prompts
    names = (
        "mode", "provider", "model", "timeout_seconds", "max_retries", "temperature", "stream",
        "stream_include_usage", "stream_idle_timeout_seconds", "request_total_timeout_seconds",
        "run_deadline_seconds", "max_output_tokens_total", "max_total_tokens", "cache_mode",
        # A run refused by the follow-up input budget recorded no cap at all, so the
        # refusal could not be explained from the result: the limit that decided the
        # outcome has to be written down beside the outcome.
        "followup_input_tokens",
        "cache_namespace", "enabled", "function_merge_review", "evidence_repair", "block_review",
        "detailed_review", "llm_corroboration", "block_reference_repair",
        "block_review_input_tokens", "block_reference_quote_check", "paper_extract_workers",
        "retrieval_mode", "retrieval_max_rounds", "retrieval_max_actions", "retrieval_input_tokens",
        "require_commitment_execution",
        "commitment_batch_review", "commitment_batch_input_tokens", "commitment_batch_max_commitments",
        "commitment_batch_max_candidates", "commitment_batch_workers",
    )
    return {
        "config": {name: getattr(config, name) for name in names},
        "endpoint_sha256": hashlib.sha256(config.base_url.rstrip("/").encode("utf-8")).hexdigest(),
        "max_review_workers": max_workers,
        "prompt_versions": {name: value for name, value in vars(prompts).items()
                            if name.endswith("_VERSION") and isinstance(value, str)},
    }


def cache_sampling_summary(ledger: list[dict[str, Any]]) -> dict[str, Any]:
    # A fresh success carries the default source "none" (LLMUsage never assigns
    # one), so it must normalise to fresh: measured on a batch of 4,421 requests
    # the raw string survived into the report as response_sources={'none': 4421},
    # which reads as if no request had a known source at all.
    def _source(row: dict[str, Any]) -> str:
        source = str(row.get("cache_source") or "fresh")
        return "fresh" if source in {"none", ""} else source

    sources = Counter(_source(row) for row in ledger)
    phases: dict[str, Counter] = {}
    for row in ledger:
        phases.setdefault(row.get("phase") or "unassigned", Counter())[_source(row)] += 1
    reused = sum(row.get("cache_hit", False) for row in ledger)
    return {
        "response_sources": dict(sources), "phases": {phase: dict(counts) for phase, counts in phases.items()},
        "historical_responses_reused": sources.get("disk", 0) + sources.get("negative_cache", 0),
        "all_flow_fresh": bool(ledger) and not reused,
        "http_attempts": sum(row.get("http_attempts", 0) for row in ledger),
        "transport_metrics_unknown_requests": sum(not row.get("transport_metrics_available", False) for row in ledger),
        "usage_unknown_requests": sum(not row.get("usage_known", False) for row in ledger),
    }


def review_provenance(result: Any) -> dict[str, Any]:
    """What this run newly reviewed, replayed, repaired, or failed to review.

    A verdict produced by a live review is different evidence from one
    replayed out of a previous run's response, and a review that never
    completed produces no conclusion at all: it must not read as a capability
    judged absent. Group summaries state the split so a stability experiment
    cannot count a reused verdict as a fresh confirmation.
    """
    ledger = list(result.run_metadata.get("request_ledger") or [])

    def kind(row: dict[str, Any]) -> str:
        if row.get("execution_status") not in (None, "completed"):
            return "failed"
        return "reused" if row.get("cache_hit") else "new"

    rounds: Counter[str] = Counter()
    phases: dict[str, Counter[str]] = {}
    stages: dict[str, Counter[str]] = {}
    for row in ledger:
        stage = str(row.get("stage") or "unknown")
        stages.setdefault(stage, Counter())[kind(row)] += 1
        if stage == "paper_block_review":
            rounds[kind(row)] += 1
            phases.setdefault(str(row.get("phase") or "initial"), Counter())[kind(row)] += 1
    repairs: Counter[str] = Counter()
    for mapping in getattr(result, "block_mappings", []) or []:
        record = getattr(mapping, "reference_repair", None) or {}
        # Only repairs that stayed in the payload count: a quote the semantic
        # check refused was moved back, so it changed nothing in the verdict.
        quoted = sum(1 for item in record.get("quote_repairs") or [] if item.get("applied", True))
        repaired = int(record.get("repaired") or 0)
        repairs["llm_quote_repairs"] += quoted
        repairs["llm_citation_repairs"] += max(0, repaired - quoted)
        repairs["deterministic_id_recoveries"] += int((record.get("source_id_recovery") or {}).get("repaired") or 0)
        repairs["reverted_quote_repairs"] += sum(
            1 for item in record.get("quote_repairs") or [] if not item.get("applied", True))
        completion = record.get("capability_completion")
        if completion:
            repairs["capability_completion_attempts"] += 1
            repairs["accepted_capability_completions"] += int(bool(completion.get("accepted")))
        gap_completion = record.get("gap_completion")
        if gap_completion:
            repairs["gap_completion_attempts"] += 1
            repairs["accepted_gap_completions"] += int(bool(gap_completion.get("accepted")))
    failures = [{"stage": row.get("stage"), "subject_id": row.get("subject_id"), "phase": row.get("phase"),
                 "status": row.get("execution_status"), "error_kind": row.get("error_kind")}
                for row in ledger if row.get("execution_status") not in (None, "completed")]
    # A block whose later round failed keeps the verdict its earlier completed
    # review produced. The summary names those blocks so that standing verdict
    # is not read as the failed round's judgment either way.
    standing = [{"block_id": mapping.block_id, "phase": "initial", "status": mapping.execution_status}
                for mapping in getattr(result, "block_mappings", []) or []
                if getattr(mapping, "execution_status", "completed") != "completed"]
    standing.extend({"block_id": record.get("block_id"), "phase": str(record.get("phase") or "corroboration"),
                     "status": record.get("execution_status")}
                    for record in result.run_metadata.get("corroboration_reviews") or []
                    if record.get("execution_status") not in (None, "completed"))
    return {
        "review_rounds": dict(rounds),
        "review_rounds_by_phase": {phase: dict(counts) for phase, counts in sorted(phases.items())},
        "stages": {stage: dict(counts) for stage, counts in sorted(stages.items())},
        "repairs": dict(repairs),
        "failures": failures,
        "standing_verdicts_without_a_completed_round": standing,
    }
