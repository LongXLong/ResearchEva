"""Read-only normalization of historical system JSON for final block adjudication.

Nothing here calls a model, writes to its inputs, or reads ground truth. Values
are kept as recorded. A key that is absent is reported as ``missing``; a key
holding ``None`` is ``null``; an empty string, list or mapping is ``empty``.
Unknown status strings are kept verbatim and flagged, never remapped.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

BLOCK_STATUSES = ("implemented", "partially_implemented", "not_found", "insufficient_evidence")
COMMITMENT_STATUSES = (*BLOCK_STATUSES, "not_reviewed")

PRESENT = "present"
EMPTY = "empty"
NULL = "null"
MISSING = "missing"

SOURCE_FILE_RE = re.compile(r"^sys_(\d{2})\.json$")

#: Historical serializations use different names for the same per-commitment
#: evidence. The first key found wins; the key actually used is recorded.
EXECUTION_EVIDENCE_KEYS = ("execution_evidence", "exec_evidence")
CODE_REFERENCE_KEYS = ("code_references", "code_quotes")

BLOCK_MAPPING_FIELDS = (
    "status", "execution_status", "semantic_status", "model_status", "model_label",
    "rationale", "code_locations", "entry_points", "unconfirmed_details", "unresolved",
    "missing_stages", "capability_check", "core_gap_checks", "commitment_judgments",
)
BLOCK_DEFINITION_FIELDS = ("block_id", "name", "purpose", "function_ids", "commitments")
GAP_CHECK_FIELDS = (
    "check_id", "commitment_id", "validation_status", "gap", "expected_behavior",
    "observed_behavior", "reviewed_scope", "responsibility", "paper_evidence_id",
)


def paper_id_from_source(file_name: str) -> str:
    """``sys_07.json`` -> ``p07``; the historical GT uses the same paper keys."""
    match = SOURCE_FILE_RE.match(file_name)
    if not match:
        raise ValueError(f"unexpected system result file name: {file_name}")
    return f"p{match.group(1)}"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def field_state(container: Any, key: str) -> str:
    if not isinstance(container, Mapping) or key not in container:
        return MISSING
    value = container[key]
    if value is None:
        return NULL
    if isinstance(value, (str, list, dict)) and len(value) == 0:
        return EMPTY
    return PRESENT


def pick_field(container: Any, keys: Iterable[str]) -> tuple[str | None, Any]:
    """Return the first alias present in ``container`` and its raw value."""
    if isinstance(container, Mapping):
        for key in keys:
            if key in container:
                return key, container[key]
    return None, None


def normalize_status(raw: Any, known: tuple[str, ...]) -> dict[str, Any]:
    if raw is None:
        return {"raw": None, "value": None, "known": False, "state": MISSING}
    if not isinstance(raw, str):
        return {"raw": raw, "value": raw, "known": False, "state": PRESENT}
    if raw == "":
        return {"raw": raw, "value": raw, "known": False, "state": EMPTY}
    return {"raw": raw, "value": raw, "known": raw in known, "state": PRESENT}


def _text_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [item if isinstance(item, str) else json.dumps(item, ensure_ascii=False) for item in value]
    if isinstance(value, str) and value:
        return [value]
    return []


def _quote_items(raw: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep each quote with its role; anything not shaped [role, text] is kept raw."""
    items: list[dict[str, Any]] = []
    unparsed: list[str] = []
    if not isinstance(raw, list):
        return items, unparsed
    for entry in raw:
        if isinstance(entry, list) and len(entry) == 2 and all(isinstance(part, str) for part in entry):
            items.append({"role": entry[0], "text": entry[1]})
        elif isinstance(entry, Mapping):
            items.append({"role": entry.get("role"), "text": entry.get("quote", entry.get("text"))})
        else:
            unparsed.append(json.dumps(entry, ensure_ascii=False))
    return items, unparsed


def normalize_judgment(raw: Any, index: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {"index": index, "commitment_id": None, "status": normalize_status(None, COMMITMENT_STATUSES),
                "shape_error": f"judgment is {type(raw).__name__}, not a mapping"}
    evidence_key, evidence = pick_field(raw, EXECUTION_EVIDENCE_KEYS)
    code_key, code_raw = pick_field(raw, CODE_REFERENCE_KEYS)
    quotes, unparsed = _quote_items(code_raw)
    evidence_map = evidence if isinstance(evidence, Mapping) else {}
    return {
        "index": index,
        "commitment_id": raw.get("commitment_id"),
        "status": normalize_status(raw.get("status"), COMMITMENT_STATUSES),
        "unresolved": raw.get("unresolved"),
        "unresolved_state": field_state(raw, "unresolved"),
        "gap_impact": raw.get("gap_impact"),
        "gap_impact_state": field_state(raw, "gap_impact"),
        "evidence_key": evidence_key,
        "evidence_state": field_state(raw, evidence_key) if evidence_key else MISSING,
        "function_symbol": evidence_map.get("function_symbol"),
        "function_text": evidence_map.get("function"),
        "call_text": evidence_map.get("call"),
        "open_questions": _text_list(evidence_map.get("open_questions")),
        "function_state": field_state(evidence_map, "function"),
        "call_state": field_state(evidence_map, "call"),
        "code_key": code_key,
        "code_state": field_state(raw, code_key) if code_key else MISSING,
        "code_quotes": quotes,
        "code_quotes_unparsed": unparsed,
    }


def normalize_gap_check(raw: Any, index: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {"index": index, "shape_error": f"gap check is {type(raw).__name__}"}
    record: dict[str, Any] = {"index": index}
    for key in GAP_CHECK_FIELDS:
        record[key] = raw.get(key)
        record[f"{key}_state"] = field_state(raw, key)
    record["settled_by_state"] = field_state(raw, "settled_by")
    refs = raw.get("code_references")
    record["code_reference_count"] = len(refs) if isinstance(refs, list) else None
    return record


def normalize_batches(capability_check: Any) -> list[dict[str, Any]] | None:
    if not isinstance(capability_check, Mapping) or "batches" not in capability_check:
        return None
    raw_batches = capability_check.get("batches")
    if not isinstance(raw_batches, list):
        return None
    batches = []
    for index, batch in enumerate(raw_batches):
        if not isinstance(batch, Mapping):
            batches.append({"index": index, "batch_id": None, "shape_error": True})
            continue
        gap_checks = batch.get("core_gap_checks")
        batches.append({
            "index": index,
            "batch_id": batch.get("batch_id"),
            "target_commitment_ids": _text_list(batch.get("target_commitment_ids")),
            "returned_commitment_ids": _text_list(batch.get("returned_commitment_ids")),
            "execution_status": batch.get("execution_status"),
            "gap_check_ids": [g.get("check_id") for g in gap_checks if isinstance(g, Mapping)]
            if isinstance(gap_checks, list) else None,
            "gap_check_validation": [g.get("validation_status") for g in gap_checks if isinstance(g, Mapping)]
            if isinstance(gap_checks, list) else None,
        })
    return batches


def normalize_block(paper_id: str, source_file: str, definition: Mapping[str, Any] | None,
                    mapping: Mapping[str, Any] | None, *, block_id: str) -> dict[str, Any]:
    definition = definition or {}
    mapping = mapping or {}
    missing: list[str] = []
    empty: list[str] = []
    unknown_values: list[str] = []

    def_states = {key: field_state(definition, key) for key in BLOCK_DEFINITION_FIELDS} if definition else {
        key: MISSING for key in BLOCK_DEFINITION_FIELDS}
    map_states = {key: field_state(mapping, key) for key in BLOCK_MAPPING_FIELDS} if mapping else {
        key: MISSING for key in BLOCK_MAPPING_FIELDS}
    for scope, states in (("blocks[]", def_states), ("block_mappings[]", map_states)):
        for key, state in states.items():
            if state in (MISSING, NULL):
                missing.append(f"{key}@{scope}")
            elif state == EMPTY:
                empty.append(f"{key}@{scope}")

    commitments_raw = definition.get("commitments")
    declared = []
    if isinstance(commitments_raw, list):
        for item in commitments_raw:
            if isinstance(item, Mapping):
                declared.append({"commitment_id": item.get("commitment_id"),
                                 "function_id": item.get("function_id") or None,
                                 "statement": item.get("statement")})
    status = normalize_status(mapping.get("status") if mapping else None, BLOCK_STATUSES)
    if mapping and not status["known"] and status["state"] == PRESENT:
        unknown_values.append(f"block status {status['raw']!r} kept verbatim")
    model_status = normalize_status(mapping.get("model_status") if mapping else None, BLOCK_STATUSES)
    if mapping and model_status["state"] == PRESENT and not model_status["known"]:
        unknown_values.append(f"model_status {model_status['raw']!r} kept verbatim")

    judgments_raw = mapping.get("commitment_judgments") if mapping else None
    judgments = [normalize_judgment(item, i) for i, item in enumerate(judgments_raw)] \
        if isinstance(judgments_raw, list) else []
    for judgment in judgments:
        if judgment.get("shape_error"):
            unknown_values.append(judgment["shape_error"])
        elif not judgment["status"]["known"]:
            unknown_values.append(f"commitment {judgment['commitment_id']} status {judgment['status']['raw']!r} kept verbatim")
    gap_raw = mapping.get("core_gap_checks") if mapping else None
    gap_checks = [normalize_gap_check(item, i) for i, item in enumerate(gap_raw)] if isinstance(gap_raw, list) else []
    capability = mapping.get("capability_check") if mapping else None
    batches = normalize_batches(capability)

    if isinstance(capability, Mapping):
        if "validation_status" not in capability:
            missing.append("capability_check.validation_status@block_mappings[]")
        for key in ("batches", "aggregation", "presence_policy"):
            if key not in capability:
                missing.append(f"capability_check.{key}@block_mappings[]")

    judgment_missing = sum(1 for j in judgments if j.get("evidence_state") in (MISSING, NULL))
    if judgment_missing:
        missing.append(f"execution_evidence@commitment_judgments[] x{judgment_missing}")
    judgment_code_missing = sum(1 for j in judgments if j.get("code_state") in (MISSING, NULL))
    if judgment_code_missing:
        missing.append(f"code_references@commitment_judgments[] x{judgment_code_missing}")

    return {
        "paper_id": paper_id,
        "source_file": source_file,
        "block_id": block_id,
        "definition_present": bool(definition),
        "mapping_present": bool(mapping),
        "name": definition.get("name"),
        "purpose": definition.get("purpose"),
        "function_ids": _text_list(definition.get("function_ids")),
        "declared_commitments": declared,
        "status": status,
        "model_status": model_status,
        "model_label": mapping.get("model_label") if mapping else None,
        "model_label_state": map_states["model_label"],
        "semantic_status": mapping.get("semantic_status") if mapping else None,
        "semantic_status_state": map_states["semantic_status"],
        "execution_status": mapping.get("execution_status") if mapping else None,
        "execution_status_state": map_states["execution_status"],
        "rationale": mapping.get("rationale") if mapping else None,
        "code_locations": _text_list(mapping.get("code_locations")) if mapping else [],
        "entry_points": _text_list(mapping.get("entry_points")) if mapping else [],
        "code_locations_state": map_states["code_locations"],
        "entry_points_state": map_states["entry_points"],
        "unresolved": _text_list(mapping.get("unresolved")) if mapping else [],
        "missing_stages": _text_list(mapping.get("missing_stages")) if mapping else [],
        "unconfirmed_details": _text_list(mapping.get("unconfirmed_details")) if mapping else [],
        "capability_check": dict(capability) if isinstance(capability, Mapping) else None,
        "capability_validation_status": capability.get("validation_status") if isinstance(capability, Mapping) else None,
        "batches": batches,
        "commitment_judgments": judgments,
        "core_gap_checks": gap_checks,
        "field_states": {"blocks": def_states, "block_mappings": map_states},
        "missing_field_list": missing,
        "empty_field_list": empty,
        "unknown_value_list": unknown_values,
    }


def normalize_file(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path.name}: top level is not an object")
    paper_id = paper_id_from_source(path.name)
    definitions = raw.get("blocks") if isinstance(raw.get("blocks"), list) else []
    mappings = raw.get("block_mappings") if isinstance(raw.get("block_mappings"), list) else []
    definition_by_id: dict[str, Mapping[str, Any]] = {}
    duplicate_definitions: list[str] = []
    for item in definitions:
        if not isinstance(item, Mapping) or not isinstance(item.get("block_id"), str):
            continue
        if item["block_id"] in definition_by_id:
            duplicate_definitions.append(item["block_id"])
        definition_by_id.setdefault(item["block_id"], item)
    mapping_by_id: dict[str, Mapping[str, Any]] = {}
    duplicate_mappings: list[str] = []
    for item in mappings:
        if not isinstance(item, Mapping) or not isinstance(item.get("block_id"), str):
            continue
        if item["block_id"] in mapping_by_id:
            duplicate_mappings.append(item["block_id"])
        mapping_by_id.setdefault(item["block_id"], item)

    block_ids = list(dict.fromkeys([*definition_by_id, *mapping_by_id]))
    blocks = []
    for block_id in block_ids:
        blocks.append(normalize_block(paper_id, path.name, definition_by_id.get(block_id),
                                      mapping_by_id.get(block_id), block_id=block_id))
    for block in blocks:
        block["source_completion"] = raw.get("completion")
        block["source_run_complete"] = raw.get("run_complete") if isinstance(raw.get("run_complete"), bool) else None
    unmatched_definitions = sorted(set(definition_by_id) - set(mapping_by_id))
    orphan_mappings = sorted(set(mapping_by_id) - set(definition_by_id))
    file_record = {
        "paper_id": paper_id,
        "source_file": path.name,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "paper_dir": raw.get("paper_dir"),
        "completion": raw.get("completion"),
        "run_complete": raw.get("run_complete"),
        "execution_scope": raw.get("execution_scope"),
        "stage_statuses": raw.get("stage_statuses"),
        "top_level_keys": sorted(raw.keys()),
        "block_definition_count": len(definitions),
        "block_mapping_count": len(mappings),
        "block_count": len(block_ids),
        "matched_block_count": len(set(definition_by_id) & set(mapping_by_id)),
        "unmatched_block_ids": unmatched_definitions,
        "orphan_mapping_ids": orphan_mappings,
        "duplicate_block_ids": sorted(set(duplicate_definitions) | set(duplicate_mappings)),
    }
    return {"file": file_record, "blocks": blocks}


def normalize_input_directory(input_dir: Path) -> dict[str, Any]:
    paths = sorted(p for p in input_dir.glob("sys_*.json") if SOURCE_FILE_RE.match(p.name))
    files, blocks, errors = [], [], []
    for path in paths:
        try:
            result = normalize_file(path)
        except (ValueError, json.JSONDecodeError, OSError) as error:
            errors.append({"source_file": path.name, "error": f"{type(error).__name__}: {error}"})
            continue
        files.append(result["file"])
        blocks.extend(result["blocks"])
    return {"files": files, "blocks": blocks, "load_errors": errors}


def observe_commitments(blocks: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Group batch target memberships by (paper, block, commitment).

    The same commitment appears once per batch that targeted it. This index
    counts those appearances without summing them as separate commitments and
    records any execution-status disagreement between them.
    """
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for block in blocks:
        membership: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for batch in block.get("batches") or []:
            for commitment_id in batch.get("target_commitment_ids") or []:
                membership[commitment_id].append(batch)
        for commitment_id, batches in membership.items():
            key = (block["paper_id"], block["block_id"], commitment_id)
            statuses = sorted({str(b.get("execution_status")) for b in batches})
            index[key] = {
                "batch_ids": [b.get("batch_id") for b in batches],
                "batch_count": len(batches),
                "execution_statuses": statuses,
                "execution_disagreement": len(statuses) > 1,
            }
    return index


def dedupe_observations(observations: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Collapse per-commitment observations from several batches into one record.

    Each observation is ``{"commitment_id", "status", "batch_id"}``. A status of
    ``None`` means the batch did not return a verdict and is not counted as one.
    Differing verdicts are reported as a conflict; no majority vote is taken.
    """
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for item in observations:
        grouped[str(item.get("commitment_id"))].append(item)
    result: dict[str, dict[str, Any]] = {}
    for commitment_id, items in grouped.items():
        verdicts = [item.get("status") for item in items if item.get("status") is not None]
        distinct = sorted(set(verdicts))
        result[commitment_id] = {
            "observation_count": len(items),
            "batch_ids": [item.get("batch_id") for item in items],
            "verdicts": distinct,
            "status": distinct[0] if len(distinct) == 1 else None,
            "conflict": len(distinct) > 1,
        }
    return result
