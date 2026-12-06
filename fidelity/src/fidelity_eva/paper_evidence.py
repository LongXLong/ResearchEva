"""Deterministic recovery of citations from the material actually offered."""
from __future__ import annotations

from copy import deepcopy
from typing import Any


def normalized_offsets(text: str) -> tuple[str, list[int]]:
    """The paper quote comparison form, with reversible source positions."""
    out, offsets = [], []
    pending = None
    for index, char in enumerate(text):
        if char.isspace() or char in "*_`|#>~":
            if out and pending is None:
                pending = index
            continue
        if pending is not None:
            out.append(" ")
            offsets.append(pending)
            pending = None
        for folded in char.casefold():
            out.append(folded)
            offsets.append(index)
    return "".join(out), offsets


def offered_runs(spans: list[Any]) -> list[list[Any]]:
    """Join only indexed neighbors with an exact, whitespace-only separator."""
    runs: list[list[Any]] = []
    for span in sorted((s for s in spans if getattr(s, "kind", "sentence") == "sentence"),
                       key=lambda s: (getattr(s, "source_sha256", ""), s.start_char)):
        previous = runs[-1][-1] if runs else None
        gap = getattr(span, "gap_before", "")
        if (previous is not None and span.source_sha256
                and span.source_sha256 == previous.source_sha256
                and previous.end_char + len(gap) == span.start_char
                and (not gap or gap.isspace())
                and previous.end_char - previous.start_char == len(previous.text)
                and span.end_char - span.start_char == len(span.text)):
            runs[-1].append(span)
        else:
            runs.append([span])
    return runs


def recover_paper_evidence(raw: Any, spans: list[Any]) -> tuple[dict, list[dict]]:
    """Recover unique exact matches, splitting quotes onto existing source IDs.

    Offsets in model-supplied IDs are never interpreted. No fuzzy matching,
    skipped source, or ambiguous duplicate text can establish a citation.
    """
    from fidelity_eva.system_paper import quote_is_anchored

    payload = raw.get("system_description", raw) if isinstance(raw, dict) else {}
    patched = deepcopy(payload) if isinstance(payload, dict) else {}
    by_id = {s.span_id: s for s in spans if getattr(s, "kind", "sentence") == "sentence"}
    sources = []
    for run in offered_runs(spans):
        text = run[0].text + "".join(s.gap_before + s.text for s in run[1:])
        normalized, offsets = normalized_offsets(text)
        sources.append((run, normalized, offsets))
    evidence = patched.get("evidence", [])
    if not isinstance(evidence, list):
        return patched, []
    reserved = {str(e.get("evidence_id") or e.get("id") or f"PE{i:03d}")
                for i, e in enumerate(evidence, 1) if isinstance(e, dict)}
    expanded, records, replacements = [], [], {}
    for number, item in enumerate(evidence, 1):
        if not isinstance(item, dict):
            continue
        eid = str(item.get("evidence_id") or item.get("id") or f"PE{number:03d}")
        quote = str(item.get("quote", ""))
        named = by_id.get(str(item.get("span_id", "")))
        if named is not None and quote_is_anchored(quote, named.text):
            expanded.append(item)
            continue
        needle, _ = normalized_offsets(quote)
        matches = []
        for run, normalized, offsets in sources:
            position = normalized.find(needle) if needle else -1
            while position >= 0:
                matches.append((run, run[0].start_char + offsets[position],
                                run[0].start_char + offsets[position + len(needle) - 1] + 1))
                position = normalized.find(needle, position + 1)
        if len(matches) != 1 or eid in replacements:
            expanded.append(item)
            continue
        run, start, end = matches[0]
        fragments = []
        for span in run:
            if span.end_char <= start or span.start_char >= end:
                continue
            fragment = span.text[max(start - span.start_char, 0):min(end - span.start_char, len(span.text))]
            if not quote_is_anchored(fragment, span.text):
                continue
            new_id = eid
            if fragments:
                suffix = 2
                while f"{eid}__part{suffix}" in reserved:
                    suffix += 1
                new_id = f"{eid}__part{suffix}"
                reserved.add(new_id)
            fragments.append({**item, "evidence_id": new_id, "span_id": span.span_id, "quote": fragment})
        if not fragments:
            expanded.append(item)
            continue
        replacements[eid] = [e["evidence_id"] for e in fragments]
        expanded.extend(fragments)
        records.append({"evidence_id": eid, "original_span_id": item.get("span_id", ""),
                        "original_quote": quote, "recovered_evidence_ids": replacements[eid],
                        "span_ids": [e["span_id"] for e in fragments]})
    patched["evidence"] = expanded
    for collection in ("functions", "relations", "flows"):
        for item in patched.get(collection, []) or []:
            if not isinstance(item, dict):
                continue
            for field in ("evidence_ids", "applicability_evidence_ids"):
                if isinstance(item.get(field), list):
                    item[field] = list(dict.fromkeys(new_id for old_id in item[field]
                                                    for new_id in replacements.get(old_id, [old_id])))
    return patched, records
