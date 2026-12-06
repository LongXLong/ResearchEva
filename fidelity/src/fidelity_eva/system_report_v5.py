"""Render saved V5 grades without rescoring or re-certifying source/call evidence."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from typing import Any
from types import SimpleNamespace

from fidelity_eva.report_assets import GRADE_TITLES, grade_mark
from fidelity_eva.report_narrative import saved_narrative

from fidelity_eva.execution_state import execution_summary, flow_scope_for_mapping


STATUS_LABELS = {"implemented": "Implemented", "partially_implemented": "Partially implemented",
                 "not_found": "Implementation not found", "insufficient_evidence": "Insufficient evidence", "not_reviewed": "Not reviewed"}
EXECUTION_LABELS = {"completed": "Completed", "budget_limited": "Budget limited", "failed": "Failed",
                    "not_scheduled": "Not scheduled", "pending": "Pending", "in_progress": "In progress", "unknown": "Unknown"}


def _md(value: Any) -> str:
    # Also escape raw HTML from repository text; render it as data in Markdown.
    return (str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace("|", "\\|").replace("\r", " ").replace("\n", " ").replace("`", "\\`"))


def _number(value: Any) -> str:
    if value is None:
        return "—"
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    # Do not round a near-threshold half into an apparent black score (or a
    # white candidate into an apparent half). Grades remain the saved grades.
    if float(text) in (.4, .8) and float(text) != value:
        return str(value)
    return text


def _location(value: Any) -> str:
    if isinstance(value, str):
        return value.replace("\\", "/")
    if isinstance(value, dict):
        return str(value.get("locator") or value.get("path") or "").replace("\\", "/")
    return ""


class SavedLocations:
    """Resolve existing citations within their saved block/batch/owner only."""

    def __init__(self, result: Any):
        self.packets = defaultdict(list)
        for packet in result.run_metadata.get("source_evidence_packets", []):
            self.packets[packet.get("subject_id")].append(packet)
        self.evidence = {e.evidence_id: e for e in result.repository.evidence}
        self.components = {c.component_id: c for c in result.repository.components}

    def for_judgment(self, block_id: str, judgment: Any) -> list[str]:
        if judgment is None:
            return []
        certificate = judgment.execution_evidence or {}
        batch = certificate.get("review_batch_id")
        refs = [*judgment.code_references, *certificate.get("code_references", [])]
        locations = []
        for ref in refs:
            if not isinstance(ref, dict):
                continue
            direct = _location(ref)
            if direct:
                locations.append(direct)
                continue
            for packet in self.packets[block_id]:
                if packet.get("review_batch_id") != batch:
                    continue
                targets = packet.get("target_commitment_ids")
                if targets is not None and judgment.commitment_id not in targets:
                    continue
                for row in packet.get("offered", []):
                    if (ref.get("component_id") != row.get("component_id")
                            or ref.get("evidence_id") != row.get("code_evidence_id")):
                        continue
                    bindings = row.get("evidence_bindings") or []
                    if bindings and not any(b.get("block_id") == block_id
                                            and b.get("commitment_id") == judgment.commitment_id for b in bindings):
                        continue
                    if location := _location(row):
                        locations.append(location)
            # These are saved citation locations, not a new verification that
            # the cited source was offered, implemented or called.
            evidence = self.evidence.get(ref.get("evidence_id"))
            if evidence and evidence.locator:
                locations.append(evidence.locator.replace("\\", "/"))
            else:
                # A cited component remains a saved location even when a packet
                # has no locator. This does not certify delivery or source review.
                component = self.components.get(ref.get("component_id"))
                if component and component.path:
                    locations.append(component.path.replace("\\", "/"))
        if certificate.get("function_path"):
            locations.append(str(certificate["function_path"]).replace("\\", "/"))
        return list(dict.fromkeys(locations))


def _brief(value: Any, limit: int = 140) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def _gate_note(score: dict[str, Any]) -> str:
    if score.get("level") is None:
        return {
            "missing_commitment_function_bindings": "Function bindings missing; score withheld",
            "insufficient_target_source_for_correspondence": "Insufficient correspondence evidence; score withheld",
            "low_score_without_verified_negative_facts": "Insufficient evidence; score withheld",
            "missing_saved_block_score": "No saved score",
        }.get(score.get("unscored_reason"), "No scorable result")
    return {
        "recorded_conflict": "Recorded paper-code conflict",
        "supported_absence_within_reviewed_scope": "Supported absence within the reviewed scope",
        "implementation_not_located": "Implementation not located within the reviewed scope",
        "mixed_uncertainty_pending_review": "Mixed absence and uncertainty; judgment pending review",
    }.get((score.get("white_fact_gate") or {}).get("status"), "")


def _penalty_note(detail: dict[str, Any]) -> str:
    reasons = []
    for issue in detail.get("evidence_penalties", []):
        reason = issue.get("reason", "")
        if reason.startswith("validation_status "):
            reason = "Evidence validation failed"
        else:
            reason = {"required evidence source truncated": "Required evidence truncated",
                      "required evidence range insufficient": "Insufficient required evidence range"}.get(reason, reason)
        if reason and reason not in reasons:
            reasons.append(reason)
    return ", ".join(reasons) + f" (evidence factor {_number(detail.get('evidence_factor'))})" if reasons else ""


def _prose(value: Any) -> str:
    """Keep saved paragraphs and Markdown diagrams, escaping active HTML."""
    return str(value or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _diagram(text: str) -> list[str]:
    # A saved path/name may itself contain backticks.
    fence = "`" * max(3, 1 + max((len(m.group()) for m in re.finditer(r"`+", text)), default=0))
    return [fence + "text", text, fence, ""]


def _badge(score: dict[str, Any], *, title: bool = False) -> str:
    mark = grade_mark(score.get("level"))
    if title:
        mark += " **" + GRADE_TITLES.get(score.get("level"), "Not scored") + "**"
        if score.get("review_required"):
            mark += " (pending review)"
    return mark


def _block_locations(block: Any, mapping: Any, locations: SavedLocations) -> list[str]:
    if mapping is None:
        return []
    refs = [*mapping.code_locations, *mapping.entry_points]
    for judgment in mapping.commitment_judgments:
        refs.extend(locations.for_judgment(block.block_id, judgment))
    return list(dict.fromkeys(loc for value in refs if (loc := _location(value))))


def _rationale(mapping: Any) -> str:
    if not mapping:
        return ""
    value = mapping.rationale or ""
    # ID/status summaries are machine bookkeeping, not analysis prose.
    if re.fullmatch(r"\s*[\w.-]+:\s*(?:implemented|partially_implemented|not_found|insufficient_evidence|not_reviewed)(?:\s*;\s*[\w.-]+:\s*(?:implemented|partially_implemented|not_found|insufficient_evidence|not_reviewed))*\s*", value):
        return ""
    return value


def _code(value: Any) -> str:
    """Code spans with safe pipes for GFM table cells."""
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    fence = "`" * (1 + max((len(m.group()) for m in re.finditer(r"`+", text)), default=0))
    return f"{fence} {text} {fence}" if "`" in text else f"{fence}{text}{fence}"


def _paragraphs(value: Any) -> list[str]:
    """Split long saved prose at sentence boundaries without deleting evidence.

    Existing Markdown and fenced flow diagrams remain intact. Plain paragraphs
    are grouped into short reading units; technical tokens are never truncated.
    """
    text = str(value or "").strip()
    if not text:
        return []
    if "```" in text or "~~~" in text or "\n" in text:
        return [_prose(text), ""]
    def inline(prose: str) -> str:
        # Format identifiers without rewriting their spelling. Existing code
        # spans are opaque; ordinary prose and paper/model names remain prose.
        pattern = r"(?<![\w/])(?:[A-Za-z0-9_./-]+\.(?:py|js|ts|cpp|h|json|md)(?::\d+(?:[-–]\d+)?)?|[A-Za-zΔ][A-Za-z0-9_]*_[A-Za-z0-9_]+|[a-z]+(?:[A-Z][A-Za-z0-9]*)+|Δθ)(?!\w)"
        return "".join(part if part.startswith("`") else re.sub(pattern, lambda m: _code(m.group()), _prose(part))
                       for part in re.split(r"(`+[^`]*`+)", prose))
    # Split English sentences too; periods inside filenames/decimals are opaque.
    # Inline code spans are indivisible, including commas in function signatures.
    units, pending = [], ""
    for part in re.split(r"(`+[^`]*`+)", text):
        if part.startswith("`"):
            pending += part
            continue
        for token in re.split(r"(?<=[。；;])|(?<=[.!?])(?=\s+[A-Z])|(?<=[、，])", part):
            pending += token
            if re.search(r"[。；;.!?、，]$", token):
                units.append(pending)
                pending = ""
    if pending:
        units.append(pending)
    rows, paragraph = [], ""
    for unit in units:
        if len(paragraph) + len(unit) > 190 and paragraph:
            rows.extend([inline(paragraph), ""])
            paragraph = ""
        paragraph += unit
    if paragraph:
        rows.extend([inline(paragraph), ""])
    return rows


def _function_rows(result: Any, block: Any, mapping: Any, locations: SavedLocations) -> list[dict]:
    functions = {f.function_id: f for f in result.paper_system.functions}
    commitments = {c.commitment_id: c for c in block.commitments}
    rows = []
    for judgment in (mapping.commitment_judgments if mapping else []):
        commitment = commitments.get(judgment.commitment_id)
        function = functions.get(commitment.function_id) if commitment else None
        evidence = judgment.execution_evidence or {}
        rows.append({"judgment": judgment, "id": judgment.commitment_id,
                     "function_id": commitment.function_id if commitment else "",
                     "name": function.name if function else commitment.statement if commitment else judgment.commitment_id,
                     "symbol": evidence.get("function_symbol") or evidence.get("call_graph_symbol") or "",
                     "definition": evidence.get("function") if isinstance(evidence.get("function"), str) else "",
                     "call": evidence.get("call") if isinstance(evidence.get("call"), str) else "",
                     "refs": locations.for_judgment(block.block_id, judgment)})
    return rows


def _audit_records(result: Any, block: Any, mapping: Any, rows: list[dict]) -> list[dict]:
    """Group only explicitly linked records; retain every negative observation."""
    records, linked = [], set()
    for gap in (mapping.core_gap_checks if mapping else []):
        name = gap.get("gap") or gap.get("capability_loss")
        if not name:
            continue
        owner = gap.get("commitment_id")
        owners = [r for r in rows if r["id"] == owner or gap.get("check_id") in r["judgment"].core_gap_check_ids]
        linked.update(r["id"] for r in owners)
        validation = gap.get("validation_status")
        category = ("Validated gap record" if validation == "accepted" else
                    "Rejected gap claim" if validation == "rejected" else "Gap record awaiting validation")
        records.append({"name": name, "category": category,
                        "scope": gap.get("reviewed_scope") or "Review scope was not separately specified in the original record.",
                        "impact": list(dict.fromkeys(v for v in [gap.get("capability_loss"),
                                      *(r["judgment"].gap_impact for r in owners)] if v)),
                        "basis": list(dict.fromkeys(v for v in [gap.get("explanation"), gap.get("validation_reason"),
                                     *(r["judgment"].unresolved for r in owners)] if v)),
                        "ids": [block.block_id, *(r["id"] for r in owners),
                                *(r["function_id"] for r in owners if r["function_id"])],
                        "refs": list(dict.fromkeys(loc for ref in gap.get("code_references", []) if (loc := _location(ref)))),
                        "quotes": list(dict.fromkeys(ref["quote"] for ref in gap.get("code_references", [])
                                      if isinstance(ref, dict) and ref.get("quote")))})
    categories = {"not_found": "Implementation not found (original judgment)",
                  "insufficient_evidence": "Insufficient evidence; unconfirmed", "not_reviewed": "Not reviewed",
                  "partially_implemented": "Partial implementation or limited scope"}
    for row in rows:
        j = row["judgment"]
        if j.commitment_id in linked or (j.status == "implemented" and not j.unresolved and not j.gap_impact):
            continue
        records.append({"name": row["name"], "category": categories.get(j.status, "Impact record awaiting confirmation"),
                        "scope": "Material submitted for this review; cited locations follow this entry." if row["refs"] else "Review scope was not separately specified in the original record.",
                        "impact": [j.gap_impact] if j.gap_impact else [],
                        "basis": [j.unresolved] if j.unresolved else [],
                        "ids": [block.block_id, row["id"], *([row["function_id"]] if row["function_id"] else [])],
                        "refs": row["refs"]})
    # Exact repetition can be omitted; similarity is not evidence of equivalence.
    seen = {str(v) for r in records for v in [r["name"], *r["impact"], *r["basis"]]}
    for category, values in (("Original gap record", mapping.missing_stages if mapping else []),
                              ("Unconfirmed", mapping.unresolved if mapping else []),
                              ("Unconfirmed details (original record)", mapping.unconfirmed_details if mapping else []),
                              ("Unresolved call evidence", [v for row in rows
                                  for v in (row["judgment"].execution_evidence or {}).get("open_questions", [])
                                  if isinstance(v, str)])):
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            records.append({"name": value, "category": category,
                            "scope": "Retain the original scope without extrapolating to unreviewed code.", "impact": [], "basis": [],
                            "ids": [block.block_id], "refs": []})
    requirements = {r.requirement_ref: r for r in result.behavior_requirements}
    for function_mapping in result.function_mappings:
        if function_mapping.function_id not in block.function_ids:
            continue
        for check in function_mapping.behavior_checks:
            if check.status != "contradicted" or check.proof_basis != "observed_conflict":
                continue
            requirement = requirements.get(check.requirement_ref)
            records.append({"name": "Paper-code behavioral conflict", "category": "Recorded behavioral conflict",
                            "scope": "Saved evidence for this behavioral requirement.", "impact": [check.observed_behavior],
                            "basis": [v for v in [requirement.expected_behavior if requirement else "", check.reason,
                                     check.counterexample] if v],
                            "ids": [block.block_id, function_mapping.function_id, check.requirement_ref],
                            "refs": [r.locator for r in check.code_references], "paper": check.paper_evidence_ids})
    return records


def _call_lines(block: Any, rows: list[dict], locations: SavedLocations) -> list[str]:
    # Group incoming edges by target. Do not concatenate separate edges into a
    # speculative multi-hop chain. Source explanations stay beside the diagram.
    lines, seen, incoming = [], set(), {}
    for row in rows:
        if row["call"] and row["call"] not in seen:
            seen.add(row["call"])
            lines.extend(_paragraphs(row["call"]))
        evidence = row["judgment"].execution_evidence or {}
        for caller in evidence.get("call_graph_callers", []) or []:
            if not isinstance(caller, dict) or not caller.get("caller") or not row["symbol"]:
                continue
            path = _location(caller)
            if caller.get("line"):
                path += ":" + str(caller["line"])
            edge = f"{caller['caller']} → {row['symbol']}" + (f"  [{path}]" if path else "")
            if edge not in seen:
                seen.add(edge)
                incoming.setdefault(row["symbol"], []).append((caller["caller"], path, edge))
    for symbol, callers in incoming.items():
        if len(callers) == 1:
            lines.extend(_diagram(callers[0][2]))
        else:
            lines.extend(_diagram("\n".join(caller + (f"  [{path}]" if path else "")
                                            for caller, path, _ in callers)
                                  + "\n        ↓ (called by the callers above)\n" + symbol))
    if incoming:
        lines.extend(["These edges come from saved index records and do not independently establish source-level verification; the original review explains the invocation evidence.", ""])
    return lines or ["No directly displayable call chain was saved; unverified call relations are not filled in.", ""]


def _summary(rows: list[dict], records: list[dict], score: dict, mapping: Any) -> str:
    """Balance located capabilities and limitations; never use a gap as the whole summary."""
    located = list(dict.fromkeys(r["name"] for r in rows
                                if r["judgment"].status in {"implemented", "partially_implemented"}))
    positive = "Located implementations for " + ", ".join(located[:3]) + (", among others" if len(located) > 3 else "") if located else ""
    gaps = [r for r in records if r["category"] in {"Validated gap record", "Original gap record", "Recorded behavioral conflict"}]
    gaps += [r for r in records if r["category"] == "Implementation not found (original judgment)"]
    boundary = gaps[0]["name"] if gaps else next((r["basis"][0] if r["basis"] else r["name"] for r in records), "")
    if gaps and gaps[0]["category"] == "Implementation not found (original judgment)":
        boundary = "Implementation not found: " + boundary
    if positive and boundary:
        return _brief(positive, 100).rstrip("。；") + "；" + _brief(boundary, 100).rstrip("。；") + "。"
    return (positive + "。" if positive else "") + _judgment_note(score, mapping)


def _capability_rows(rows: list[dict]) -> list[dict]:
    """Collapse repeated reviews of the same located implementation, not unrelated functions."""
    grouped = {}
    for row in rows:
        key = (row["symbol"], tuple(row["refs"][:1]), row["judgment"].status) if row["symbol"] else (row["id"],)
        if key not in grouped:
            grouped[key] = {**row, "names": [], "refs": []}
        item = grouped[key]
        if row["name"] not in item["names"]:
            item["names"].append(row["name"])
        item["refs"] = list(dict.fromkeys([*item["refs"], *row["refs"]]))
        item["name"] = " / ".join(item["names"])
    return list(grouped.values())


def _judgment_note(score: dict, mapping: Any) -> str:
    if note := _gate_note(score):
        return note + ("; judgment pending review." if score.get("review_required") else ".")
    return {"black": "Available verification supports the block's consistency judgment; see this section for specific checks and evidence boundaries.",
            "half": "Some implementation was found, but capability gaps or evidence boundaries remain; see this section and the gap audit.",
            "white": "The original assessment records an absent or inconsistent implementation; see the gap audit for facts and scope."}.get(score.get("level"), "Available information is insufficient for a consistency judgment.")


def _main_gap(record: dict) -> bool:
    return record["category"] in {"Validated gap record", "Original gap record", "Implementation not found (original judgment)", "Recorded behavioral conflict"}


def _gap_key(block_id: str, number: int) -> str:
    return "gap-" + re.sub(r"[^a-z0-9_-]", "-", block_id.lower()) + f"-{number:02d}"


def _summary_sentences(value: Any) -> list[str]:
    # Saved identifiers inside backticks are indivisible. Splitting at English
    # sentence boundaries must not split file extensions or source line ranges.
    opaque = {}
    def protect(match: re.Match) -> str:
        key = f"\x00{len(opaque)}\x00"
        opaque[key] = match.group()
        return key
    text = re.sub(r"`+[^`]*`+", protect, str(value or ""))
    parts = re.split(r"(?<=[。；])|(?<=[.!?])\s+(?=[A-Z])", text)
    result = []
    for part in parts:
        for key, original in opaque.items():
            part = part.replace(key, original)
        if part.strip():
            result.append(part.strip())
    return result


def _gap_summary(record: dict, number: int, key: str) -> list[str]:
    # Do not clip off a trailing absence/uncertainty statement, or cut a function
    # identifier in half. A short, complete excerpt is useful; otherwise retain
    # the exact conclusion in section 5 and use an explicit reference here.
    first = next(iter(_summary_sentences(record["name"])), "")
    topic = first if len(first) <= 70 else "See the corresponding record for the complete original gap description."
    ids = record["ids"][1:2] or record["ids"][:1]
    identity = "、".join(_code(v) for v in ids)
    candidates = [s for value in record["impact"] for s in _summary_sentences(value) if len(s) <= 70]
    negative = re.compile(r"\u672a|\u7f3a|\u4e0d\u80fd|\u65e0\u6cd5|\u6ca1\u6709|\u4e0d\u5b58\u5728|\u4e0d\u8db3|\u4e0d\u4e00\u81f4|\b(?:missing|cannot|unable|not|no|absent|without)\b", re.I)
    impact = next((s for s in candidates if negative.search(s)), "")
    if not impact:
        # An original impact that is already short can be kept in full. Avoid
        # presenting a positive paper-capability prefix as the gap's impact.
        impact = next((str(v).strip() for v in record["impact"] if len(str(v).strip()) <= 70),
                      "See the corresponding record below for impact and review scope.")
    lines = [f"{number}. **Issue ({_md(record['category'])}):** {identity}; {_md(topic)}", ""]
    lines.extend(["   **Impact:** " + _md(impact), "",
                  f"   See the [corresponding record](#{key}) in Section 5 for the complete gap and review scope.", ""])
    return lines


def _record_lines(record: dict) -> list[str]:
    lines = []
    if record.get("anchor"):
        lines.extend([f'<a id="{record["anchor"]}"></a>', ""])
    lines.extend(["**1. Gap description**", "", f"**{_md(record['category'])}:**", "",
                  *_paragraphs(record["name"]), "**2. Review scope**", "", *_paragraphs(record["scope"])])
    for label, values in (("Impact", record["impact"]), ("Rationale", record["basis"])):
        lines.extend([f"**{3 if label == 'Impact' else 4}. {label}**", ""])
        for value in dict.fromkeys(values or ["Not separately specified in the original record; no additional inference is made."]):
            lines.extend(_paragraphs(value))
    if record["refs"]:
        lines.extend(["Related code locations: " + "; ".join(_code(p) for p in record["refs"]), ""])
    if record.get("paper"):
        lines.extend(["Paper evidence: " + ", ".join(_code(p) for p in record["paper"]), ""])
    for quote in record.get("quotes", []):
        lines.extend(_diagram(quote))
    lines.extend(["**5. Related block or function IDs**", "",
                  ", ".join(_code(v) for v in record["ids"]) or "Not separately specified in the original record.", ""])
    return lines


def _overview_lines(rows: list[dict]) -> list[str]:
    lines = ["| Core capability | Key implementation | Code location |", "|---|---|---|"]
    for row in _capability_rows(rows):
        symbol = _code(row["symbol"]) if row["symbol"] else "No corresponding function symbol saved"
        evidence = "; ".join(_code(p) for p in row["refs"][:2]) or "No corresponding location saved"
        if row["judgment"].status == "not_found":
            symbol = "Search target: " + _code(row["symbol"]) + "; implementation not found" if row["symbol"] else "Implementation not found"
            evidence = "Reviewed candidates: " + evidence
        elif row["judgment"].status in {"insufficient_evidence", "not_reviewed"}:
            symbol += " (insufficient evidence or not reviewed)"
            evidence = "Candidate locations: " + evidence
        lines.append(f"| {_md(_brief(row['name'], 65))} | {symbol} | {evidence} |")
    if not rows:
        lines.append("| No function-level details saved | — | No corresponding location saved |")
    return [*lines, ""]


def _authored_overview(content: dict, rows: list[dict]) -> str:
    """Rearrange bound editorial tables without changing their prose/evidence."""
    text = content["overview"]
    match = re.search(r"(?m)^\|.*(?:\n\|.*)*", text)
    if not match or match[0].splitlines()[0] == "| Core capability | Key implementation | Code location |":
        return text
    old = [[c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]] for line in match[0].splitlines()[2:]]
    table, notes = ["| Core capability | Key implementation | Code location |", "|---|---|---|"], []
    for capability, implementation, description in old:
        refs = list(dict.fromkeys(p for r in rows if r["symbol"] and f'`{r["symbol"]}`' in implementation for p in r["refs"]))
        # A narrative row may cite a path rather than a symbol; retain that path.
        refs.extend(p for p in re.findall(r"`([^`]+)`", implementation)
                    if re.search(r"\.(?:py|js|ts|cpp|c|h|md)(?::\d+)?$", p) and p not in refs)
        location = "; ".join(_code(p) for p in refs[:2]) or "See original location records below for candidate scope"
        table.append(f"| {capability} | {implementation} | {location} |")
        notes.append(f"- **{capability}：** {description}")
    return text[:match.start()] + "\n".join(table) + "\n\n**Implementation notes and verification status:**\n\n" + "\n".join(notes) + text[match.end():]


def _authored_supplements(content: dict, rows: list[dict], refs: list[str]) -> tuple[list[str], list[str]]:
    shown = "\n".join(str(v) for v in content.values())
    overview, calls = [], []
    extra = list(dict.fromkeys(p for p in [*content.get("paths", []), *refs]
                              if p.replace("–", "-") not in (content["overview"] + content["calls"]).replace("–", "-")))
    if extra:
        overview.extend(["**Other original location records:**", "", *_diagram("\n".join(extra))])
    for row in rows:
        if row["symbol"] and row["symbol"] not in shown:
            label = "Search target" if row["judgment"].status == "not_found" else "Original reviewed symbol"
            overview.extend([f"{_code(row['id'])}: {label} {_code(row['symbol'])}; {STATUS_LABELS.get(row['judgment'].status, 'Original verification status retained')}.", ""])
    # Keep saved explanations intact, and add indexed edges separately so that
    # editorial narratives cannot hide the original caller/path/line evidence.
    indexed_rows = [{**r, "call": ""} for r in rows if (r["judgment"].execution_evidence or {}).get("call_graph_callers")]
    if indexed_rows:
        calls.extend(["**Original indexed call records:**", "", *_call_lines(None, indexed_rows, None)])
    return overview, calls


def _authored_audit(text: str) -> str:
    """Normalize legacy field labels once; already numbered records are stable."""
    text = re.sub(r"(?m)^\*\*Validated gap record:\*\*", "**1. Gap description**\n\n**Validated gap record:**", text)
    text = re.sub(r"(?m)(^\*\*1\. Gap description\*\*\s*){2,}", "**1. Gap description**\n\n", text)
    for n, label in [(2, "Review scope"), (3, "Impact"), (4, "Rationale")]:
        text = re.sub(r"(?m)^" + label + "：", f"**{n}. {label}**\n\n", text)
    text = text.replace("**Missing links in original review records:**", "**5. Related block or function IDs**\n\n**Missing links in original review records:**")
    text = re.sub(r"(?m)(^\*\*5\. Related block or function IDs\*\*\s*){2,}", "**5. Related block or function IDs**\n\n", text)
    warning = "**Scope wording requires review:** the original impact statement says the capability cannot execute in this repository, but evidence covers only the listed candidate source. The original judgment is retained without treating it as a complete repository-wide review."
    if "Cannot execute in this repository." in text and "candidate" in text.lower() and warning not in text:
        text = text.replace("Cannot execute in this repository.", "Cannot execute in this repository.\n\n" + warning)
    return text


def render_v5_report(result: Any) -> str:
    """Render capability-oriented editorial content with immutable saved grades."""
    narrative = saved_narrative(result)
    authored = narrative["blocks"] if narrative else {}

    def name(block: Any) -> str:
        return authored.get(block.block_id, {}).get("name", block.name)

    scores = {s["block_id"]: s for s in result.run_metadata["fidelity_scoring"]["blocks"]}
    mappings = {m.block_id: m for m in result.block_mappings}
    locations = SavedLocations(result)
    blocks = []
    for i, block in enumerate(result.blocks, 1):
        mapping = mappings.get(block.block_id)
        score = scores.get(block.block_id, {"level": None, "details": [], "unscored_reason": "missing_saved_block_score"})
        rows = _function_rows(result, block, mapping, locations)
        records = _audit_records(result, block, mapping, rows)
        blocks.append((i, block, mapping, score, rows, records, _block_locations(block, mapping, locations)))
    title = Path(result.paper_system.paper_locator.replace("\\", "/")).stem if result.paper_system.paper_locator else "Paper title not recorded"
    lines = ["# Paper-Code Fidelity Assessment", "", f"> **Assessment subject:** *{_md(title)}*  ",
             "> **Focus:** implementation correspondence, invocation evidence, and capability gaps between the paper and its open-source code", "",
             "## 1. Assessment Overview", "", _md(title), "",
             "This report compares the paper's method with its open-source implementation, focusing on whether claimed core algorithms, processing steps, and key execution conditions are implemented.", "",
             "For each major method step, the analysis locates corresponding code and examines missing algorithms, implementation differences, additional processing, and changes in control logic.", "",
             f"This analysis identified {len(blocks)} main Capability Blocks:", ""]
    lines.extend(f"{i}. {_md(name(b))}" for i, b, *_ in blocks)
    lines.extend(["", "Block judgments and supporting evidence follow.", "", "### Executive Summary", "",
                  "| Capability Block | Judgment | Summary |", "|---|:---:|---|"])
    for i, b, m, score, rows, records, refs in blocks:
        note = _summary(rows, records, score, m)
        if b.block_id in authored:
            note = authored[b.block_id]["summary"]
        if score.get("review_required"):
            note += " Judgment pending review."
        lines.append(f"| {_md(name(b))} | {_badge(score)} | {_md(note)} |")
    lines.extend(["", f"**Symbols:** {grade_mark('black')} means Consistent; {grade_mark('half')} means Partially Consistent, with remaining gaps or evidence boundaries; {grade_mark('white')} means implementation not found or inconsistent with the paper. Function existence or invocation alone does not verify formula precision, integration, or the full downstream result-consumption chain.", ""])
    if any(score.get("level") is None for _, _, _, score, *_ in blocks):
        lines.extend(["A dash means the original record is unscored, not that the capability is missing.", ""])
    if not execution_summary(result)["run_complete"]:
        lines.extend(["Run completeness or validity remains unconfirmed; original judgments are retained above.", ""])
    if result.run_metadata.get("experiment_scope", {}).get("paper_function_names"):
        lines.extend(["This report covers only the registered capability scope.", ""])
    lines.extend(["---", "", "## 2. Paper-Code Correspondence", "",
                  "This table summarizes core objectives and main code evidence; Section 3 provides implementation details.", "",
                  "| Capability Block | Paper objective | Main code evidence | Judgment |", "|:--|:--|:--|:--:|"])
    for i, b, m, score, rows, records, refs in blocks:
        if b.block_id in authored:
            cells = authored[b.block_id]["correspondence"]
            lines.append("| " + " | ".join([*cells, _badge(score)]) + " |")
            continue
        located = [r for r in rows if r["symbol"] and r["judgment"].status in {"implemented", "partially_implemented"}]
        values = [located[0]["symbol"], *located[0]["refs"][:2]] if located else refs[:2]
        evidence = "; ".join(_code(v) for v in values) or "No locatable code evidence saved"
        if not located and refs:
            evidence = "Reviewed candidates: " + evidence
        lines.append(f"| **{_md(b.name)}** | {_md(_brief(b.purpose or b.name, 95))} | {evidence} | {_badge(score)} |")
    lines.extend(["", f"**Reading guide:** this table is an overview, not a substitute for the evidence analysis. {grade_mark('black')}: Consistent; {grade_mark('half')}: Partially Consistent; {grade_mark('white')}: implementation not found or inconsistent.", "", "---", "",
                  "## 3. Detailed Analysis", "", "> **Structure:** implementation overview, key call chains, unresolved items, and consistency judgment. Representative evidence appears here; Section 5 provides gaps and review scope.", ""])
    for i, b, m, score, rows, records, refs in blocks:
        if b.block_id in authored:
            content = authored[b.block_id]
            extra_overview, extra_calls = _authored_supplements(content, rows, refs)
            lines.extend([f"### 3.{i} {_md(name(b))}", "", "#### Implementation Overview", "",
                          _authored_overview(content, rows), "", *extra_overview,
                          "#### Key Call Chains", "", content["calls"], "", *extra_calls,
                          "#### " + content["uncertainties_heading"], "", content["uncertainties"], "",
                          "#### Consistency Judgment", "", "> " + _badge(score, title=True), "", content["conclusion"], ""])
            if i < len(blocks):
                lines.extend(["---", ""])
            continue
        lines.extend([f"### 3.{i} {_md(b.name)}", "", "#### Implementation Overview", "", *_paragraphs(b.purpose or b.name),
                      *_overview_lines(rows)])
        if refs:
            lines.extend(["**Main code locations:**", "", *_diagram("\n".join(refs))])
        for paragraph in dict.fromkeys(r["definition"] for r in rows if r["definition"]):
            lines.extend(_paragraphs(paragraph))
        lines.extend(["#### Key Call Chains", "", *_call_lines(b, rows, locations),
                      "#### Unresolved Items", ""])
        for n, record in enumerate(records, 1):
            if _main_gap(record):
                lines.extend(_gap_summary(record, n, _gap_key(b.block_id, n)))
            else:
                lines.extend([f"{n}. **{_md(record['category'])}：**", "", *_paragraphs(record["name"])])
                for value in dict.fromkeys([*record["impact"], *record["basis"]]):
                    lines.extend(_paragraphs(value))
                lines.extend(["Review scope: " + _prose(record["scope"]), ""])
                if record["refs"]:
                    lines.extend(["Evidence locations: " + "; ".join(_code(p) for p in record["refs"]), ""])
        if not records:
            lines.extend(["The original record lists no additional unresolved items; this does not establish complete verification of numerical precision or downstream result consumption.", ""])
        lines.extend(["#### Consistency Judgment", "", "> " + _badge(score, title=True), "", _judgment_note(score, m), ""])
        for value in (score.get("semantic_audit_basis"), _rationale(m)):
            if value:
                lines.extend(_paragraphs(value))
        if m and m.execution_status != "completed":
            lines.extend(["Review execution status: " + EXECUTION_LABELS.get(m.execution_status, "Unknown") + ".", ""])
        for d in score.get("details", []):
            if penalty := _penalty_note(d):
                lines.extend([_code(d["commitment_id"]) + "：" + _md(penalty), ""])
        stale = any(r["id"] == d["commitment_id"] and r["judgment"].status != d.get("status") for r in rows for d in score.get("details", []))
        conflict = score.get("level") == "black" and any(r["category"] in {"Recorded behavioral conflict", "Validated gap record"} for r in records)
        if stale or conflict:
            lines.extend(["**Judgment and evidence require review:** " + ("Current verification status differs from the score snapshot" if stale else "The original grade conflicts with gap records") + "; original judgment retained without automatic revision.", ""])
        if i < len(blocks):
            lines.extend(["---", ""])
    lines.extend(["## 4. Overall Method-Implementation Correspondence", ""])
    for i, b, m, score, rows, records, refs in blocks:
        paths = authored.get(b.block_id, {}).get("paths", refs)
        lines.extend(_diagram("Paper description:\n" + name(b) + "\n        │\n        ▼\nCode implementation:\n" + ("\n".join(paths) or "Implementation location not recorded") + "\n        │"))
        lines.extend([_badge(score, title=True), ""])
    lines.extend(["---", "", "## 5. Main Inconsistencies", ""])
    any_gap = False
    for i, b, m, score, rows, records, refs in blocks:
        if b.block_id in authored:
            if authored[b.block_id].get("gaps"):
                any_gap = True
                lines.extend([f"### {_md(name(b))}", "", _authored_audit(authored[b.block_id]["gaps"]), ""])
            continue
        gaps = [r for r in records if _main_gap(r)]
        if gaps:
            any_gap = True
            lines.extend([f"### {_md(b.name)}", ""])
            for n, record in enumerate(records, 1):
                if _main_gap(record):
                    lines.extend(_record_lines({**record, "anchor": _gap_key(b.block_id, n)}))
    for mapping in result.flow_mappings:
        if mapping.status == "inconsistent" and mapping.execution_status == "completed" and flow_scope_for_mapping(result, mapping) == "in_scope":
            any_gap = True
            lines.extend([f"### Workflow Difference {_md(mapping.relation_id)}", "", *_paragraphs(mapping.missing_link), *_paragraphs(mapping.rationale)])
    if not any_gap:
        lines.extend(["The original record lists no established main gap; see Section 3 for unresolved items.", ""])
    lines.extend(["---", "", "## 6. Overall Fidelity Judgment", "", "Correspondence of the main capabilities:", ""])
    for i, b, m, score, rows, records, refs in blocks:
        lines.append(f"- {_md(name(b))}：{_badge(score)}。")
    lines.extend(["", "The symbols retain the original block judgments; implementation differences and evidence boundaries are detailed above.", ""])
    return "\n".join(lines)


