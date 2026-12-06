"""Pure Chinese report rendering; completion comes from execution_state."""
from __future__ import annotations
import re
from collections import Counter
from pathlib import Path
from typing import Any
from fidelity_eva import system_fidelity
from fidelity_eva.execution_state import execution_summary, flow_scope, flow_scope_for_mapping
from fidelity_eva.capability_summary import (
    confirmed_block_capability, confirmed_block_gaps, confirmed_commitment_capability,
    is_function_presence_mapping, function_presence_coverage,
)

def case_label(
    paper_locator: str | Path | None,
    code_root: str | Path | None,
) -> str:
    """Name the run after its case: the ``caseN`` directory when there is one,
    otherwise the repository directory name."""
    for value in (paper_locator, code_root):
        if not value:
            continue
        for part in reversed(Path(str(value)).parts):
            if re.fullmatch(r"case\d+", part, flags=re.IGNORECASE):
                return part.casefold()
    if code_root:
        name = Path(str(code_root)).resolve().name
        if name:
            return _safe_name(name)
    if paper_locator:
        stem = Path(str(paper_locator)).stem
        if stem:
            return _safe_name(stem)
    return "case"


def _safe_name(value: str) -> str:
    """Keep a name usable as a file name on every platform."""
    cleaned = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff._-]+", "_", value).strip("._")
    return cleaned or "case"


#: Chinese labels for the status vocabulary and the consistency judgment the
#: report derives from it: readers see Consistent/Partially Consistent; raw codes remain in
#: the JSON.
_CONSISTENCY_LABELS = {
    "implemented": "Found",
    "partially_implemented": "Partially found",
    "placeholder": "Placeholder only",
    "not_found": "Not found",
    "not_found_in_scope": "Not found",
    "insufficient_evidence": "Unconfirmed",
    "review_incomplete": "Review incomplete",
    "external": "External implementation",
    "not_reviewed": "Not reviewed",
}
#: Execution-state wording: a round that never completed yields no judgment,
#: which is different from a completed review that found the evidence thin.
INCOMPLETE_REVIEW_NOTE = ("Review is incomplete due to a failed request or budget limit; no conclusion is available. "
                          "This execution status counts as neither missing functionality nor passed verification.")
#: One sentence per status, reused by the correspondence table, the item
#: analysis, and the divergence section so one verdict is never phrased twice.
_IMPLEMENTATION_SENTENCES = {
    "implemented": "A corresponding implementation of this main capability was found in the code.",
    "partially_implemented": "Only part of this block's implementation was found; see item-level records for missing or disconnected functions.",
    "placeholder": "Only a placeholder or stub was found; substantive logic was not located.",
    "not_found": "No corresponding implementation was found within the searched and reviewed scope.",
    "not_found_in_scope": "No corresponding implementation was found within the searched and reviewed scope.",
    "insufficient_evidence": "No identifiable entry point or executable source was found within the searched and reviewed scope.",
    "external": "An external system or service performs this behavior; only integration call sites are visible here.",
}
_ANALYSIS_SENTENCES = {
    "implemented": "The block's implementation was found; behavioral consistency with the paper requires a separate judgment.",
    "partially_implemented": "Only part of the block was found; located functions and confirmed absence or disconnection are recorded separately.",
    "placeholder": "A placeholder alone does not establish implementation of this capability.",
    "not_found": "No implementation was found; not observed does not mean nonexistent. Review again with an expanded search scope.",
    "not_found_in_scope": "No implementation was found; not observed does not mean nonexistent. Review again with an expanded search scope.",
    "insufficient_evidence": "The capability remains unconfirmed; not observed does not mean nonexistent. Review again with additional verifiable material.",
    "external": "This behavior occurs outside the reviewed repository, which provides only integration.",
}
#: Statuses that read as a divergence from the paper, with the divergence type
#: the report labels them.
_DIFFERENCE_TYPES = {
    "partially_implemented": "Some functions are missing or disconnected",
    "placeholder": "Placeholder implementation only",
    "not_found": "Entire block missing",
    "not_found_in_scope": "Entire block missing",
}
#: paper.py records the sections it left out under this prefix; the report's
#: scope statement quotes it so a reader knows what the paper side never read.
_EXCLUDED_SECTIONS_PREFIX = "Paper sections excluded from input"


def _consistency_label(status: str) -> str:
    return _CONSISTENCY_LABELS.get(status, status)


def _cn_number(index: int) -> str:
    numerals = "\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341"
    return numerals[index - 1] if 1 <= index <= len(numerals) else str(index)


def _display_path(value: str) -> str:
    """Paths read the same whichever platform recorded them."""
    return str(value).replace("\\", "/")


def _one_line(value: str, limit: int = 0) -> str:
    text = " ".join(str(value).split())
    if limit and len(text) > limit:
        text = text[:limit].rstrip() + "…"
    return text


def _boundary_under_review(function: Any) -> bool:
    return getattr(function, "boundary_status", "stated") == "review"


def _overall_verdict(counts: Counter, total: int, *, explicit_gaps: int = 0) -> str:
    """One word for the whole run: how much of the paper the code was found to hold.

    ``partially_implemented`` counts as found-but-incomplete, so a run whose
    blocks are mostly partial still reads as Moderate rather than Low; an
    unconfirmable block stays in the denominator, because "not checked" is not
    evidence of implementation either. Any confirmed partial or missing block caps the
    verdict below High.

    ``explicit_gaps`` counts functions the review determined to be absent. A
    block only needs most of its functions, so it can read as implemented while
    still holding a recorded gap; the coverage label must not claim High on that
    strength, or the run would report full coverage over a capability it
    recorded as missing.
    """
    if not total:
        return "Undetermined"
    implemented = counts.get("implemented", 0)
    partial = counts.get("partially_implemented", 0)
    if implemented + partial == 0:
        return "Undetermined"
    if not explicit_gaps and not partial and not counts.get("not_found") \
            and not counts.get("not_found_in_scope") and implemented * 3 >= total * 2:
        return "High"
    if implemented * 3 >= total or (implemented + partial) * 3 >= total * 2:
        return "Moderate"
    return "Low"


def _closing_statement(verdict: str) -> str:
    return {
        "High": "Executable implementations were found for most main capabilities; specific algorithms and parameters still require separate verification.",
        "Moderate": "Executable implementations were found for some main capabilities; the remainder require more evidence or review.",
        "Low": "Executable implementations were found for only a few main capabilities.",
        "Undetermined": "The review could not establish judgments for the claimed capabilities; provide verifiable material for further review.",
    }.get(verdict, "")


def _verdict_summary(counts: Counter) -> str:
    parts = []
    if counts.get("implemented"):
        parts.append(f"{counts['implemented']} substantive implementations found")
    if counts.get("partially_implemented"):
        parts.append(f"{counts['partially_implemented']} partial implementations found")
    if counts.get("not_found") or counts.get("not_found_in_scope"):
        parts.append(f"{counts.get('not_found', 0) + counts.get('not_found_in_scope', 0)} implementations not found")
    if counts.get("insufficient_evidence"):
        parts.append(f"{counts['insufficient_evidence']} unconfirmed due to insufficient evidence")
    sentence = f"Verification results: {', '.join(parts)}." if parts else ""
    if any(counts.get(status) for status in _DIFFERENCE_TYPES):
        sentence += " See Section 5 for differences and gaps."
    elif not counts.get("insufficient_evidence"):
        sentence += " No entire main capability block was found to be missing."
    return sentence


def _location_cell(locations: list[str], shown: int = 3) -> str:
    if not locations:
        return "—"
    cell = "<br>".join(f"`{_md(value)}`" for value in locations[:shown])
    if len(locations) > shown:
        cell += f" ({len(locations)} locations total)"
    return cell


def _display_locations(entry_points: list[str], code_locations: list[str]) -> list[str]:
    """Entry points when the review named them, their locations otherwise."""
    values = entry_points or code_locations
    return [item for item in (_display_path(value) for value in values) if item]


def _has_reviewed_source(result, subject_type: str, subject_id: str,
                         evidence_ids: list[str], locations: list[str]) -> bool:
    """Require a cited source row actually submitted for this subject.

    This establishes the provenance of a recorded gap, not repository-wide
    absence. Candidate paths or scanner evidence alone do not qualify.
    """
    evidence = {item.evidence_id: item for item in result.repository.evidence}
    cited = set(evidence_ids)
    locators = {_display_path(value).split(" (", 1)[0] for value in locations}
    for packet in result.run_metadata.get("source_evidence_packets", []):
        if (packet.get("subject_type") != subject_type or packet.get("subject_id") != subject_id
                or packet.get("execution_status") != "completed"):
            continue
        for row in packet.get("offered", []):
            ref = row.get("code_evidence_id")
            source = evidence.get(ref)
            row_locations = {_display_path(row.get("locator", "")),
                             _display_path(row.get("path", "")) + ":" + row.get("symbol", "")}
            if (ref in cited and source is not None and source.directly_observed
                    and row.get("source_role") == "source" and row.get("source")
                    and source.source_hash and source.source_hash == row.get("source_hash")
                    and locators & row_locations):
                return True
    return False


def _commitment_rows(result: Any, block: Any, mapping: Any) -> list[dict[str, Any]]:
    """Pair every function unit or legacy commitment with its own judgment."""
    judgments = {item.commitment_id: item for item in getattr(mapping, "commitment_judgments", [])}
    gaps = confirmed_block_gaps(result, mapping) if mapping else []
    rows = []
    for commitment in getattr(block, "commitments", []):
        function_id = getattr(commitment, "function_id", "")
        unit = "function" if function_id else "commitment"
        judgment = judgments.get(commitment.commitment_id)
        status = judgment.status if judgment else "not_reviewed"
        unresolved = judgment.unresolved if judgment else f"No verification result for this {unit}."
        if status == "implemented" and not confirmed_commitment_capability(result, mapping, commitment.commitment_id):
            status = "insufficient_evidence"
            unresolved = unresolved or ("Function definition and invocation evidence remain unconfirmed." if function_id
                                        else "The execution certificate has not been reconciled with the reviewed material.")
        elif status in {"partially_implemented", "not_found"} and not any(
                check.get("commitment_id") == commitment.commitment_id for check in gaps):
            status = "insufficient_evidence"
            unresolved = unresolved or ("Evidence of function absence or disconnection remains unconfirmed." if function_id
                                        else "The gap certificate has not been reconciled with the reviewed material.")
        questions = judgment.execution_evidence.get("open_questions", []) if judgment else []
        if not unresolved and status != "implemented":
            unresolved = "；".join(str(item) for item in questions if item)
        own_gaps = [check for check in gaps if check.get("commitment_id") == commitment.commitment_id]
        not_connected = function_id and status == "partially_implemented" and any(
            check.get("kind") == "omission" and check.get("impact") == "function_not_called"
            for check in own_gaps)
        definitions, calls = [], []
        if status == "implemented" and judgment:
            certificate = judgment.execution_evidence
            refs = certificate.get("code_references", [])
            for packet in result.run_metadata.get("source_evidence_packets", []):
                if (packet.get("subject_type") != "paper_block" or packet.get("subject_id") != block.block_id
                        or packet.get("execution_status") != "completed"
                        or certificate.get("review_batch_id") and
                        packet.get("review_batch_id") != certificate["review_batch_id"]
                        or packet.get("target_commitment_ids") is not None and
                        commitment.commitment_id not in packet["target_commitment_ids"]):
                    continue
                for row in packet.get("offered", []):
                    for ref in refs:
                        if (not isinstance(ref, dict) or ref.get("component_id") != row.get("component_id")
                                or ref.get("evidence_id") != row.get("code_evidence_id")):
                            continue
                        location = _display_path(row.get("locator", ""))
                        if location and ref.get("role") == "function":
                            definitions.append(location)
                        elif location and ref.get("role") == "call":
                            calls.append(location)
        rows.append({"commitment_id": commitment.commitment_id, "function_id": function_id,
                     "statement": commitment.statement,
                     "status": status, "gap_impact": judgment.gap_impact if judgment else "",
                     "unresolved": unresolved, "not_connected": bool(not_connected),
                     "function_locations": list(dict.fromkeys(definitions)),
                     "call_locations": list(dict.fromkeys(calls))})
    return rows


def _report_items(
    result: system_fidelity.SystemFidelityResult,
    functions_by_id: dict[str, Any],
    components_by_id: dict[str, Any],
    function_mappings: dict[str, Any],
) -> list[dict[str, Any]]:
    """One report item per block, or per function when the detailed path ran.

    Both carry the same fields, so the sections below do not need to know
    which mode produced them.
    """
    items: list[dict[str, Any]] = []
    def behavior_details(function_ids: list[str]) -> list[dict[str, Any]]:
        checks = {check.requirement_ref: check for mapping in result.function_mappings for check in mapping.behavior_checks}
        return [{"requirement": requirement, "check": checks.get(requirement.requirement_ref)
                 or system_fidelity.BehaviorCheck(requirement.requirement_ref)}
                for requirement in result.behavior_requirements
                if requirement.function_id in function_ids and requirement.scope_decision != "excluded"]
    completion = execution_summary(result)
    unfinished_behavior = set(completion["unfinished_behavior_subjects"])
    unfinished_flow_ids = set(completion["unfinished_flow_subjects"])
    unfinished_behavior.update(function_id for relation in result.paper_system.relations
                               if relation.relation_id in unfinished_flow_ids
                               for function_id in (relation.source_function_id, relation.target_function_id))
    if result.blocks:
        block_mappings = {item.block_id: item for item in result.block_mappings}
        followups = {row["block_id"]: row for row in result.run_metadata.get("corroboration_reviews", [])}
        for block in result.blocks:
            mapping = block_mappings.get(block.block_id)
            followup = followups.get(block.block_id, {})
            state = completion["followup_states"].get(
                f"paper_block_corroboration:paper_block:{block.block_id}", "completed")
            incomplete = state == "incomplete" or (mapping is not None
                                                   and mapping.execution_status != "completed")
            batched = mapping is not None and mapping.capability_check.get("aggregation") == "commitment_batches"
            core_gaps = confirmed_block_gaps(result, mapping) if mapping and (not incomplete or batched) else []
            gap_locations = list(dict.fromkeys(location for check in core_gaps for location in check["code_locations"]))
            # A round that failed or ran out of budget produced no judgment of
            # its own. That is execution state, not an evidence finding: it is
            # labeled as unfinished, never as "insufficient evidence" and never
            # as a missing capability.
            status = "review_incomplete" if incomplete or mapping is None else mapping.status
            coverage = function_presence_coverage(result, mapping) if is_function_presence_mapping(mapping, block=block) else {}
            majority = coverage.get("majority_confirmed", False)
            # An unjudged commitment keeps the block open here as well. The
            # coverage count only looks at confirmed capabilities, so a block
            # with two confirmed commitments and one the review never judged read
            # as a majority and the report printed Found, while
            # `aggregate_commitment_status` returns insufficient_evidence the
            # moment any judgment is not_reviewed. The report was crediting the
            # paper for a capability the system had deliberately left unclosed.
            unjudged = any(judgment.status == "not_reviewed"
                           for judgment in (mapping.commitment_judgments if mapping else []))
            if majority and not unjudged:
                status = "implemented"
            if status in {"partially_implemented", "not_found"} and not core_gaps:
                status = "insufficient_evidence"
            if status == "implemented" and mapping.capability_check and not confirmed_block_capability(result, mapping):
                status = "insufficient_evidence"
            items.append({
                "semantic_status": mapping.semantic_status if mapping else "not_reviewed",
                "behavior_details": behavior_details(block.function_ids),
                "behavior_incomplete": bool(set(block.function_ids) & unfinished_behavior),
                "review_state": state,
                "initial_status": followup.get("initial_verdict", ""),
                "name": block.name,
                "purpose": block.purpose,
                "status": status,
                "majority_confirmed": majority,
                "function_coverage": coverage,
                "execution_incomplete": incomplete,
                "member_count": len(block.function_ids),
                "members": [
                    (functions_by_id[function_id].name,
                     _boundary_under_review(functions_by_id[function_id]))
                    for function_id in block.function_ids
                    if function_id in functions_by_id
                ],
                "locations": gap_locations or _display_locations(
                    list(mapping.entry_points) if mapping else [],
                    list(mapping.code_locations) if mapping else [],
                ),
                "evidence_locations": gap_locations or list(dict.fromkeys(
                    _display_path(value) for value in
                    [*mapping.code_locations, *mapping.entry_points, *gap_locations] if value
                )) if mapping else [],
                "missing_stages": list(mapping.missing_stages) if mapping and not incomplete else [],
                # The commitments and their judgments stay beside the block's
                # total: a dropped status is read from them, never re-argued.
                "commitments": _commitment_rows(result, block, mapping),
                "subject_type": "paper_block",
                "confirmed_core_gaps": core_gaps,
                # A gap the review claimed but whose evidence did not meet the
                # contract is withheld from the published list. Withholding it
                # from the page as well was the wrong reading: the model asserted
                # the capability is missing, so the reader is told it was claimed
                # and why it was not accepted, instead of nothing being said.
                "withheld_gaps": [
                    {
                        "gap": check.get("gap") or check.get("capability_loss") or "",
                        "reason": check.get("validation_reason") or "",
                    }
                    for check in (mapping.core_gap_checks if mapping else [])
                    if isinstance(check, dict) and check.get("validation_status") == "rejected"
                    and (check.get("gap") or check.get("capability_loss"))
                ],
                "unconfirmed_details": list(mapping.unconfirmed_details) if mapping else [],
                "block_unresolved": list(mapping.unresolved) if mapping else [],
                "rationale": mapping.rationale if mapping else "",
                "model_status": mapping.model_status if mapping and not incomplete else "",
                "validation_notes": list(mapping.validation_notes) if mapping else [],
                "reference_repair": mapping.reference_repair if mapping else {},
                "execution_status": mapping.execution_status if mapping else "not_scheduled",
                "has_reviewed_source": _has_reviewed_source(
                    result, "paper_block", block.block_id, mapping.evidence_ids,
                    [*mapping.entry_points, *mapping.code_locations],
                ) if mapping else False,
            })
    for function in result.paper_system.functions:
        if result.blocks and function.function_id not in result.standalone_function_ids:
            continue
        if system_fidelity.behavior_review_scope(function)[0] == "excluded":
            continue
        mapping = function_mappings.get(function.function_id)
        items.append({
            "semantic_status": mapping.semantic_status if mapping else "not_reviewed",
            "behavior_details": behavior_details([function.function_id]),
            "behavior_incomplete": function.function_id in unfinished_behavior,
            "name": function.name,
            "purpose": function.purpose,
            "status": mapping.status if mapping else "insufficient_evidence",
            "member_count": 0,
            "members": [],
            "locations": _display_locations(
                [],
                [
                    f"{components_by_id[cid].path}:{components_by_id[cid].symbol}"
                    for cid in (mapping.component_ids if mapping else [])
                    if cid in components_by_id
                ],
            ),
            "missing_stages": list(mapping.missing_behaviors) if mapping else [],
            "subject_type": "paper_function",
            "unconfirmed_details": [],
            "rationale": mapping.rationale if mapping else "",
            "execution_status": mapping.execution_status if mapping else "not_scheduled",
            "boundary_review": _boundary_under_review(function),
            "has_reviewed_source": _has_reviewed_source(
                result, "paper_function", function.function_id, mapping.evidence_ids,
                [f"{components_by_id[cid].path}:{components_by_id[cid].symbol}"
                 for cid in mapping.component_ids if cid in components_by_id],
            ) if mapping else False,
        })
    return items


def _subject_line(result: system_fidelity.SystemFidelityResult) -> str:
    parts = [
        f"Assessment case: `{case_label(result.paper_system.paper_locator, result.repository.root)}`"
    ]
    if result.paper_system.paper_locator:
        parts.append(f"Paper `{_display_path(result.paper_system.paper_locator)}`")
    if result.repository.root:
        parts.append(f"Repository `{_display_path(result.repository.root)}`")
    if result.repository.repository_hash:
        parts.append(f"Repository fingerprint `{result.repository.repository_hash[:16]}...`")
    return "，".join(parts) + "。"


def _implementation_sentence(item: dict[str, Any]) -> str:
    """The status sentence, which has to fit the item's own data.

    A block can keep a verified entry point while its citations fail the
    evidence check; saying no entry point can be pointed to beside a listed
    entry point contradicts the report itself.
    """
    if item["status"] == "insufficient_evidence" and item["locations"]:
        return "An entry point or code location was identified, but cited evidence does not support the conclusion; review again with additional evidence."
    return _IMPLEMENTATION_SENTENCES.get(item["status"], "")


def _trim_excluded_sections(caveat: str, shown: int = 5, limit: int = 200) -> str:
    """Keep the exclusion list short; a paper can leave out twenty-odd sections."""
    prefix, separator, rest = caveat.partition("：")
    entries = [item for item in rest.split("，") if item]
    if not separator or (len(entries) <= shown and len(caveat) <= limit):
        return caveat
    return f"{prefix}: {', '.join(entries[:shown])}, among {len(entries)} sections"


def _scope_note_lines(result: system_fidelity.SystemFidelityResult) -> list[str]:
    """The boundary statement, the paper-side exclusions, and the run's notes."""
    rows = [
        "> Note: this assessment statically reads the repository and does not execute its programs. "
        "Presence checks locate executable implementations; behavioral consistency is reviewed separately against applicable requirements and source evidence. Unreviewed details and runtime results are not guaranteed.",
    ]
    excluded = [
        caveat for caveat in result.paper_system.caveats
        if caveat.startswith(_EXCLUDED_SECTIONS_PREFIX)
    ]
    notes = [cleaned for note in result.scope_notes
             if note and "run_metadata" not in note
             for cleaned in [_conclusion_text({"rationale": note})] if cleaned]
    if excluded or notes:
        rows.append(">")
        rows.extend(f"> - {_trim_excluded_sections(item)}" for item in [*excluded, *notes])
    rows.append("")
    return rows


def _confirmed_conflicts(item: dict[str, Any]) -> list[dict[str, Any]]:
    return [entry for entry in item.get("behavior_details", [])
            if system_fidelity.aggregate_semantic_status(
                [entry["requirement"]], [entry["check"]]) == "inconsistent"]


def _publish_presence(item: dict[str, Any]) -> bool:
    return (item["status"] in _CONSISTENCY_LABELS
            and item["status"] != "insufficient_evidence"
            and (item.get("majority_confirmed") or (item.get("execution_status") == "completed"
                 and item.get("review_state") != "incomplete"))
            and not item.get("boundary_review"))


def _conclusion_text(item: dict[str, Any]) -> str:
    # This is presentation filtering only. Never use prose to derive a status.
    # Keep uncertainty and raw diagnostics in the structured result.
    text = item.get("rationale", "")
    for detail in item.get("unconfirmed_details", []):
        text = text.replace(detail, "")
    sentences = re.split(r"(?<=[。！？；;])|[\n\r]+", text)
    pending = re.compile(r"\u5f85\u6838|\u5f85\u786e|\u5f85\u590d\u6838|\u672a\u6838\u5b9e|\u672a\u786e\u8ba4|\u5c1a\u672a\u786e\u8ba4|\u65e0\u6cd5\u786e\u8ba4|\u672a\u80fd\u786e\u8ba4|"
                         r"\u8bc1\u636e\u4e0d\u8db3|\u65e0\u6cd5\u5224\u65ad|\u65e0\u6cd5\u9a8c\u8bc1|\u672a\u9a8c\u8bc1|\u7f3a\u5c11\u8bc1\u636e|\u8865\u8bc1|"
                         r"insufficient_evidence|not_reviewed", re.IGNORECASE)
    return "".join(sentence.rstrip() for sentence in sentences
                   if sentence.strip() and not pending.search(sentence)).strip()


def _recorded_differences(item: dict[str, Any]) -> list[str]:
    """Retain legacy detail observations for their own report section only.

    Prose matching never admits a main capability gap or changes a verdict.
    """
    if not _publish_presence(item) or not item["locations"]:
        return []
    findings = []
    for text in [item.get("rationale", ""), *item.get("unconfirmed_details", [])]:
        for clause in re.split(r"(?<=[。！？；;])|[\n\r]+", text):
            cleaned = _conclusion_text({"rationale": clause})
            if (not cleaned or re.search(r"\u662f\u5426|\u53ef\u80fd|\u7591\u4f3c|\u4e0d\u786e\u5b9a|\u9700.{0,4}(?:\u6838|\u786e\u8ba4)|[?？]", cleaned)
                    or not re.search(r"\u8bba\u6587|\u7eb8\u9762|paper", cleaned, re.I)
                    or not re.search(r"\u4ee3\u7801|\u5b9e\u73b0|code|implementation", cleaned, re.I)
                    or not re.search(r"\u4e0d\u4e00\u81f4|\u4e0d\u540c|\u4e0d\u76f8\u7b26|\u4e0d\u7b26|\u4f4e\u4e8e|\u9ad8\u4e8e|\u800c\u975e|instead of|differs? from", cleaned, re.I)
                    or re.search(r"(?:\u6ca1\u6709|\u672a\u53d1\u73b0|\u4e0d\u5b58\u5728|\u5e76\u65e0)[^。！？；;]*(?:\u4e0d\u4e00\u81f4|\u4e0d\u540c|\u5dee\u5f02)", cleaned)):
                continue
            if cleaned not in findings:
                findings.append(cleaned)
    return findings


def _reported_gaps(item: dict[str, Any]) -> list[str]:
    """Use the same gap admission in module analysis and the difference list."""
    if item.get("subject_type") == "paper_block":
        return [check["gap"] for check in item.get("confirmed_core_gaps", [])]
    if not _publish_presence(item):
        return []
    if item["status"] in {"not_found", "not_found_in_scope"} and (
            not item.get("has_reviewed_source") or not _conclusion_text(item)):
        return []
    return [cleaned for stage in item["missing_stages"]
            for cleaned in [_conclusion_text({"rationale": stage})] if cleaned]


def _correspondence_lines(item: dict[str, Any]) -> list[str]:
    if _confirmed_conflicts(item):
        label = "Behavioral conflict"
    elif _publish_presence(item):
        label = _consistency_label(item["status"])
    else:
        label = _consistency_label("review_incomplete") if item["status"] == "review_incomplete" else "Unconfirmed"
    content = ["Paper description:", _one_line(item["purpose"] or item["name"]),
               "        │", "        ▼", "Code implementation:",
               *(_one_line(value) for value in item["locations"] or ["No code location identified"]),
               "        │", f"        └── {label}"]
    # A source name containing Markdown fences must not break the text diagram.
    fence = "`" * max(3, 1 + max((len(m.group()) for line in content
                                  for m in re.finditer(r"`+", line)), default=0))
    return [fence + "text", *content, fence, ""]


def _render_commitment_rows(item: dict[str, Any]) -> list[str]:
    if not item.get("commitments"):
        return []
    function_units = any(commitment.get("function_id") for commitment in item["commitments"])
    rows = (["**Function-level verification:**", "",
             "| Function | Definition location | Direct call/registration location | Judgment | Unconfirmed, missing, or disconnected items |",
             "|---|---|---|---|---|"] if function_units
            else ["**Main commitment verification:**", "",
                  "| Paper commitment | Judgment | Unresolved link or capability loss |", "|---|---|---|"])
    for commitment in item["commitments"]:
        detail = (commitment["gap_impact"] if commitment["status"] in {"partially_implemented", "not_found"}
                  else commitment["unresolved"] if commitment["status"] != "implemented" else "—")
        label = "Defined but disconnected" if commitment.get("not_connected") else _consistency_label(commitment["status"])
        if function_units:
            locations = "；".join(commitment.get("function_locations", [])) or "—"
            calls = "；".join(commitment.get("call_locations", [])) or "—"
            rows.append(f"| {_md(commitment['statement'])} | {_md(locations)} | {_md(calls)} | {label} | {_md(detail or '—')} |")
        else:
            rows.append(f"| {_md(commitment['statement'])} | {label} | {_md(detail or '—')} |")
    return [*rows, ""]


def _function_count_lines(item: dict[str, Any]) -> list[str]:
    units = [row for row in item.get("commitments", []) if row.get("function_id")]
    if not units:
        return []
    found = sum(row["status"] == "implemented" for row in units)
    missing = sum(row["status"] in {"not_found", "not_found_in_scope"} for row in units)
    disconnected = sum(bool(row.get("not_connected")) for row in units)
    partial = sum(row["status"] == "partially_implemented" and not row.get("not_connected") for row in units)
    unknown = len(units) - found - missing - disconnected - partial
    detail = f"Found: {found}; not found: {missing}; defined but disconnected: {disconnected}; unconfirmed: {unknown}"
    if partial:
        detail += f"; partially found: {partial}"
    lines = ["**Function-level summary:** " + detail + ".", ""]
    coverage = item.get("function_coverage", {})
    if coverage:
        outcome = "meets the Found threshold" if coverage["majority_confirmed"] else "does not yet meet the Found threshold"
        lines.extend([f"**Block coverage:** {coverage['found']}/{coverage['total']} functions have definition and invocation/registration evidence; "
                      f"more than half must be confirmed. This block {outcome}. Unconfirmed items and gaps remain in function-level records.", ""])
    return lines


def _render_independent_gaps(item: dict[str, Any]) -> list[str]:
    """Show completed claim findings without publishing a parent verdict."""
    checks = item.get("confirmed_core_gaps", [])
    if not checks:
        return []
    rows = ["**Confirmed commitment gaps:**", ""]
    rows.extend(f"- {_md(check['gap'])}：{_md(check['capability_loss'])}" for check in checks)
    locations = list(dict.fromkeys(location for check in checks for location in check["code_locations"]))
    if locations:
        rows.extend(["", "**Code evidence for gaps:** " + "; ".join(f"`{_md(value)}`" for value in locations)])
    return [*rows, ""]


def _render_report_item(index: int, item: dict[str, Any]) -> list[str]:
    rows = [f"### {index}. {_md(item['name'])}", "",
            "**Paper requirement:** " + _md(item["purpose"] or item["name"]), ""]
    execution = item.get("execution_status", "not_scheduled")
    execution_label = {"completed": "Completed", "failed": "Failed", "budget_limited": "Budget limited",
                       "pending": "Pending", "in_progress": "In progress", "not_scheduled": "Not executed"}.get(execution, "Unknown")
    if item.get("execution_incomplete") and execution == "completed":
        execution_label = "Initial review completed; required follow-up incomplete"
    rows.extend(["**Execution status:** " + execution_label + ".", ""])
    rows.extend(_function_count_lines(item))
    if item["status"] == "review_incomplete":
        note = ("Block review is incomplete; completed commitment judgments remain below, with other commitments shown under their own statuses."
                if item.get("commitments") else INCOMPLETE_REVIEW_NOTE)
        rows.extend(["**Review status:** " + note, ""])
        rows.extend(_render_independent_gaps(item))
        rows.extend(_render_commitment_rows(item))
        return rows
    if _publish_presence(item):
        rows.extend(["**Implementation judgment:** " + _implementation_sentence(item), ""])
        if item["locations"]:
            rows.extend(["**Implementation locations:**", ""])
            rows.extend(f"- `{_md(value)}`" for value in item["locations"][:4])
            rows.append("")
        rationale = _conclusion_text(item)
        if rationale:
            rows.extend(["**Rationale:** " + _md(rationale), ""])
        differences = _recorded_differences(item)
        if differences:
            rows.extend(["**Detailed observations (not counted as main gaps):**", ""])
            rows.extend(f"- {_md(detail)}" for detail in differences)
            rows.append("")
        gaps = _reported_gaps(item)
        if gaps:
            label = ("Function-level gaps (block meets the majority threshold)" if item.get("majority_confirmed") else
                     "Implementation gaps within the reviewed scope" if item["status"] in {"not_found", "not_found_in_scope"}
                     else "Confirmed implementation gaps")
            rows.extend([f"**{label}：**", ""])
            rows.extend(f"- {_md(stage)}" for stage in gaps)
            rows.append("")
        rows.extend([f"**Function presence: {_consistency_label(item['status'])}.**", ""])
        details = item.get("behavior_details", [])
        if (details and system_fidelity.aggregate_semantic_status(
                [entry["requirement"] for entry in details], [entry["check"] for entry in details]) == "consistent"
                and not item.get("behavior_incomplete")):
            rows.extend(["**Behavioral consistency: Consistent.**", ""])
    elif item.get("commitments"):
        rows.extend(["**Block verification status: Unconfirmed.**", ""])
        rows.extend(_render_independent_gaps(item))
        if item.get("block_unresolved"):
            rows.extend(["**Unresolved links:**", ""])
            rows.extend(f"- {_md(question)}" for question in item["block_unresolved"])
            rows.append("")
    rows.extend(_render_commitment_rows(item))
    return rows


def _render_behavior_conflicts(item: dict[str, Any]) -> list[str]:
    rows = []
    for entry in _confirmed_conflicts(item):
        requirement, check = entry["requirement"], entry["check"]
        rows.extend([f"**Conflict:** {_md(requirement.expected_behavior)} (`{_md(requirement.requirement_ref)}`)", "",
                     f"Observed behavior: {_md(check.observed_behavior)}", ""])
        if check.reason:
            rows.extend(["Rationale: " + _md(check.reason), ""])
        if check.counterexample:
            rows.extend(["Counterexample: " + _md(check.counterexample), ""])
        if check.code_references:
            rows.extend(["Code evidence: " + "; ".join(
                f"`{_md(ref.locator)}`" for ref in check.code_references), ""])
        if check.paper_evidence_ids:
            rows.extend(["Paper evidence: " + ", ".join(
                f"`{_md(ref)}`" for ref in check.paper_evidence_ids), ""])
    return rows


def render_system_fidelity_report(result: system_fidelity.SystemFidelityResult) -> str:
    """Show every paper module, publishing only grounded implementation conclusions."""
    if "fidelity_scoring" in result.run_metadata and result.blocks:
        from fidelity_eva.system_report_v5 import render_v5_report
        return render_v5_report(result)
    functions = {item.function_id: item for item in result.paper_system.functions}
    components = {item.component_id: item for item in result.repository.components}
    mappings = {item.function_id: item for item in result.function_mappings}
    all_items = _report_items(result, functions, components, mappings)
    items = [item for item in all_items if _publish_presence(item) or _confirmed_conflicts(item)
             or item.get("confirmed_core_gaps")]
    presence = [item for item in items if _publish_presence(item)]
    # Unpublished items must never inflate the overall coverage verdict.
    counts = Counter(item["status"] for item in presence)
    explicit_gaps = sum(1 for item in items if item.get("confirmed_core_gaps"))
    verdict = _overall_verdict(counts, len(all_items), explicit_gaps=explicit_gaps)
    lines = ["# Paper Capability Implementation Report", "", _subject_line(result), "",
             "This report lists all blocks extracted in this run and the conclusions supported by available evidence. "
             "Found means a corresponding function exists with invocation or execution-registration evidence; behavioral consistency is assessed separately. "
             "A dash indicates no publishable implementation judgment, not missing functionality or passed verification. "
             "Code locations in the correspondence diagram come from review records; when labeled Unconfirmed, they are candidates only. "
             "See `system_fidelity.json` for the complete record.", "",
             "## 1. Verification Conclusions", ""]
    lines.extend(_scope_note_lines(result))
    if all_items:
        lines.extend([f"This run lists **{len(all_items)} capability blocks**.", ""])
    capabilities = execution_summary(result)["major_capability_summary"]
    if capabilities["has_confirmed_major_gap"]:
        names = "、".join(dict.fromkeys(gap["name"] for gap in capabilities["gaps"]))
        lines.extend(["**Main capability review: confirmed critical capability gaps.**", "",
                      f"Affected capabilities: {_md(names)}. See Section 5 for losses and code evidence; module-count coverage does not offset these gaps.", ""])
    elif capabilities["status"] == "insufficient_evidence":
        lines.extend(["**Main capability review: some capabilities remain unconfirmed.**", ""])
    elif capabilities["status"] == "no_confirmed_major_gap":
        lines.extend(["No main capability gap was confirmed within this run's reviewed scope.", ""])
    if presence:
        lines.extend([f"Established {len(presence)} presence judgments; **overall capability coverage: {verdict}.**", ""])
    unfinished_items = [item for item in all_items if item["status"] == "review_incomplete" or item.get("execution_incomplete")]
    if unfinished_items:
        lines.extend([f"Block-level review remains incomplete for {len(unfinished_items)} additional blocks; "
                      "completed commitment judgments remain in item-level records. "
                      "Execution failures count as neither missing functionality nor coverage judgments.", ""])
    flow_conflicts = [mapping for mapping in result.flow_mappings
                     if mapping.execution_status == "completed" and mapping.status == "inconsistent"
                     and flow_scope_for_mapping(result, mapping) == "in_scope"]
    if flow_conflicts or any(_confirmed_conflicts(item) for item in items):
        lines.extend(["**Overall behavioral consistency: behavioral conflicts found.**", ""])
    if any(_recorded_differences(item) for item in items):
        lines.extend(["Recorded detailed differences appear in Section 6 and are not counted as main capability gaps.", ""])
    positive_rows = [commitment for item in all_items for commitment in item.get("commitments", [])
                     if commitment["status"] == "implemented"]
    positive_commitments = len(positive_rows)
    if positive_commitments:
        if all(commitment.get("function_id") for commitment in positive_rows):
            lines.extend([f"Found **{positive_commitments} functions**; see Section 3 for judgments and unresolved items.", ""])
        else:
            lines.extend([f"Confirmed **{positive_commitments} main commitments**; see Section 3 for judgments and unresolved links.", ""])
    if not items and not flow_conflicts and not positive_commitments:
        lines.extend(["No publishable verification judgment was established in this run.", ""])
    focused = result.run_metadata.get("experiment_scope", {}).get("paper_function_names")
    if focused:
        lines.extend(["This run covers only the preregistered capability scope, not acceptance of the entire paper.", ""])
    if result.run_metadata.get("sampling_kind") == "fixed_paper_ir_code_review":
        lines.extend(["This run reused previous paper extraction and rereviewed only the code.", ""])
    from fidelity_eva.semantic_audit import audit_summary
    audit = audit_summary(result)
    if audit["reviewed_targets"]:
        lines.extend([f"Independent semantic review covered {audit['reviewed_targets']} targets: rejected={audit['target_statuses'].get('rejected', 0)}, "
                      f"disputed={audit['target_statuses'].get('disputed', 0)}.", ""])
    if all_items:
        lines.extend(["## 2. Capability-Implementation Correspondence", "",
                      "| Main paper capability | Code implementation | Location | Judgment |",
                      "|---|---|---|---|"])
        for item in all_items:
            published = _publish_presence(item)
            conflicts = _confirmed_conflicts(item)
            unfinished = item["status"] == "review_incomplete"
            implementation = (_implementation_sentence(item) if published else
                              "Review incomplete; no conclusion yet" if unfinished else
                              "Confirmed behavioral conflict; see evidence below." if conflicts else
                              "Some commitment judgments are available; see item-level verification." if item.get("commitments") else "—")
            label = (_consistency_label(item['status']) if published else
                     _consistency_label("review_incomplete") if unfinished else
                     "Behavioral conflict" if conflicts else "Unconfirmed" if item.get("commitments") else "—")
            locations = _location_cell(item['locations'], 2) if published else "—"
            if published and conflicts:
                label += "; behavioral conflict"
            lines.append(f"| {_md(item['name'])} | {implementation} | {locations} | **{label}** |")
        lines.extend(["", "## 3. Capability Block Analysis", ""])
        for index, item in enumerate(all_items, 1):
            lines.extend(_render_report_item(index, item))
    lines.extend(["## 4. Overall Method-Implementation Correspondence", ""])
    if all_items:
        for item in all_items:
            lines.extend(_correspondence_lines(item))
    else:
        lines.extend(["This run did not establish a conclusion sufficient to summarize overall correspondence.", ""])

    lines.extend(["## 5. Main Inconsistencies", ""])
    difference_count = 0
    for item in items:
        conflicts = _confirmed_conflicts(item)
        gaps = _reported_gaps(item)
        # A search miss alone cannot establish an implementation difference.
        structural = (bool(item["locations"]) and (bool(item.get("confirmed_core_gaps"))
                      or (_publish_presence(item)
                          and ((item["status"] in {"partially_implemented", "not_found", "not_found_in_scope"} and bool(gaps))
                               or (item["status"] == "placeholder" and bool(_conclusion_text(item)))))))
        if not conflicts and not structural:
            continue
        difference_count += 1
        lines.extend([f"### {difference_count}. {_md(item['name'])}", ""])
        if structural:
            lines.extend(["**Paper requirement:** " + _md(item["purpose"] or item["name"]), "",
                          *(["The block meets the majority confirmation threshold; specific gaps in the remaining functions are retained below.", ""]
                            if item.get("majority_confirmed") else []),
                          "**Implementation differences:** " + _md("; ".join(gaps) or _conclusion_text(item)), "",
                          "**Code locations:** " + "; ".join(f"`{_md(value)}`" for value in
                              item.get("evidence_locations") or item["locations"]), ""])
            losses = list(dict.fromkeys(check["capability_loss"] for check in item.get("confirmed_core_gaps", [])))
            if losses:
                lines.extend(["**Capability loss:** " + _md("; ".join(losses)), ""])
            rationale = (_conclusion_text({"rationale": "；".join(
                check["explanation"] for check in item.get("confirmed_core_gaps", []))}) or _conclusion_text(item))
            if structural and rationale:
                lines.extend(["**Rationale:** " + _md(rationale), ""])
            if structural and (item["status"] in {"not_found", "not_found_in_scope"}
                               or any(check.get("kind") == "absence" for check in item.get("confirmed_core_gaps", []))):
                lines.extend(["**Judgment scope:** reviewed source does not demonstrate these capabilities within the searched and submitted scope; "
                              "this does not establish their absence elsewhere in the repository or in external systems.", ""])
        lines.extend(_render_behavior_conflicts(item))
    if flow_conflicts:
        relations = {relation.relation_id: relation for relation in result.paper_system.relations}
        for mapping in flow_conflicts:
            relation = relations.get(mapping.relation_id)
            name = (functions[relation.source_function_id].name + " → " + functions[relation.target_function_id].name
                    if relation and relation.source_function_id in functions and relation.target_function_id in functions
                    else mapping.relation_id)
            difference_count += 1
            lines.extend([f"### {difference_count}. {_md(name)}", "",
                          _md(mapping.missing_link or mapping.rationale), ""])
    if not difference_count:
        lines.extend(["No main inconsistency was established in this result. This does not imply every implementation detail matches the paper.", ""])
    # The absent functions are listed inside this section, not in a section of
    # their own: a gap is a kind of inconsistency, and publishing the same gap
    # under two headings printed it twice and made the report longer than the
    # findings warranted.
    lines.extend(_explicitly_absent_lines(items))
    detail_items = [(item, _recorded_differences(item)) for item in items]
    detail_items = [(item, observations) for item, observations in detail_items if observations]
    # The heading is always rendered, even with nothing to list. Omitting it when
    # the section is empty made the report jump from 5 to 7, so a reader could
    # not tell whether section 6 had been suppressed or simply had no findings.
    lines.extend(["## 6. Detailed Differences", "",
                  "The following numerical, policy, or protocol differences were recorded during review and do not establish missing main capabilities.", ""])
    if detail_items:
        for item, observations in detail_items:
            lines.extend([f"### {_md(item['name'])}", ""])
            lines.extend(f"- {_md(observation)}" for observation in observations)
            lines.append("")
            lines.extend(["Code locations: " + "; ".join(f"`{_md(location)}`" for location in
                          item.get("evidence_locations") or item["locations"]), ""])
    else:
        lines.extend(["No numerical, policy, or protocol differences were recorded in this review.", ""])
    return "\n".join(lines)


def _explicitly_absent_lines(items: list[dict]) -> list[str]:
    """List what the review explicitly did not find, after the findings.

    A block whose functions are mostly confirmed is established, so its verdict
    no longer reports the gap. That must not hide the gap itself: whatever the
    review recorded as missing is listed here on its own, read from the
    commitment judgments that carry it, so a partially implemented capability
    stays visible on the page even when its block counts as found.
    """
    entries: list[tuple[dict, list[dict]]] = []
    for item in items:
        # Only absences are listed here. A behaviour difference or an ordinary
        # partial finding is already published in section 5 with its rationale
        # and code locations, and repeating it under this heading printed the
        # same gap twice and re-labelled a contradiction as a missing function.
        gaps = [check for check in (item.get("confirmed_core_gaps") or [])
                if check.get("kind") == "absence"
                or check.get("impact") == "function_missing"
                or check.get("impact") == "function_not_called"]
        for row in item.get("commitments") or []:
            if row.get("status") != "not_found" and not row.get("not_connected"):
                continue
            loss = row.get("gap_impact") or row.get("unresolved") or row.get("statement")
            gaps.append({
                "capability_loss": loss,
                "expected_behavior": row.get("statement"),
                "observed_behavior": row.get("unresolved") if row.get("gap_impact") else "",
                "not_connected": row.get("not_connected"),
            })
        withheld = [gap for gap in (item.get("withheld_gaps") or []) if gap.get("gap")]
        if gaps or withheld:
            entries.append((item, [*gaps, *({"capability_loss": gap["gap"],
                                             "withheld_reason": gap["reason"]}
                                            for gap in withheld)]))
    if not entries:
        return []
    lines = ["### 5.1 Functions Not Found or Disconnected", "",
             "The following functions were **not found within the searched and reviewed scope**, or were **confirmed disconnected from invocation**. "
             "Most other functions in their blocks were confirmed, so the blocks remain labeled Found. "
             "Individual gaps are listed separately to keep them visible.", ""]
    for index, (item, gaps) in enumerate(entries, 1):
        lines.extend([f"### 5.1.{index} {_md(item['name'])}", ""])
        for check in gaps:
            loss = _md(check.get("capability_loss") or check.get("gap") or "No implementation found for this function")
            lines.append(f"- **{loss}**")
            if check.get("withheld_reason"):
                lines.append(f"  - Evidence did not meet publication criteria; withheld from confirmed gaps. Reason: {_md(check['withheld_reason'])}")
            observed = check.get("observed_behavior")
            if observed:
                lines.append(f"  - Observed implementation: {_md(observed)}")
            expected = check.get("expected_behavior")
            if expected:
                lines.append(f"  - Paper requirement: {_md(expected)}")
        lines.append("")
        locations = item.get("evidence_locations") or item["locations"]
        if locations:
            lines.extend(["Reviewed code locations: " + "; ".join(f"`{_md(location)}`" for location in locations), ""])
    return lines


def _md(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")
