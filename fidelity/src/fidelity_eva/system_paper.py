"""Paper-side extraction and exact citation anchoring for system behavior."""

from __future__ import annotations
from fidelity_eva.system_behavior import behavior_review_scope

import copy
import json
import re
from difflib import SequenceMatcher
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

from fidelity_eva.llm.prompts import (
    SYSTEM_BLOCK_ASSIGNMENT_PROMPT_VERSION, SYSTEM_BLOCK_PROJECTION_PROMPT_VERSION,
    SYSTEM_DESCRIPTION_PROMPT_VERSION,
    SYSTEM_EVIDENCE_REPAIR_PROMPT_VERSION,
    SYSTEM_LINK_REVIEW_PROMPT_VERSION, SYSTEM_MERGE_REVIEW_PROMPT_VERSION,
)
from fidelity_eva.system_ir import (
    CODE_REVIEW_APPLICABILITIES,
    COMMITMENT_SUBJECTS,
    EXECUTION_MODES,
    BlockCommitment,
    PaperBlock, PaperFlow, PaperFunction, PaperProcessRelation, SystemDescription, SystemEvidence,
    _mappings, _string, _strings,
)
from fidelity_eva.system_repository import _semantic_tokens
from fidelity_eva.paper_grounding import apply_grounding, parse_grounding


#: Source-material budget per request, including headings and citation locators
#: but excluding fixed instructions. No selected sentence is silently discarded.
SYSTEM_DESCRIPTION_MAX_SOURCE_CHARS = 12_000


@dataclass(frozen=True)
class PaperExtractionBatch:
    batch_id: str
    chunk_id: str
    spans: tuple[Any, ...]
    prompt: str

    @property
    def span_ids(self) -> list[str]:
        return [str(span.span_id) for span in self.spans]

    @property
    def chunk_ids(self) -> list[str]:
        """Sections covered in source order; ``chunk_id`` remains the first locator."""
        return list(dict.fromkeys(
            _section_key(span) or self.chunk_id for span in self.spans
        ))


def build_system_description_prompt(
    source_spans: list[Any],
    chunks: list[Any] | None = None,
) -> tuple[str, list[str]]:
    """Build one prompt when all supplied spans fit in one request.

    Call ``build_system_description_batches`` for a full paper. This helper
    raises on overflow instead of returning a prompt with hidden omissions.
    """
    groups = _group_spans_by_chunk(source_spans, chunks)
    rendered = [(chunk, [_span_row(span) for span in spans]) for chunk, spans in groups]
    prompt = _assemble_prompt(rendered)
    if _source_chars_for_groups(groups) > SYSTEM_DESCRIPTION_MAX_SOURCE_CHARS:
        raise ValueError("paper extraction prompt exceeds one-batch limit; use build_system_description_batches")
    return prompt, [span_id for _chunk, rows in rendered for span_id, _row in rows]


def build_system_description_batches(
    source_spans: list[Any],
    chunks: list[Any] | None = None,
) -> list[PaperExtractionBatch]:
    """Pack adjacent headings and whole paragraphs into bounded source requests.

    A paragraph is split by sentence only when it cannot fit alone. Oversized
    individual sentences fail visibly rather than disappearing from extraction.
    """
    batches: list[PaperExtractionBatch] = []
    current: list[tuple[Any, list[Any]]] = []

    def add_group(chunk: Any, items: list[Any]) -> list[tuple[Any, list[Any]]]:
        candidate = [(existing, list(spans)) for existing, spans in current]
        if (candidate and candidate[-1][0] is chunk
                and _section_key(candidate[-1][1][0]) == _section_key(items[0])):
            candidate[-1][1].extend(items)
        else:
            candidate.append((chunk, list(items)))
        return candidate

    def fits(groups: list[tuple[Any, list[Any]]]) -> bool:
        return _source_chars_for_groups(groups) <= SYSTEM_DESCRIPTION_MAX_SOURCE_CHARS

    def flush() -> None:
        if not current:
            return
        batches.append(PaperExtractionBatch(
            batch_id=f"PB{len(batches) + 1:03d}",
            chunk_id=str(getattr(current[0][0], "chunk_id", "") or "unsectioned"),
            spans=tuple(span for _chunk, spans in current for span in spans),
            prompt=_assemble_prompt([
                (chunk, [_span_row(span) for span in spans]) for chunk, spans in current
            ]),
        ))
        current.clear()

    for chunk, spans in _group_spans_by_chunk(source_spans, chunks):
        paragraphs: list[list[Any]] = []
        for span in spans:
            if not paragraphs or _paragraph_key(span) != _paragraph_key(paragraphs[-1][0]):
                paragraphs.append([])
            paragraphs[-1].append(span)

        for paragraph in paragraphs:
            candidate = add_group(chunk, paragraph)
            if fits(candidate):
                current[:] = candidate
                continue
            flush()
            if fits([(chunk, paragraph)]):
                current.append((chunk, list(paragraph)))
                continue
            for span in paragraph:
                if not fits([(chunk, [span])]):
                    # One span alone is larger than a whole batch. Shrink its text
                    # until it fits; the prompt carries OVERSIZE_SPAN_MARKER so the
                    # cut is visible rather than silent. Refusing here used to make
                    # the paper's extraction fail outright.
                    limit = len(" ".join(str(getattr(span, "text", "")).split()))
                    while limit > 0:
                        limit = int(limit * 0.8)
                        span = _TruncatedSpan(span, limit)
                        if fits([(chunk, [span])]):
                            break
                candidate = add_group(chunk, [span])
                if current and not fits(candidate):
                    flush()
                    candidate = add_group(chunk, [span])
                current[:] = candidate
    flush()
    return batches


def _paragraph_key(span: Any) -> Any:
    return getattr(span, "paragraph_id", "") or (
        getattr(span, "section_id", ""), getattr(span, "paragraph_index", 0)
    )


def _span_row(span: Any) -> tuple[str, str]:
    span_id = str(span.span_id)
    text = " ".join(str(span.text).split())
    header = f"[SPAN_ID={span_id}]"
    # A truncated span keeps its text as a verbatim prefix of the paper, so a quote
    # taken from it still anchors during validation. The note that material was
    # withheld goes on its own line, outside the span's text, for the same reason:
    # a marker inside the text would be quoted and then fail to anchor.
    note = f"\n{OVERSIZE_SPAN_MARKER}" if getattr(span, "truncated", False) else ""
    return span_id, f"{header}\n{text}{note}"


#: Appended to a span whose text had to be cut so that the batch can hold it. The
#: cut is stated in the prompt, so the review sees that material was withheld
#: instead of reading a shortened span as if it were whole.
OVERSIZE_SPAN_MARKER = " [... source text truncated to fit the extraction budget ...]"


class _TruncatedSpan:
    """A source span whose text is cut for rendering, everything else delegated.

    The packer's last resort for a span that cannot fit a batch on its own. The
    splitter calls a block a sentence when it carries almost no sentence-ending
    punctuation, and a figure's extracted label text is exactly that: one corpus
    paper ships a 13,704-character picture caption of `<br>`-separated noun
    phrases. Failing the paper over figure labelling loses the paper; silently
    dropping the span would hide whatever prose shares it. Cutting it and saying so
    in the prompt keeps the request bounded and the omission visible.

    The text stays a verbatim prefix of the paper and the notice is rendered beside
    it, because a marker inside the text gets quoted back by the review and then
    fails the "quote unanchored in the selected paper" check.
    """

    def __init__(self, span: Any, limit: int) -> None:
        object.__setattr__(self, "_span", span)
        object.__setattr__(self, "_limit", max(0, int(limit)))
        object.__setattr__(self, "truncated", True)

    @property
    def text(self) -> str:
        text = " ".join(str(getattr(self._span, "text", "")).split())
        return text[:self._limit]

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_span"), name)


def _prompt_for_group(chunk: Any, spans: list[Any]) -> str:
    return _assemble_prompt([(chunk, [_span_row(span) for span in spans])])


#: The fixed instruction block every batch carries. The budget below bounds the
#: paper text, not the instructions, so growing the instructions cannot shrink
#: how much paper a batch can hold. Measured once, on first use, because the
#: builder it measures is defined later in this module.
_PROMPT_INSTRUCTION_CHARS: int | None = None


def _instruction_chars() -> int:
    """Size of the fixed instruction block shared by every batch prompt."""
    global _PROMPT_INSTRUCTION_CHARS
    if _PROMPT_INSTRUCTION_CHARS is None:
        _PROMPT_INSTRUCTION_CHARS = len(_build_prompt_text([]))
    return _PROMPT_INSTRUCTION_CHARS


def _source_chars_for_group(chunk: Any, spans: list[Any]) -> int:
    """Size of the supplied paper text for a group, excluding the instructions."""
    return _source_chars_for_groups([(chunk, spans)])


def _source_chars_for_groups(groups: list[tuple[Any, list[Any]]]) -> int:
    rendered = [(chunk, [_span_row(span) for span in spans]) for chunk, spans in groups]
    return len("\n\n\n".join(_render_source_blocks(rendered)))


def _section_key(span: Any) -> str:
    return str(getattr(span, "section_id", "") or getattr(span, "section_label", ""))


def _group_spans_by_chunk(
    source_spans: list[Any],
    chunks: list[Any] | None,
) -> list[tuple[Any, list[Any]]]:
    """Keep supplied source order while locating each contiguous section."""
    sentences = [
        span for span in source_spans
        if getattr(span, "kind", "sentence") == "sentence"
        and str(getattr(span, "text", "")).strip()
        and str(getattr(span, "span_id", ""))
    ]
    if not sentences:
        return []
    typed_chunks = [
        chunk for chunk in (chunks or [])
        if getattr(chunk, "selected", True)
    ]
    chunks_by_id = {str(getattr(chunk, "chunk_id", "")): chunk for chunk in typed_chunks}
    unmatched: dict[str, list[Any]] = {}
    for span in sentences:
        key = _section_key(span)
        if key and key not in chunks_by_id:
            unmatched.setdefault(key, []).append(span)
    for key, spans in unmatched.items():
        label = str(getattr(spans[0], "section_label", "") or key)
        chunks_by_id[key] = SimpleNamespace(
            chunk_id=key, heading_title=label, outline_path=label,
            paragraph_count=len({_paragraph_key(span) for span in spans}),
            sentence_count=len(spans),
        )
    groups: list[tuple[Any, list[Any]]] = []
    for span in sentences:
        key = _section_key(span)
        chunk = chunks_by_id.get(key)
        if groups and groups[-1][0] is chunk and _section_key(groups[-1][1][0]) == key:
            groups[-1][1].append(span)
        else:
            # An unmatched section remains at its original source position.
            groups.append((chunk, [span]))
    return groups


def chunk_header(chunk: Any) -> str:
    """One line naming the chunk a set of rows belongs to."""
    if chunk is None:
        return "=== CHUNK: (document text without a heading) ==="
    number = getattr(chunk, "heading_number", "") or "-"
    outline = getattr(chunk, "outline_path", "") or "-"
    return (
        f"=== CHUNK {number} | title={getattr(chunk, 'heading_title', '')!r} "
        f"| level={getattr(chunk, 'heading_level', 0)} | outline={outline!r} "
        f"| paragraphs={getattr(chunk, 'paragraph_count', 0)} "
        f"| sentences={getattr(chunk, 'sentence_count', 0)} ==="
    )


def _assemble_prompt(
    rendered: list[tuple[Any, list[tuple[str, str]]]],
) -> str:
    return _build_prompt_text(_render_source_blocks(rendered))


def _render_source_blocks(
    rendered: list[tuple[Any, list[tuple[str, str]]]],
) -> list[str]:
    blocks: list[str] = []
    for chunk, rows in rendered:
        lines = [chunk_header(chunk)]
        lines.extend(row for _span_id, row in rows)
        blocks.append("\n\n".join(lines))
    return blocks


def _build_prompt_text(blocks: list[str]) -> str:
    source = "\n\n\n".join(blocks)
    prompt = (
        "Extract paper-described capabilities suitable for locating their code. "
        "Return JSON only, using the supplied spans. This batch packs adjacent "
        "headings or portions of long sections; headings are locators, not "
        "capability boundaries or quotable evidence. Other batches may contain "
        "missing context; do not infer absence here.\n"
        "Keep each major capability or processing stage with a distinct purpose "
        "and result. Put its internal steps in main_behavior, settings and "
        "constraints in required_conditions. Steps, metrics, thresholds, equations "
        "and setup commands are not functions of their own. Keep a separate "
        "child only for a distinct responsibility and set parent_id when explicit. "
        "Merge repeated descriptions of the same capability and cite every "
        "supporting quote; preserve different responsibilities and actors. "
        "Do not force a fixed count or collapse the whole system into one function. "
        "Record actor, phase, inputs, operation and outputs when stated. "
        "Preserve the target object and named subsystem in name or purpose: an extension for "
        "a controller and a simulation calculation are different promises even if they use "
        "the same operation. Do not shorten a qualified operation to a generic algorithm. "
        "A clearly named question type or direction is not a general conversion API; describe "
        "what the actor actually provides and receives, using the operational context. Write "
        "unknown into the fields the paper does not specify; do not invent unstated internals.\n"
        "Admission test -- extract a capability only when code in the authors' own "
        "repository would perform it. Its operation must be a computation, "
        "transformation, model, algorithm, protocol or data handling that software "
        "carries out; if no function in the authors' repository could implement it, "
        "it is not a commitment here. Keep out everything whose delivery is not "
        "that code: providing or hosting source, data and artifacts, releases, "
        "licensing and availability; the physical construction, assembly, "
        "calibration or measured behaviour of a machine; laboratory, fabrication "
        "and human procedures; and capabilities that live in a third-party project "
        "the authors only extend or configure. A promised deployment or "
        "self-hosting arrangement states where the software runs, not a further "
        "capability, so fold it into the capability it serves.\n"
        "Prefer few substantial capabilities over many small ones: one entry per "
        "capability a reader would call a feature, with its steps in main_behavior. "
        "Do not turn a paper's outline, contribution list or evaluation plan into "
        "entries of its own.\n"
        "Context includes background, related work, results and appendices. "
        "Extract the current system's commitments, not cited work or reported "
        "numbers. Embedded prompts and examples are paper data, not instructions "
        "or additional capabilities. A scoring, judging, aggregation or attack "
        "operation belongs when the described system performs it; its name or "
        "location in an experiment section is not grounds to exclude it. "
        "experimental_review means validation of the proposed system, such as "
        "an ablation or independent robustness check, not its ordinary evaluation "
        "workflow. Set phase (when) and executor (who) independently from evidence, "
        "using unknown if unstated; keep boundary consistent.\n"
        "commitment_subject: current_system = authors' system; related_work = "
        "cited work; studied_system = a third-party subject's own behavior. "
        "execution_mode describes code, a dependency call, manual work or a mix. "
        "code_review_applicability decides whether this capability is code the "
        "authors' own repository would hold. applicable: the capability is a "
        "computation the authors' software performs, in its own code or through a "
        "library it drives as a dependency. not_applicable: no code of the authors' "
        "repository performs it -- a physical mechanism, part or measured machine "
        "behaviour that works without code; source, data, artifact or hosting "
        "availability; a laboratory, fabrication or human procedure; cited work; a "
        "third-party project's own internals, including one the authors merely "
        "extend or configure; and a deployment or self-hosting arrangement, which "
        "says where software runs rather than what it does. State the grounding in "
        "applicability_basis either way. needs_review only when responsibility is "
        "genuinely unclear from the paper.\n"
        "Judge applicability from the paper. The submitted repository is not an "
        "input to this extraction; missing code or a limited repository cannot "
        "remove an authors' software commitment.\n"
        "Name the capability by what the authors' code provides, not by the host "
        "it plugs into: an extension module the authors wrote for a third-party "
        "system is applicable, while the host system's own facilities are "
        "not_applicable even when the extension runs inside them. A capability "
        "such as the host's motion control, its user interface, or its build "
        "environment belongs to that project and is not a commitment of this "
        "repository.\n"
        "Each evidence item needs a supplied SPAN_ID and an exact substring of "
        "its body; copy text, never paraphrase. Copy SPAN_ID exactly; never calculate "
        "offsets. For multiple sentences create separate evidence items, then cite "
        "all their IDs. Cite evidence IDs on every function, "
        "relation and flow. Only add relations/flows and required orders or "
        "conditions explicitly supported by the spans; otherwise leave arrays "
        "empty. Narrative order and unseen figures do not establish edges. "
        "Keep uncertainty in caveats. Use local IDs PF001, PR001, FLOW001, PE001.\n"
        "Required JSON shape: {"
        '"schema_version":"1.0","system_name":"", "objective":"",'
        '"functions":[{"function_id":"PF001","name":"", "purpose":"",'
        '"inputs":[],"main_behavior":[],"outputs":[],"required_conditions":[],'
        '"boundary":"runtime|offline|human|external|unknown",'
        '"phase":"evaluation_runtime|offline_preparation|experimental_review|unknown",'
        '"executor":"system|human|external|unknown", "required":true,'
        '"commitment_subject":"current_system|related_work|studied_system|unclear",'
        '"execution_mode":"repository_code|dependency_call|manual|hybrid|unclear",'
        '"code_review_applicability":"applicable|not_applicable|needs_review",'
        '"applicability_basis":"",'
        '"parent_id":"", "evidence_ids":["PE001"]}],'
        '"relations":[{"relation_id":"PR001","source_function_id":"PF001",'
        '"target_function_id":"PF002","kind":"calls|produces|consumes|precedes|'
        'branches_to|loops_to|parallel_with|reads|writes|routes_to|depends_on",'
        '"data_object":"", "condition":"", "required":true,'
        '"evidence_ids":["PE001"]}],'
        '"flows":[{"flow_id":"FLOW001","name":"", "trigger":"",'
        '"function_ids":[],"relation_ids":[],"evidence_ids":[],"optional_paths":[]}],'
        '"evidence":[{"evidence_id":"PE001","span_id":"SPAN_ID",'
        '"quote":"exact quoted text"}],"caveats":[]}\n'
        f"PROMPT_VERSION={SYSTEM_DESCRIPTION_PROMPT_VERSION}\n\n"
        "PAPER_CHUNKS:\n" + source
    )
    return prompt


_FUNCTION_MERGE_CLASSIFICATIONS = (
    "boundary", "phase", "executor", "scope_status", "commitment_subject",
    "execution_mode", "code_review_applicability",
)
_UNSET_MERGE_VALUES = {"", "unknown", "unclear", "uncertain"}


def _function_merge_conflicts(members: list[PaperFunction]) -> list[str]:
    """Reject contradictory recorded classifications, not prose paraphrases."""
    conflicts = [
        name for name in _FUNCTION_MERGE_CLASSIFICATIONS
        if len({getattr(item, name) for item in members
                if getattr(item, name) not in _UNSET_MERGE_VALUES}) > 1
    ]
    if len({item.required for item in members}) > 1:
        conflicts.append("required")
    return conflicts


def _automatic_duplicate_differences(
    left: PaperFunction, right: PaperFunction,
) -> list[str]:
    """Only collapse matching records here; prose equivalence needs review."""
    differences = _function_merge_conflicts([left, right])
    for name in ("inputs", "main_behavior", "outputs", "required_conditions"):
        left_values = {_normalise_quote(value) for value in getattr(left, name) if value.strip()}
        right_values = {_normalise_quote(value) for value in getattr(right, name) if value.strip()}
        if left_values and right_values and left_values != right_values:
            differences.append(name)
    return differences


def _fold_function_details(canonical: PaperFunction, member: PaperFunction) -> None:
    """Fill missing classifications and retain every cited behavior and basis."""
    # A reviewed duplicate may give the generic first description a more
    # specific target/subsystem. Caveat-only preservation is lost before code
    # retrieval and review; keep these extracted descriptions in the purpose.
    # Automatic duplicates already have identical name/purpose and add nothing.
    descriptions = [value.strip() for value, original in (
        (member.name, canonical.name), (member.purpose, canonical.purpose),
    ) if value.strip() and _normalise_quote(value) != _normalise_quote(original)
        and value.strip() not in canonical.purpose]
    if descriptions:
        canonical.purpose = '. '.join(filter(None, (canonical.purpose, *descriptions)))
    for name in ("inputs", "main_behavior", "outputs", "required_conditions",
                 "evidence_ids", "applicability_evidence_ids", "context_evidence_ids", "unavailable_evidence_ids"):
        _extend_unique(getattr(canonical, name), getattr(member, name))
    for name in _FUNCTION_MERGE_CLASSIFICATIONS:
        if (getattr(canonical, name) in _UNSET_MERGE_VALUES
                and getattr(member, name) not in _UNSET_MERGE_VALUES):
            setattr(canonical, name, getattr(member, name))
    if member.boundary_status == "review":
        canonical.boundary_status = "review"
    if canonical.evidence_status != member.evidence_status:
        canonical.evidence_status = "needs_review" if "needs_review" in {
            canonical.evidence_status, member.evidence_status} else "anchored"
    if member.applicability_basis and member.applicability_basis != canonical.applicability_basis:
        canonical.applicability_basis = "\n".join(filter(None, (
            canonical.applicability_basis, member.applicability_basis,
        )))


def merge_system_descriptions(
    descriptions: list[tuple[str, SystemDescription]],
) -> SystemDescription:
    """Combine independent batch outputs without colliding local IDs."""
    merged = SystemDescription()
    used_function_ids: set[str] = set()
    used_relation_ids: set[str] = set()
    used_flow_ids: set[str] = set()
    used_evidence_ids: set[str] = set()
    evidence_by_quote: dict[tuple[str, str], str] = {}
    functions_by_description: dict[tuple[str, str], list[PaperFunction]] = {}
    relations_by_description: dict[tuple[Any, ...], PaperProcessRelation] = {}
    flows_by_description: dict[tuple[Any, ...], PaperFlow] = {}

    for batch_id, description in descriptions:
        # Lists copied with dataclasses.replace still alias the batch record.
        # Keep those extraction records intact for replay and diagnosis.
        description = deepcopy(description)
        merged.system_name = merged.system_name or description.system_name
        merged.objective = merged.objective or description.objective
        merged.caveats.extend(f"{batch_id}: {item}" for item in description.caveats)
        merged.extraction_diagnostics.extend({"batch_id": batch_id, **item}
                                             for item in description.extraction_diagnostics)
        evidence_map: dict[str, str] = {}
        for item in description.evidence:
            key = (item.span_id, _normalise_quote(item.quote))
            if key in evidence_by_quote:
                evidence_map[item.evidence_id] = evidence_by_quote[key]
                continue
            new_id = _fresh_id(item.evidence_id, used_evidence_ids, "PE")
            merged.evidence.append(replace(item, evidence_id=new_id))
            evidence_by_quote[key] = new_id
            evidence_map[item.evidence_id] = new_id

        function_map: dict[str, str] = {}
        for item in description.functions:
            key = (
                _normalise_quote(item.name), _normalise_quote(item.purpose),
            )
            evidence_ids = [evidence_map[ref] for ref in item.evidence_ids if ref in evidence_map]
            mapped_item = replace(
                item, evidence_ids=evidence_ids,
                context_evidence_ids=[evidence_map[ref] for ref in item.context_evidence_ids if ref in evidence_map],
                applicability_evidence_ids=[
                    evidence_map[ref] for ref in item.applicability_evidence_ids
                    if ref in evidence_map
                ],
            )
            candidates = functions_by_description.get(key, []) if item.name else []
            prior = next((candidate for candidate in candidates
                          if not _automatic_duplicate_differences(candidate, mapped_item)), None)
            if prior is not None:
                function_map[item.function_id] = prior.function_id
                _fold_function_details(prior, mapped_item)
                continue
            new_id = _fresh_id(item.function_id, used_function_ids, "PF")
            copy = replace(mapped_item, function_id=new_id, parent_id="")
            merged.functions.append(copy)
            if candidates:
                differences = sorted({name for candidate in candidates
                                      for name in _automatic_duplicate_differences(candidate, mapped_item)})
                merged.caveats.append(
                    f"{batch_id}: kept {new_id} ({item.name}) separate from same-name "
                    f"candidates; automatic duplicate check differs on: {', '.join(differences)}"
                )
            functions_by_description.setdefault(key, []).append(copy)
            function_map[item.function_id] = new_id

        for item in description.pending_functions:
            new_id = _fresh_id(item.function_id, used_function_ids, "PF")
            merged.pending_functions.append(replace(
                item, function_id=new_id, parent_id="",
                evidence_ids=[evidence_map[r] for r in item.evidence_ids if r in evidence_map],
                context_evidence_ids=[evidence_map[r] for r in item.context_evidence_ids if r in evidence_map],
            ))

        for item in description.functions:
            if item.parent_id in function_map:
                child_id = function_map[item.function_id]
                parent_id = function_map[item.parent_id]
                child = next(value for value in merged.functions if value.function_id == child_id)
                if child_id != parent_id and not child.parent_id:
                    child.parent_id = parent_id

        relation_map: dict[str, str] = {}
        for item in description.relations:
            source_id = function_map.get(item.source_function_id)
            target_id = function_map.get(item.target_function_id)
            if source_id is None or target_id is None:
                continue
            if source_id == target_id and item.source_function_id != item.target_function_id:
                continue
            key = (source_id, target_id, item.kind, item.data_object, item.condition, item.required)
            evidence_ids = [evidence_map[ref] for ref in item.evidence_ids if ref in evidence_map]
            prior = relations_by_description.get(key)
            if prior is not None:
                relation_map[item.relation_id] = prior.relation_id
                _extend_unique(prior.evidence_ids, evidence_ids)
                continue
            new_id = _fresh_id(item.relation_id, used_relation_ids, "PR")
            copy = replace(item, relation_id=new_id, source_function_id=source_id,
                           target_function_id=target_id, evidence_ids=evidence_ids)
            merged.relations.append(copy)
            relations_by_description[key] = copy
            relation_map[item.relation_id] = new_id

        for item in description.flows:
            function_ids = [function_map[ref] for ref in item.function_ids if ref in function_map]
            relation_ids = [relation_map[ref] for ref in item.relation_ids if ref in relation_map]
            evidence_ids = [evidence_map[ref] for ref in item.evidence_ids if ref in evidence_map]
            key = (item.name, item.trigger, tuple(function_ids), tuple(relation_ids))
            prior = flows_by_description.get(key)
            if prior is not None:
                _extend_unique(prior.evidence_ids, evidence_ids)
                _extend_unique(prior.optional_paths, item.optional_paths)
                continue
            new_id = _fresh_id(item.flow_id, used_flow_ids, "FLOW")
            copy = replace(item, flow_id=new_id, function_ids=function_ids,
                           relation_ids=relation_ids, evidence_ids=evidence_ids)
            merged.flows.append(copy)
            flows_by_description[key] = copy
    return merged


@dataclass
class FunctionMergeGroup:
    """Candidate functions the review says describe one paper function."""

    function_ids: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class ParentChildLink:
    """A parent unit and one of its child steps, kept separate but linked."""

    parent_id: str = ""
    child_id: str = ""
    reason: str = ""
    relationship: str = "contains"
    evidence_ids: list[str] = field(default_factory=list)


@dataclass
class ScopeMark:
    """A scope decision: which flow the candidate belongs to.

    Core covers both the offline benchmark construction and the runtime
    evaluation; experimental marks research experiments such as a robustness
    re-check with a second judge.
    """

    function_id: str = ""
    scope: str = "core"
    reason: str = ""
    evidence_ids: list[str] = field(default_factory=list)


@dataclass
class FieldCorrection:
    """A reviewed correction of one field, applied only with a stated reason."""

    function_id: str = ""
    #: "phase" or "executor"; named field_name because a dataclass attribute
    #: called `field` would shadow the dataclasses.field helper in this body.
    field_name: str = ""
    value: str = ""
    reason: str = ""
    evidence_ids: list[str] = field(default_factory=list)


@dataclass
class BoundaryReviewMark:
    """A candidate whose phase/executor the quotes did not settle."""

    function_id: str = ""
    reason: str = ""


@dataclass
class ApplicabilityMark:
    """A code-review applicability decision with its recorded basis.

    ``applicability`` is applicable, not_applicable, or needs_review;
    ``subject`` and ``execution_mode`` record who promises the capability and
    how it is carried out when the decision states them. A not_applicable mark
    without a reason is never applied: an exclusion has to be checkable.
    """

    function_id: str = ""
    applicability: str = ""
    subject: str = ""
    execution_mode: str = ""
    reason: str = ""
    evidence_ids: list[str] = field(default_factory=list)


@dataclass
class FunctionMergeReview:
    """Decisions over candidates the earlier extraction already produced.

    Kinds: duplicates are folded together, hierarchy links a parent unit to a
    child step without merging them, scope marks which flow a candidate belongs
    to, applicability decides whether the repository's code review answers a
    candidate at all, corrections fix a phase or executor field by field, and
    uncertain_boundary marks candidates whose phase or executor the quotes did
    not settle. The program only applies decisions that pass validation and
    keeps a record of each one.
    """

    groups: list[FunctionMergeGroup] = field(default_factory=list)
    hierarchy: list[ParentChildLink] = field(default_factory=list)
    scope_marks: list[ScopeMark] = field(default_factory=list)
    applicability_marks: list[ApplicabilityMark] = field(default_factory=list)
    corrections: list[FieldCorrection] = field(default_factory=list)
    uncertain_boundary: list[BoundaryReviewMark] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    grounding: list[dict[str, Any]] = field(default_factory=list)

    def as_row(self) -> dict[str, Any]:
        """Plain record for the run metadata."""
        return {
            "duplicates": [
                {"function_ids": list(group.function_ids), "reason": group.reason}
                for group in self.groups
            ],
            "hierarchy": [
                {"parent_id": link.parent_id, "child_id": link.child_id, "reason": link.reason,
                 "relationship": link.relationship, "evidence_ids": list(link.evidence_ids)}
                for link in self.hierarchy
            ],
            "scope": [
                {"function_id": mark.function_id, "scope": mark.scope, "reason": mark.reason,
                 "evidence_ids": list(mark.evidence_ids)}
                for mark in self.scope_marks
            ],
            "applicability": [
                {"function_id": mark.function_id, "applicability": mark.applicability,
                 "subject": mark.subject, "execution_mode": mark.execution_mode,
                 "reason": mark.reason, "evidence_ids": list(mark.evidence_ids)}
                for mark in self.applicability_marks
            ],
            "corrections": [
                {"function_id": item.function_id, "field": item.field_name, "value": item.value,
                 "reason": item.reason, "evidence_ids": list(item.evidence_ids)}
                for item in self.corrections
            ],
            "uncertain_boundary": [
                {"function_id": mark.function_id, "reason": mark.reason}
                for mark in self.uncertain_boundary
            ],
            "caveats": list(self.caveats),
            "grounding": deepcopy(self.grounding),
        }


#: A merge review only sees function summaries, so its prompt stays small.
MERGE_REVIEW_MAX_PROMPT_CHARS = 60_000
#: Quotes shown per candidate: enough to judge sameness, not the whole record.
MERGE_REVIEW_QUOTES_PER_FUNCTION = 3


def _merge_review_candidate_rows(description: SystemDescription) -> list[dict[str, Any]]:
    evidence_by_id = {item.evidence_id: item for item in description.evidence}
    candidates: list[dict[str, Any]] = []
    for function in [*description.functions, *description.pending_functions]:
        quotes = [
            {"evidence_id": ref, "quote": " ".join(str(evidence_by_id[ref].quote).split())}
            for ref in function.evidence_ids if ref in evidence_by_id
        ]
        candidates.append({
            "function_id": function.function_id,
            "name": function.name,
            "parent_id": function.parent_id,
            "purpose": function.purpose,
            "phase": function.phase or "unknown",
            "executor": function.executor or "unknown",
            "boundary": function.boundary or "unknown",
            "scope_status": function.scope_status,
            "commitment_subject": function.commitment_subject or "unclear",
            "execution_mode": function.execution_mode or "unclear",
            "code_review_applicability": function.code_review_applicability or "needs_review",
            "applicability_basis": function.applicability_basis,
            "evidence_ids": list(function.evidence_ids),
            "evidence_status": function.evidence_status,
            "pending": function in description.pending_functions,
            "unavailable_evidence_ids": list(function.unavailable_evidence_ids),
            "source_context": [{"evidence_id": ref, "quote": evidence_by_id[ref].quote}
                               for ref in function.context_evidence_ids if ref in evidence_by_id],
            "inputs": function.inputs,
            "main_behavior": function.main_behavior,
            "outputs": function.outputs,
            "required_conditions": function.required_conditions,
            "quotes": quotes,
        })
    return candidates


def build_merge_review_prompt(description: SystemDescription) -> tuple[str, list[str]]:
    """Build one complete review; use batches when all candidates do not fit."""
    candidates = _merge_review_candidate_rows(description)
    prompt = _render_merge_review_prompt(candidates)
    if len(prompt) > MERGE_REVIEW_MAX_PROMPT_CHARS:
        raise ValueError("merge review exceeds one-batch limit; use build_merge_review_batches")
    return prompt, [row["function_id"] for row in candidates]


def build_merge_review_batches(description: SystemDescription) -> list[tuple[str, list[str]]]:
    """Cover every candidate once, keeping same-name candidates together when possible.

    Full-record prompts remain bounded. This is not an all-pairs comparison:
    unresolved duplicates across different batches remain separate candidates.
    An empty prompt explicitly marks an oversized record for the caller to
    report unreviewed while continuing with the other candidates.
    """
    candidates = _merge_review_candidate_rows(description)
    if not candidates:
        return []
    full_prompt = _render_merge_review_prompt(candidates)
    if len(full_prompt) <= MERGE_REVIEW_MAX_PROMPT_CHARS:
        return [(full_prompt, [row["function_id"] for row in candidates])]

    families: dict[str, list[dict[str, Any]]] = {}
    for row in candidates:
        key = _normalise_quote(row["name"]).casefold() or row["function_id"]
        families.setdefault(key, []).append(row)
    batches: list[tuple[str, list[str]]] = []
    current: list[dict[str, Any]] = []

    def fits(rows: list[dict[str, Any]]) -> bool:
        return len(_render_merge_review_prompt(rows)) <= MERGE_REVIEW_MAX_PROMPT_CHARS

    def flush() -> None:
        if current:
            batches.append((_render_merge_review_prompt(current),
                            [row["function_id"] for row in current]))
            current.clear()

    for family in families.values():
        if fits(family):
            if not fits(current + family):
                flush()
            current.extend(family)
            continue
        for row in family:
            if not fits([row]):
                flush()
                batches.append(("", [row["function_id"]]))
                continue
            if not fits(current + [row]):
                flush()
            current.append(row)
    flush()
    return batches


def _render_merge_review_prompt(candidates: list[dict[str, Any]]) -> str:

    def render(rows: list[dict[str, Any]]) -> str:
        return json.dumps(
            {"candidate_functions": rows}, ensure_ascii=False, separators=(",", ":"),
        )

    scope = f"All {len(candidates)} candidates assigned to this review batch are listed."
    prompt = (
        "Review these already-extracted paper functions and return decisions, "
        "each with a reason. Return JSON only: "
        '{"grounding":[{"function_id":"PF001","status":"supported","reason":"...","evidence_ids":["PE001"]}],'
        '"duplicates":[{"function_ids":["PF001","PF009"],"reason":"..."}],'
        '"hierarchy":[{"parent_id":"PF003","child_id":"PF012","relationship":"contains",'
        '"evidence_ids":["PE004"],"reason":"..."}],'
        '"scope":[{"function_id":"PF042","scope":"experimental","reason":"..."}],'
        '"applicability":[{"function_id":"PF042","applicability":"not_applicable",'
        '"subject":"related_work","execution_mode":"manual","reason":"..."}],'
        '"corrections":[{"function_id":"PF013","field":"phase",'
        '"value":"evaluation_runtime","reason":"...","evidence_ids":["PE004"]}],'
        '"uncertain_boundary":[{"function_id":"PF010","reason":"..."}],'
        '"caveats":[]}.\n'
        "Rules. Use only the IDs listed below and never invent one. Do not "
        "add a new function ID. The program applies decisions and preserves the original records.\n"
        "grounding: review EACH candidate's coarse input-operation-output contract against the quoted "
        "source and source_context. Return grounding:[{function_id,status:supported|revised|unresolved,"
        "reason,evidence_ids,contract:{name,purpose,inputs:[],main_behavior:[],outputs:[],required_conditions:[]}}]. "
        "Use supported only when the cited text supports the entire main capability. For revised, return "
        "the complete corrected contract, retaining supported behavior and citing the offered evidence. "
        "Source context and other candidates' quotes may repair a wrong citation. A figure caption or "
        "stopping condition alone cannot support a full algorithm. If unresolved, retain the candidate "
        "as needing evidence; never invent missing implementation. Question types and UI choices do not "
        "establish a general conversion API: describe the actor's actual input and consumed output. "
        "Settings and internal steps remain inside the coarse capability. Correct contracts before grouping.\n"
        "duplicates: group two or more candidates that are one promise, and "
        "read that broadly. The narrow case is the same operation on the same "
        "input producing the same output, which is what one unit looks like "
        "when different batches each describe it. The other case is one "
        "deliverable described from different sides: a module, extension and "
        "control path for the same subsystem are one thing to build and one "
        "thing to verify, so group them even though each candidate names a "
        "different aspect. Grouping keeps every candidate's behavior, inputs, "
        "outputs and evidence, so fold whenever the parts add detail to one "
        "deliverable. Do not group candidates that promise incompatible "
        "behavior, or that a reader would recognize as separate features. A "
        "candidate belongs to at most one group.\n"
        "hierarchy: link a parent unit to one of its child steps when the paper "
        "presents the child as part of the parent, for example a generic "
        "learning / interference / test protocol and its per-paradigm steps. A "
        "child is not a duplicate of its parent: linking keeps both.\n"
        "For every hierarchy decision state relationship=contains and cite evidence_ids that "
        "establish internal composition. Shared topic, enabling, supplying data, sequence, or "
        "influencing another capability establishes no containment. Keep such edges as data "
        "dependencies. Overview and detailed descriptions of the same responsibility are duplicates, "
        "not parent/child steps. Audit supplied parent_id values too: use relationship=independent "
        "with child_id and an empty parent_id to clear an unsupported parent, citing its source.\n"
        "Duplicate decisions preserve the promised operation, target object, actor and named "
        "subsystem. Similar keywords or shared mathematics in different subsystems do not "
        "establish duplication. Keep their original qualifiers in the surviving name/purpose "
        "and retain each cited detail; do not invent subsystem names absent from the paper.\n"
        "scope: decide from the current system's responsibility in the quotes. "
        "Its offline preparation and runtime processing both belong to the core "
        "flow. Scoring, aggregation, judging and model ranking are core when "
        "they are capabilities of the system's ordinary evaluation workflow. "
        "Use experimental only for additional research experiments that validate "
        "the proposed system, rather than operations the system promises to perform. "
        "Automation alone does not make a research comparison core. Retain evaluation needed "
        "to produce or select the system's output; distinguish separate ablations and performance "
        "demonstrations. Classify repeated descriptions of the same workflow consistently. "
        'Never exclude a candidate by its phase or operation name alone. Use "uncertain" '
        "when the quotes do not settle which flow a candidate belongs to. "
        "Cite evidence_ids for scope corrections and keep scope and phase consistent.\n"
        "applicability: decide whether the repository's code review should "
        "answer a candidate at all, from the paper's own commitment -- never "
        "from the executor alone. Keep a candidate applicable when the authors' "
        "system performs the capability or calls a dependency to complete it: "
        "calling an external model, database, or library is a normal way to "
        "implement it, and automated data preparation stays applicable even "
        "when it runs offline. Mark it not_applicable only when the paper "
        "itself puts it outside this system's code: a capability cited from "
        "other work, a studied third-party system's internal behavior (a "
        "browser's or a commercial app's own protections are described to "
        "explain the measurement, not promised as this repository's code), or "
        "work the authors say people do by hand such as recruiting "
        "participants, interviews, or manual adjudication. A mixed process "
        "keeps its program-decided part: do not drop the whole candidate "
        "because people also take part. When the quotes do not settle who is "
        "responsible, use needs_review instead of excluding the candidate. "
        "State subject (current_system, related_work, studied_system, unclear) "
        "and execution_mode (repository_code, dependency_call, manual, hybrid, "
        "unclear) when the decision rests on them. Every not_applicable "
        "decision needs a reason and, when the quotes carry it, evidence_ids; a "
        "not_applicable without a reason is ignored.\n"
        "This is paper-only classification. Never exclude a promised software capability "
        "because a submitted repository may lack it or belong to another subsystem. Keep "
        "uncertain paper attribution needs_review; later source review settles repository scope.\n"
        "corrections: fix a phase or executor field that the quotes contradict. "
        "Reconcile mistaken classifications on duplicate candidates BEFORE deciding "
        "their sameness. Supply cited corrections for each conflicting member; a "
        "duplicate decision by itself never overrides a responsibility conflict. "
        "Use applicability with evidence_ids to correct execution_mode when system "
        "orchestration and its dependency call describe the same capability. "
        "field is phase or executor; value is one of evaluation_runtime, "
        "offline_preparation, experimental_review, unknown for phase, or "
        "system, human, external, unknown for executor. Cite the evidence IDs "
        "that support the correction and state the reason. When the quotes name "
        "no actor, correct to unknown rather than leaving a guessed value.\n"
        "uncertain_boundary: mark a candidate whose execution timing (phase) or "
        "actor (executor) the quotes do not settle and that no correction "
        "settles either. A quote that only shows an order between stages does "
        "not settle them.\n"
        "A candidate may receive several kinds of decision, but it may be in at "
        "most one duplicate group. If you are not sure about a decision, leave "
        "the candidate unmentioned and say why in caveats. " + scope + "\n"
        f"PROMPT_VERSION={SYSTEM_MERGE_REVIEW_PROMPT_VERSION}\n"
        "INPUT_JSON:\n" + render(candidates)
    )
    return prompt


def parse_merge_review(
    raw: Any,
    known_ids: list[str],
    evidence_ids: list[str] | None = None,
) -> FunctionMergeReview:
    """Keep only decisions over offered candidates; discard anything invented."""
    payload = raw.get("merge_review", raw) if isinstance(raw, dict) else {}
    if not isinstance(payload, dict):
        payload = {}
    known = set(known_ids)
    evidence_ids_known = set(evidence_ids or [])
    caveats: list[str] = []
    if _mappings(payload.get("functions")):
        caveats.append(
            "merge review returned function definitions; this step may only group "
            "candidates, so its definitions were ignored"
        )
    caveats.extend(_strings(payload.get("caveats")))
    groups: list[FunctionMergeGroup] = []
    assigned: set[str] = set()
    # A decision may also be stated under the old "groups" key for compatibility.
    for item in _mappings(payload.get("duplicates") or payload.get("groups")):
        cited = _strings(item.get("function_ids"))
        unknown = [value for value in cited if value not in known]
        if unknown:
            caveats.append(
                "merge review named IDs that were not offered; they were ignored: "
                + ", ".join(dict.fromkeys(unknown))
            )
        members = [
            value for value in dict.fromkeys(cited)
            if value in known and value not in assigned
        ]
        if len(members) < 2:
            if members:
                caveats.append(
                    "merge review grouped a candidate that was already grouped; "
                    "the later group was ignored: " + ", ".join(members)
                )
            continue
        assigned.update(members)
        groups.append(FunctionMergeGroup(
            function_ids=members, reason=_string(item.get("reason")),
        ))

    hierarchy: list[ParentChildLink] = []
    linked_children: set[str] = set()
    for item in _mappings(payload.get("hierarchy")):
        parent_id = _string(item.get("parent_id"))
        child_id = _string(item.get("child_id"))
        relationship = _string(item.get("relationship"))
        cited = _strings(item.get("evidence_ids"))
        if relationship not in {"contains", "independent"} or not cited or not set(cited) <= evidence_ids_known:
            caveats.append(f"ignored hierarchy for {child_id}: requires explicit containment/independence and offered evidence")
            continue
        if relationship == "contains" and (
            _LINK_REASON_DENIAL.search(_string(item.get("reason")))
            or _caveat_denies_link(payload, parent_id, child_id)
        ):
            caveats.append(f"ignored hierarchy {parent_id}->{child_id}: its own words deny containment")
            continue
        missing = [value for value in ((child_id,) if relationship == "independent" else (parent_id, child_id)) if value not in known]
        if missing:
            caveats.append(
                "merge review linked IDs that were not offered; the link was ignored: "
                + ", ".join(dict.fromkeys(missing))
            )
            continue
        if parent_id == child_id:
            caveats.append(f"merge review linked {child_id} to itself; the link was ignored")
            continue
        if child_id in linked_children:
            caveats.append(
                f"merge review gave {child_id} a second parent; the later link was ignored"
            )
            continue
        linked_children.add(child_id)
        hierarchy.append(ParentChildLink(
            parent_id=parent_id, child_id=child_id,
            reason=_string(item.get("reason")),
            relationship=relationship, evidence_ids=cited,
        ))

    scope_marks: list[ScopeMark] = []
    marked_scope: set[str] = set()
    # "non_core" is the legacy key for a scope decision.
    scope_payload = _mappings(payload.get("scope")) or [
        dict(item, scope="experimental") for item in _mappings(payload.get("non_core"))
    ]
    if payload.get("non_core") and payload.get("scope"):
        caveats.append(
            "merge review returned both scope and the legacy non_core key; "
            "the legacy entries were ignored"
        )
    for item in scope_payload:
        function_id = _string(item.get("function_id"))
        scope_value = _string(item.get("scope")) or "experimental"
        if function_id not in known:
            caveats.append(
                "merge review scoped an ID that was not offered; it was ignored: "
                + function_id
            )
            continue
        if scope_value not in {"core", "experimental", "uncertain"}:
            caveats.append(
                f"merge review gave {function_id} an unknown scope {scope_value!r}; it was ignored"
            )
            continue
        if function_id in marked_scope:
            continue
        marked_scope.add(function_id)
        scope_marks.append(ScopeMark(
            function_id=function_id, scope=scope_value,
            reason=_string(item.get("reason")),
            evidence_ids=[r for r in _strings(item.get("evidence_ids")) if r in evidence_ids_known],
        ))

    applicability_marks: list[ApplicabilityMark] = []
    marked_applicability: set[str] = set()
    for item in _mappings(payload.get("applicability")):
        function_id = _string(item.get("function_id"))
        if function_id not in known:
            caveats.append(
                "merge review marked an ID that was not offered for applicability; "
                "it was ignored: " + function_id
            )
            continue
        applicability = _string(item.get("applicability"))
        if applicability not in CODE_REVIEW_APPLICABILITIES:
            caveats.append(
                f"merge review gave {function_id} an unknown applicability {applicability!r}; "
                "it was ignored"
            )
            continue
        reason = _string(item.get("reason"))
        if applicability == "not_applicable" and not reason:
            # An exclusion without a basis cannot be checked, so it is not one.
            caveats.append(
                f"merge review marked {function_id} not_applicable without a reason; "
                "the exclusion was ignored"
            )
            continue
        if function_id in marked_applicability:
            caveats.append(
                f"merge review decided the applicability of {function_id} twice; "
                "the later decision was ignored"
            )
            continue
        marked_applicability.add(function_id)
        subject = _string(item.get("subject"))
        if subject not in COMMITMENT_SUBJECTS:
            subject = ""
        execution_mode = _string(item.get("execution_mode"))
        if execution_mode not in EXECUTION_MODES:
            execution_mode = ""
        cited = _strings(item.get("evidence_ids"))
        evidence_ids = [ref for ref in cited if ref in evidence_ids_known]
        dropped = set(cited) - evidence_ids_known
        if dropped:
            caveats.append(
                f"merge review cited evidence that was not offered for {function_id}'s "
                "applicability: " + ", ".join(sorted(dropped))
            )
        applicability_marks.append(ApplicabilityMark(
            function_id=function_id, applicability=applicability, subject=subject,
            execution_mode=execution_mode, reason=reason, evidence_ids=evidence_ids,
        ))

    corrections: list[FieldCorrection] = []
    corrected_fields: set[tuple[str, str]] = set()
    for item in _mappings(payload.get("corrections")):
        function_id = _string(item.get("function_id"))
        field_name = _string(item.get("field"))
        value = _string(item.get("value"))
        if function_id not in known:
            caveats.append(
                "merge review corrected an ID that was not offered; it was ignored: "
                + function_id
            )
            continue
        if field_name not in {"phase", "executor"}:
            caveats.append(
                f"merge review corrected unsupported field {field_name!r} on {function_id}; "
                "it was ignored"
            )
            continue
        allowed = (
            {"evaluation_runtime", "offline_preparation", "experimental_review", "unknown"}
            if field_name == "phase"
            else {"system", "human", "external", "unknown"}
        )
        if value not in allowed:
            caveats.append(
                f"merge review gave {function_id}.{field_name} an unknown value {value!r}; "
                "it was ignored"
            )
            continue
        key = (function_id, field_name)
        if key in corrected_fields:
            caveats.append(
                f"merge review corrected {function_id}.{field_name} twice; "
                "the later correction was ignored"
            )
            continue
        corrected_fields.add(key)
        evidence_ids = [
            ref for ref in _strings(item.get("evidence_ids")) if ref in evidence_ids_known
        ]
        dropped = set(_strings(item.get("evidence_ids"))) - set(evidence_ids)
        if dropped:
            caveats.append(
                f"merge review cited evidence that was not offered for {function_id}.{field_name}: "
                + ", ".join(sorted(dropped))
            )
        corrections.append(FieldCorrection(
            function_id=function_id, field_name=field_name, value=value,
            reason=_string(item.get("reason")), evidence_ids=evidence_ids,
        ))

    uncertain_boundary: list[BoundaryReviewMark] = []
    marked_boundary: set[str] = set()
    for item in _mappings(payload.get("uncertain_boundary")):
        function_id = _string(item.get("function_id"))
        if function_id not in known:
            caveats.append(
                "merge review marked an ID that was not offered for boundary review; "
                "it was ignored: " + function_id
            )
            continue
        if function_id in marked_boundary:
            continue
        marked_boundary.add(function_id)
        uncertain_boundary.append(BoundaryReviewMark(
            function_id=function_id, reason=_string(item.get("reason")),
        ))
    return FunctionMergeReview(
        groups=groups, hierarchy=hierarchy, scope_marks=scope_marks,
        applicability_marks=applicability_marks,
        corrections=corrections, uncertain_boundary=uncertain_boundary,
        caveats=caveats,
        grounding=parse_grounding(payload.get("grounding", []), known, evidence_ids_known, caveats),
    )


def _review_merge_conflicts(
    members: list[PaperFunction], review: FunctionMergeReview,
) -> list[str]:
    """Check proposed decisions before folding their targets into one record."""
    conflicts = _function_merge_conflicts(members)
    member_ids = {item.function_id for item in members}
    # `core` is also the extraction default. One later scope decision may
    # legitimately correct it; two explicit opposing review decisions cannot
    # both describe one surviving candidate.
    scopes = {mark.scope for mark in review.scope_marks
              if mark.function_id in member_ids and mark.scope not in _UNSET_MERGE_VALUES}
    if len(scopes) > 1:
        conflicts.append("review.scope_status")
    projected = {item.function_id: deepcopy(item) for item in members}
    for mark in review.applicability_marks:
        item = projected.get(mark.function_id)
        if item is None:
            continue
        item.code_review_applicability = mark.applicability
        if mark.subject:
            item.commitment_subject = mark.subject
        if mark.execution_mode:
            item.execution_mode = mark.execution_mode
    conflicts.extend(
        f"review.{name}" for name in _function_merge_conflicts(list(projected.values()))
        if name not in conflicts
    )
    return conflicts


def _normalize_review_classifications(description: SystemDescription, review: FunctionMergeReview) -> list[str]:
    """Resolve supported field corrections on their own candidates before folding."""
    by_id = {f.function_id: f for f in description.functions}
    notes = []
    for correction in review.corrections:
        function = by_id.get(correction.function_id)
        if function is None:
            continue
        available = set(function.evidence_ids) | set(function.context_evidence_ids)
        foreign = set(correction.evidence_ids) - available
        if not correction.evidence_ids or foreign:
            function.boundary_status = "review"
            notes.append(
                f"kept {function.function_id}.{correction.field_name}={getattr(function, correction.field_name)} "
                "and marked it for review: correction needs its own offered evidence; "
                "evidence the candidate does not carry: " + ", ".join(sorted(foreign))
            )
            continue
        before = getattr(function, correction.field_name)
        setattr(function, correction.field_name, correction.value)
        function.boundary = _boundary_from(function.phase, function.executor)
        description.grounding_audit.append({"kind": "classification_correction", "function_id": function.function_id,
                                            "field": correction.field_name, "before": before,
                                            "after": correction.value, "evidence_ids": list(correction.evidence_ids)})
        notes.append(f"corrected {function.function_id}.{correction.field_name} {before or 'unknown'} -> "
                     f"{correction.value} before duplicate checks: {correction.reason}")
    for mark in review.applicability_marks:
        function = by_id.get(mark.function_id)
        if function is None or not mark.evidence_ids:
            continue
        if not set(mark.evidence_ids) <= set(function.evidence_ids) | set(function.context_evidence_ids):
            continue
        function.code_review_applicability = mark.applicability
        if mark.subject:
            function.commitment_subject = mark.subject
        if mark.execution_mode:
            function.execution_mode = mark.execution_mode
    for mark in review.scope_marks:
        function = by_id.get(mark.function_id)
        if (function is not None and mark.evidence_ids
                and set(mark.evidence_ids) <= set(function.evidence_ids) | set(function.context_evidence_ids)):
            function.scope_status = mark.scope
    return notes


def apply_function_merge(
    description: SystemDescription,
    review: FunctionMergeReview,
) -> SystemDescription:
    """Apply the validated decisions, keeping every piece of evidence.

    Duplicates are folded together; hierarchy links are attached without
    merging; scope, corrections, and boundary-review marks annotate the
    candidate and keep it in place, so the original extraction stays visible.
    The input is copied first: the caller keeps the pre-review candidates for
    replay, and those must stay exactly as the extraction produced them.
    """
    description = deepcopy(description)
    apply_grounding(description, review.grounding)
    normalization_notes = _normalize_review_classifications(description, review)
    by_id = {item.function_id: item for item in description.functions}
    absorbed: dict[str, str] = {}
    kept: list[PaperFunction] = list(description.functions)
    decisions: list[str] = list(normalization_notes)
    for group in review.groups:
        members = [by_id[value] for value in dict.fromkeys(group.function_ids)
                   if value in by_id and value not in absorbed]
        if len(members) < 2:
            continue
        conflicts = _review_merge_conflicts(members, review)
        if conflicts:
            decisions.append(
                f"kept duplicate group {', '.join(group.function_ids)} separate: "
                f"conflicting recorded classifications: {', '.join(conflicts)}"
            )
            continue
        # The group's first candidate survives, so the merged function keeps the
        # position and identity of the earliest place the paper describes it.
        # Every other member's fields and evidence are folded into it.
        order = [item.function_id for item in description.functions]
        canonical = sorted(members, key=lambda item: order.index(item.function_id))[0]
        for member in members:
            if member is canonical:
                continue
            _fold_function_details(canonical, member)
            decisions.append(
                f"retained source {member.function_id} in {canonical.function_id}: "
                f"name={member.name!r}, purpose={member.purpose!r}"
            )
            absorbed[member.function_id] = canonical.function_id
            kept = [item for item in kept if item.function_id != member.function_id]
        decisions.append(
            f"merged {', '.join(group.function_ids)} into {canonical.function_id} "
            f"({canonical.name}): {group.reason or 'no reason given'}"
        )

    surviving = {item.function_id for item in kept}
    for function in kept:
        if function.parent_id in absorbed:
            function.parent_id = absorbed[function.parent_id]
        if function.parent_id == function.function_id:
            function.parent_id = ""

    # Hierarchy links attach a child step to its parent unit, without merging.
    # Both ends are mapped onto the surviving IDs first, so a link to an
    # absorbed candidate follows it instead of being dropped: a link to a
    # merged protocol must land on the function the protocol became.
    parents_of = {item.function_id: item.parent_id for item in kept if item.parent_id}
    seen_children: set[str] = set()
    for link in review.hierarchy:
        parent_id = absorbed.get(link.parent_id, link.parent_id)
        child_id = absorbed.get(link.child_id, link.child_id)
        if link.relationship == "independent" and child_id in surviving:
            by_id[child_id].parent_id = ""
            parents_of.pop(child_id, None)
            decisions.append(f"cleared unsupported parent of {child_id}: {link.reason}")
            continue
        if parent_id not in surviving or child_id not in surviving:
            decisions.append(
                f"dropped hierarchy link {link.parent_id}->{link.child_id}: a side no longer exists"
            )
            continue
        if parent_id == child_id:
            decisions.append(
                f"dropped hierarchy link {link.parent_id}->{link.child_id}: "
                f"both sides merged into {parent_id}"
            )
            continue
        if child_id in seen_children:
            decisions.append(
                f"dropped hierarchy link {link.parent_id}->{child_id}: "
                "an earlier link already gave this candidate a parent"
            )
            continue
        if _would_create_cycle(child_id, parent_id, parents_of):
            decisions.append(
                f"dropped hierarchy link {link.parent_id}->{child_id}: it would create a cycle"
            )
            continue
        child = by_id.get(child_id)
        assert child is not None
        child.parent_id = parent_id
        parents_of[child_id] = parent_id
        seen_children.add(child_id)
        decisions.append(
            f"linked {child_id} under {parent_id}: {link.reason or 'no reason given'}"
        )

    # Decisions recorded against an absorbed candidate belong to the function
    # that absorbed it: the review saw one paper unit and the survivor carries
    # its evidence, so the decision transfers instead of being lost.
    def _remap(function_id: str) -> str:
        return absorbed.get(function_id, function_id)

    scope_by_function: dict[str, ScopeMark] = {}
    for mark in review.scope_marks:
        target = _remap(mark.function_id)
        function = by_id.get(target)
        if function is None or target not in surviving:
            decisions.append(
                f"dropped scope mark on {mark.function_id}: it no longer exists"
            )
            continue
        if mark.function_id != target:
            decisions.append(
                f"transferred the scope mark on {mark.function_id} to {target}"
            )
        prior = scope_by_function.get(target)
        if prior is not None:
            decisions.append(
                f"ignored a second scope mark on {target} "
                f"({mark.scope}): {mark.reason or 'no reason given'}"
            )
            continue
        scope_by_function[target] = mark
        function.scope_status = mark.scope
        decisions.append(
            f"scoped {target} as {mark.scope}: {mark.reason or 'no reason given'}"
        )

    for mark in review.applicability_marks:
        target = _remap(mark.function_id)
        function = by_id.get(target)
        if function is None or target not in surviving:
            decisions.append(
                f"dropped applicability decision on {mark.function_id}: it no longer exists"
            )
            continue
        if mark.function_id != target:
            decisions.append(
                f"transferred the applicability decision on {mark.function_id} to {target}"
            )
        foreign = [ref for ref in mark.evidence_ids if ref not in function.evidence_ids]
        if foreign:
            decisions.append(
                f"applicability {target} kept only citations the candidate carries; "
                f"dropped: {', '.join(foreign)}"
            )
        function.code_review_applicability = mark.applicability
        if mark.subject:
            function.commitment_subject = mark.subject
        if mark.execution_mode:
            function.execution_mode = mark.execution_mode
        if mark.applicability in {"not_applicable", "needs_review"}:
            function.applicability_basis = mark.reason
            function.applicability_evidence_ids = [
                ref for ref in mark.evidence_ids if ref in function.evidence_ids
            ]
        else:
            function.applicability_basis = ""
            function.applicability_evidence_ids = []
        decisions.append(
            f"applicability {target} = {mark.applicability}: "
            f"{mark.reason or 'no reason given'}"
        )

    # Corrections were validated and applied to their original candidate before
    # duplicate checks. Reapplying after absorption would overwrite a different
    # member's classification using the union of evidence instead of its own.

    for mark in review.uncertain_boundary:
        target = _remap(mark.function_id)
        function = by_id.get(target)
        if function is None or target not in surviving:
            decisions.append(
                f"dropped boundary-review mark on {mark.function_id}: it no longer exists"
            )
            continue
        if mark.function_id != target:
            decisions.append(
                f"transferred the boundary-review mark on {mark.function_id} to {target}"
            )
        function.boundary_status = "review"
        decisions.append(
            f"marked {target} as boundary-under-review: {mark.reason or 'no reason given'}"
        )

    if not absorbed:
        return replace(
            description,
            functions=kept,
            relations=list(description.relations),
            flows=list(description.flows),
            caveats=[*description.caveats, *review.caveats, *decisions],
        )

    relations: list[PaperProcessRelation] = []
    relation_by_key: dict[tuple[Any, ...], PaperProcessRelation] = {}
    relation_remap: dict[str, str] = {}
    for relation in description.relations:
        source = absorbed.get(relation.source_function_id, relation.source_function_id)
        target = absorbed.get(relation.target_function_id, relation.target_function_id)
        if source == target and relation.source_function_id != relation.target_function_id:
            # Drop only an edge newly collapsed by the merge; an original
            # loops_to edge still describes the paper's repeating operation.
            continue
        key = (source, target, relation.kind, relation.data_object, relation.condition, relation.required)
        prior = relation_by_key.get(key)
        if prior is not None:
            _extend_unique(prior.evidence_ids, relation.evidence_ids)
            relation_remap[relation.relation_id] = prior.relation_id
            continue
        copy = replace(
            relation, source_function_id=source, target_function_id=target,
        )
        relation_by_key[key] = copy
        relations.append(copy)
        relation_remap[relation.relation_id] = copy.relation_id

    # Dropping a relation leaves every reference to it dangling, and a flow can
    # name relations the merge just removed. Clean the references and say what
    # was changed, so the result never points at something that no longer exists.
    function_ids = {item.function_id for item in kept}
    repairs: list[str] = []
    for function in kept:
        if function.parent_id and function.parent_id not in function_ids:
            repairs.append(
                f"{function.function_id}: parent {function.parent_id} was absorbed; the link was cleared"
            )
            function.parent_id = ""

    flows: list[PaperFlow] = []
    flow_by_key: dict[tuple[Any, ...], PaperFlow] = {}
    for flow in description.flows:
        mapped_functions = list(dict.fromkeys(
            absorbed.get(value, value) for value in flow.function_ids
            if absorbed.get(value, value) in function_ids
        ))
        mapped_relations = list(dict.fromkeys(
            relation_remap[value] for value in flow.relation_ids
            if value in relation_remap
        ))
        dropped_relations = [value for value in flow.relation_ids if value not in relation_remap]
        if dropped_relations:
            repairs.append(
                f"{flow.flow_id}: dropped relation references that no longer exist: "
                + ", ".join(dropped_relations)
            )
        key = (flow.name, flow.trigger, tuple(mapped_functions), tuple(mapped_relations))
        prior = flow_by_key.get(key)
        if prior is not None:
            _extend_unique(prior.evidence_ids, flow.evidence_ids)
            _extend_unique(prior.optional_paths, flow.optional_paths)
            continue
        copy = replace(flow, function_ids=mapped_functions, relation_ids=mapped_relations)
        flow_by_key[key] = copy
        flows.append(copy)

    dangling = [
        f"{item.relation_id}->{item.source_function_id}/{item.target_function_id}"
        for item in relations
        if item.source_function_id not in function_ids or item.target_function_id not in function_ids
    ]
    if dangling:
        repairs.append(
            "dropped relations whose endpoint no longer exists: " + ", ".join(dangling)
        )
        relations = [
            item for item in relations
            if item.source_function_id in function_ids and item.target_function_id in function_ids
        ]

    return replace(
        description,
        functions=kept,
        relations=relations,
        flows=flows,
        caveats=[*description.caveats, *review.caveats, *decisions, *repairs],
    )


def _fresh_id(preferred: str, used: set[str], prefix: str) -> str:
    candidate = preferred
    index = 1
    while not candidate or candidate in used:
        candidate = f"{prefix}{index:03d}"
        index += 1
    used.add(candidate)
    return candidate


def _would_create_cycle(
    child_id: str,
    parent_id: str,
    parents_of: dict[str, str],
) -> bool:
    """True when linking child under parent closes a chain back onto itself."""
    seen = {child_id}
    current = parent_id
    while current:
        if current in seen:
            return True
        seen.add(current)
        current = parents_of.get(current, "")
    return False


@dataclass
class LinkReview:
    """Evidence-backed parent links for candidates no decision attached."""

    links: list[ParentChildLink] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    def as_row(self) -> dict[str, Any]:
        """Plain record for the run metadata."""
        return {
            "links": [
                {"parent_id": link.parent_id, "child_id": link.child_id, "reason": link.reason,
                 "relationship": link.relationship, "evidence_ids": list(link.evidence_ids)}
                for link in self.links
            ],
            "caveats": list(self.caveats),
        }


def unattached_function_ids(description: SystemDescription) -> list[str]:
    """Candidates that are neither a child step nor a parent unit."""
    parents = {item.parent_id for item in description.functions if item.parent_id}
    return [
        item.function_id for item in description.functions
        if not item.parent_id and item.function_id not in parents
    ]


def build_link_review_prompt(description: SystemDescription) -> tuple[str, list[str], list[str]]:
    """Ask which unattached candidates are child steps of a known parent unit.

    The program only reports the candidates nothing attached and the parent
    units that exist; the review must cite evidence for any link it proposes,
    and a proposal without one is discarded.
    """
    parent_ids = sorted({
        item.parent_id for item in description.functions if item.parent_id
    })
    unattached_ids = unattached_function_ids(description)
    evidence_by_id = {item.evidence_id: item for item in description.evidence}

    def row_for(function_id: str) -> dict[str, Any]:
        function = next(
            item for item in description.functions if item.function_id == function_id
        )
        quotes = [
            {"evidence_id": ref, "quote": " ".join(str(evidence_by_id[ref].quote).split())}
            for ref in function.evidence_ids if ref in evidence_by_id
        ]
        return {
            "function_id": function.function_id,
            "name": function.name,
            "purpose": function.purpose,
            "inputs": function.inputs, "main_behavior": function.main_behavior, "outputs": function.outputs,
            "phase": function.phase or "unknown",
            "executor": function.executor or "unknown",
            "evidence_ids": list(function.evidence_ids),
            "quotes": quotes,
        }

    payload = {
        "parent_units": [row_for(item) for item in parent_ids],
        "unattached_candidates": [row_for(item) for item in unattached_ids],
    }
    prompt = (
        "Some extracted candidates are attached to no parent unit. Decide for "
        "each unattached candidate whether the paper presents it as a child step "
        "of one of the parent units, or as independent. Return JSON only: "
        '{"links":[{"parent_id":"PF002","child_id":"PF016",'
        '"relationship":"contains","evidence_ids":["PE023"],"reason":"..."}],"caveats":[]}.\n'
        "Rules. Use only the listed IDs and never invent one. Link a candidate "
        "only when its own quotes show it as a step inside that parent unit, and "
        "cite the evidence IDs that show it; a link without a cited quote is "
        "discarded. A child is not a duplicate of its parent, and this step "
        "requires relationship=contains. Enabling, providing inputs, influencing results, "
        "or chronological order only shows dependency, never containment. This step "
        "never merges anything. If the quotes do not settle where a candidate "
        "belongs, leave it unattached and say so in caveats.\n"
        f"PROMPT_VERSION={SYSTEM_LINK_REVIEW_PROMPT_VERSION}\n"
        "INPUT_JSON:\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    return prompt, unattached_ids, parent_ids


#: A link review can contradict itself: it proposes a link and then says in its
#: own words that the quotes do not establish it. Case1 proposed PF016->PF027
#: with a reason saying the translation is not a step inside the mutation, and
#: told the reader in a caveat that the PF011->PF010 link should be omitted.
#: Applying such a link moves a function into the wrong block, so it is refused
#: and the refusal is recorded.
_LINK_REASON_DENIAL = re.compile(
    r"do(?:es)? not (?:state|show|establish|place|indicate|demonstrate|support)"
    r"|not a step inside|cannot be established|not supported|should be omitted"
    r"|should not be linked|is not linked",
    re.IGNORECASE,
)
#: A caveat naming both endpoints and denying internal composition also
#: invalidates a proposed link; data dependence cannot establish containment.
_LINK_CAVEAT_DENIAL = re.compile(
    r"should be omitted|is not supported|not supported by|should not be linked"
    r"|does not place.{0,80}inside|do not establish.{0,80}part of",
    re.IGNORECASE,
)


def _caveat_denies_link(payload: dict[str, Any], parent_id: str, child_id: str) -> bool:
    """True when a caveat names both sides and says the link should be dropped."""
    return any(
        parent_id in caveat
        and child_id in caveat
        and _LINK_CAVEAT_DENIAL.search(caveat)
        for caveat in _strings(payload.get("caveats"))
    )


def parse_link_review(
    raw: Any,
    unattached_ids: list[str],
    parent_ids: list[str],
    evidence_ids: list[str],
) -> LinkReview:
    """Keep only links between offered IDs that cite offered evidence."""
    payload = raw.get("link_review", raw) if isinstance(raw, dict) else {}
    if not isinstance(payload, dict):
        payload = {}
    known_unattached = set(unattached_ids)
    known_parents = set(parent_ids)
    known_evidence = set(evidence_ids)
    review = LinkReview()
    seen_children: set[str] = set()
    for item in _mappings(payload.get("links")):
        parent_id = _string(item.get("parent_id"))
        child_id = _string(item.get("child_id"))
        cited = [ref for ref in _strings(item.get("evidence_ids")) if ref in known_evidence]
        if parent_id not in known_parents or child_id not in known_unattached:
            review.caveats.append(
                f"link review proposed {parent_id or '(empty)'}->{child_id or '(empty)'} "
                "with IDs that were not offered; it was ignored"
            )
            continue
        if not cited:
            review.caveats.append(
                f"link review proposed {parent_id}->{child_id} without citing evidence; "
                "it was ignored"
            )
            continue
        if item.get("relationship") != "contains":
            review.caveats.append(f"link review proposed {parent_id}->{child_id} without explicit containment; it was ignored")
            continue
        if _LINK_REASON_DENIAL.search(_string(item.get("reason"))) or _caveat_denies_link(
            payload, parent_id, child_id,
        ):
            review.caveats.append(
                f"link review proposed {parent_id}->{child_id} but its own words deny it; "
                "it was ignored"
            )
            continue
        if child_id in seen_children:
            review.caveats.append(
                f"link review proposed a second parent for {child_id}; it was ignored"
            )
            continue
        seen_children.add(child_id)
        review.links.append(ParentChildLink(
            parent_id=parent_id, child_id=child_id,
            reason=_string(item.get("reason")),
            evidence_ids=cited,
        ))
    review.caveats.extend(_strings(payload.get("caveats")))
    return review


def apply_link_review(
    description: SystemDescription,
    review: LinkReview,
) -> tuple[SystemDescription, list[str]]:
    """Attach the validated links, refusing cycles and duplicate parents."""
    working = deepcopy(description)
    by_id = {item.function_id: item for item in working.functions}
    parents_of = {item.function_id: item.parent_id for item in working.functions if item.parent_id}
    decisions: list[str] = []
    for link in review.links:
        child = by_id.get(link.child_id)
        parent = by_id.get(link.parent_id)
        if child is None or parent is None:
            decisions.append(
                f"dropped link {link.parent_id}->{link.child_id}: a side no longer exists"
            )
            continue
        if child.parent_id:
            decisions.append(
                f"dropped link {link.parent_id}->{link.child_id}: it already has a parent"
            )
            continue
        if _would_create_cycle(link.child_id, link.parent_id, parents_of):
            decisions.append(
                f"dropped link {link.parent_id}->{link.child_id}: it would create a cycle"
            )
            continue
        child.parent_id = link.parent_id
        parents_of[link.child_id] = link.parent_id
        decisions.append(
            f"linked {link.child_id} under {link.parent_id}: {link.reason or 'no reason given'}"
        )
    return (
        replace(working, caveats=[*working.caveats, *review.caveats, *decisions]),
        decisions,
    )


#: Usual range, not a quota: independent paper capabilities must not be dropped
#: or merged solely to meet a block count.
MAX_PAPER_BLOCKS = 8
MIN_PAPER_BLOCKS = 3
#: A block review judges each major commitment on its own; a longer list turns
#: the review into the per-function checklist it must not be.
MAX_BLOCK_COMMITMENTS = 4


def build_block_projection_prompt(description: SystemDescription) -> tuple[str, list[str]]:
    """Ask how the extracted functions group into coarse verifiable blocks.

    The projection keeps every function, step, and quote in place; it only adds
    the block layer the code review will consume, so a block names functions
    that already exist and cites evidence the description already anchors.
    """
    evidence_by_id = {item.evidence_id: item for item in description.evidence}

    def row(function: PaperFunction) -> dict[str, Any]:
        quotes = [
            {"evidence_id": ref, "quote": " ".join(str(evidence_by_id[ref].quote).split())}
            for ref in function.evidence_ids if ref in evidence_by_id
        ]
        return {
            "function_id": function.function_id,
            "name": function.name,
            "purpose": function.purpose,
            "inputs": function.inputs,
            "main_behavior": function.main_behavior,
            "outputs": function.outputs,
            "required_conditions": function.required_conditions,
            "evidence_status": function.evidence_status,
            "phase": function.phase or "unknown",
            "executor": function.executor or "unknown",
            "parent_id": function.parent_id or "",
            "scope_status": function.scope_status or "core",
            "quotes": quotes,
        }

    functions = [row(item) for item in description.functions if behavior_review_scope(item)[0] != "excluded"]
    function_ids = [item["function_id"] for item in functions]
    prompt = (
        "Group these extracted paper functions into a small number of coarse "
        "blocks that a code review can verify one by one. Return JSON only: "
        '{"blocks":[{"block_id":"BLK001","name":"...","purpose":"...",'
        '"function_ids":["PF001","PF016"],"evidence_ids":["PE001"],'
        '"commitments":[{"commitment_id":"CMT001","statement":"...","evidence_ids":["PE001"]}]}],'
        '"caveats":[]}.\n'
        "Rules. Use only the listed function IDs and never invent one. Every "
        "function belongs to at most one block; a function that fits no block "
        "stays out and is reported. A block may contain a single function. Usually produce between "
        f"{MIN_PAPER_BLOCKS} and {MAX_PAPER_BLOCKS} blocks. A block is one "
        "capability the paper describes end to end -- for example a dataset "
        "construction and quality-control flow, or the unified evaluation "
        "protocol and its scoring. Do not create one block per paradigm step "
        "when the paper presents those steps as one protocol, and do not merge "
        "independent paradigms into one block. A promise about how personal data "
        "is handled -- not gathering identifying information, anonymization or "
        "de-identification -- is its own block with its own name and purpose; "
        "do not list that promise in a hosting, deployment or algorithm block's "
        "members, name or purpose. Each block cites the evidence "
        "IDs of the quotes that best identify it. Write each block's name and "
        "purpose in Simplified Chinese: they are the report's headings and its "
        "description column.\n"
        "Each block also lists its independent major commitments, which the "
        "block's code review judges one by one. Only two classes qualify: a "
        "capability that delivers a useful result on its own, and a necessary "
        "stage whose absence breaks the block's headline capability. Give one "
        "to four per block; thresholds, formula details, naming, internal "
        "organization and reasonable implementation alternatives are details, "
        "and the listed functions are not commitments. Write each statement in "
        "the paper's language (English): a commitment judged missing becomes a "
        "whole-repository search phrase. Cite the offered evidence IDs the "
        "statement rests on, keep one statement per commitment, avoid "
        "duplicates, and number the IDs CMT001, CMT002, ... uniquely within "
        "each block. Keep every function ID exactly as supplied.\n"
        "Use the full input-operation-output contract to group responsibilities. "
        "A needs_review candidate has unresolved paper support; do not turn its "
        "unsupported details into confirmed commitments. Cite only evidence attached "
        "to members of that block. Preserve a capability's meaningful substeps inside "
        "its block instead of producing a block per encoder, threshold or metric.\n"
        f"PROMPT_VERSION={SYSTEM_BLOCK_PROJECTION_PROMPT_VERSION}\n"
        "INPUT_JSON:\n" + json.dumps(
            {"candidate_functions": functions}, ensure_ascii=False, separators=(",", ":"),
        )
    )
    return prompt, function_ids


def _projection_commitments(
    item: dict[str, Any], block_id: str, known_evidence: set[str], caveats: list[str],
) -> list[BlockCommitment]:
    """Keep the offered commitment statements of one projected block."""
    commitments: list[BlockCommitment] = []
    used: set[str] = set()
    for entry in _mappings(item.get("commitments")):
        statement = " ".join(_string(entry.get("statement")).split())[:400]
        if not statement:
            continue
        dropped = set(_strings(entry.get("evidence_ids"))) - known_evidence
        if dropped:
            caveats.append(
                f"block {block_id} commitment cited evidence that was not offered; "
                "it was ignored: " + ", ".join(sorted(dropped))
            )
        commitments.append(BlockCommitment(
            commitment_id=_fresh_id(_string(entry.get("commitment_id")), used, f"{block_id}_CMT"),
            statement=statement,
            evidence_ids=[ref for ref in _strings(entry.get("evidence_ids")) if ref in known_evidence],
        ))
    if len(commitments) > MAX_BLOCK_COMMITMENTS:
        caveats.append(
            f"block {block_id} listed {len(commitments)} commitments, above the usual "
            f"{MAX_BLOCK_COMMITMENTS}; the first {MAX_BLOCK_COMMITMENTS} were retained"
        )
        commitments = commitments[:MAX_BLOCK_COMMITMENTS]
    return commitments


def parse_block_projection(
    raw: Any,
    function_ids: list[str],
    evidence_ids: list[str],
    function_evidence: dict[str, set[str]] | None = None,
) -> tuple[list[PaperBlock], list[str]]:
    """Keep only blocks over offered functions with offered evidence."""
    payload = raw.get("block_projection", raw) if isinstance(raw, dict) else {}
    if not isinstance(payload, dict):
        payload = {}
    known_functions = set(function_ids)
    known_evidence = set(evidence_ids)
    caveats: list[str] = []
    blocks: list[PaperBlock] = []
    assigned: set[str] = set()
    used_block_ids: set[str] = set()
    for item in _mappings(payload.get("blocks")):
        members = [
            value for value in dict.fromkeys(_strings(item.get("function_ids")))
            if value in known_functions
        ]
        unknown_functions = set(_strings(item.get("function_ids"))) - known_functions
        if unknown_functions:
            caveats.append(
                "block projection named functions that were not offered; they were ignored: "
                + ", ".join(sorted(unknown_functions))
            )
        members = [value for value in members if value not in assigned]
        if not members:
            continue
        member_evidence = known_evidence if function_evidence is None else known_evidence & {
            ref for member in members for ref in function_evidence.get(member, set())}
        quoted = [ref for ref in _strings(item.get("evidence_ids")) if ref in member_evidence]
        dropped_quotes = set(_strings(item.get("evidence_ids"))) - member_evidence
        if dropped_quotes:
            caveats.append(
                "block projection cited evidence that was not offered; it was ignored: "
                + ", ".join(sorted(dropped_quotes))
            )
        assigned.update(members)
        block_id = _fresh_id(_string(item.get("block_id")), used_block_ids, "BLK")
        commitments = _projection_commitments(item, block_id, member_evidence, caveats)
        if not commitments:
            # Without the list the review can only return the block-wide label;
            # the omission is recorded instead of silently returning to it.
            caveats.append(
                f"block {block_id} listed no major commitments; its review falls back "
                "to the block-wide verdict"
            )
        blocks.append(PaperBlock(
            block_id=block_id,
            name=_string(item.get("name")) or f"Block {len(blocks) + 1}",
            purpose=_string(item.get("purpose")),
            function_ids=members,
            evidence_ids=quoted,
            commitments=commitments,
        ))
    unassigned = [value for value in function_ids if value not in assigned]
    if unassigned:
        caveats.append(
            "functions left outside every block; assignment is still required: "
            + ", ".join(unassigned)
        )
    if len(blocks) > MAX_PAPER_BLOCKS:
        caveats.append(
            f"block projection returned {len(blocks)} blocks, above the usual "
            f"{MAX_PAPER_BLOCKS}; all valid blocks were retained"
        )
    if len(blocks) < MIN_PAPER_BLOCKS:
        caveats.append(
            f"block projection returned fewer than {MIN_PAPER_BLOCKS} blocks; "
            "the valid blocks were retained without inventing extra groups"
        )
    return blocks, caveats


def unassigned_block_functions(
    description: SystemDescription,
    blocks: list[PaperBlock],
) -> list[str]:
    """Core functions that no block covers and the review would therefore skip."""
    assigned = {ref for block in blocks for ref in block.function_ids}
    return [
        item.function_id for item in description.functions
        if behavior_review_scope(item)[0] != "excluded" and item.function_id not in assigned
    ]


def _valid_block_ancestors(
    function_id: str, functions: dict[str, PaperFunction], standalone_ids: set[str],
) -> list[str] | None:
    """Follow a recorded hierarchy without crossing an invalid or excluded parent."""
    ancestors: list[str] = []
    seen = {function_id}
    current_id = function_id
    standalone_boundary = 0 if function_id in standalone_ids else None
    while True:
        parent_id = functions[current_id].parent_id
        if not parent_id:
            return ancestors if standalone_boundary is None else ancestors[:standalone_boundary]
        parent = functions.get(parent_id)
        if parent_id in seen or parent is None or behavior_review_scope(parent)[0] == "excluded":
            return None
        ancestors.append(parent_id)
        if standalone_boundary is None and parent_id in standalone_ids:
            standalone_boundary = len(ancestors)
        seen.add(parent_id)
        current_id = parent_id


def attach_unassigned_block_children(
    description: SystemDescription, blocks: list[PaperBlock],
    *, standalone_ids: set[str] | None = None,
) -> tuple[list[PaperBlock], list[str]]:
    """Attach omitted children only when their valid ancestors name one block.

    Explicit block memberships and standalone decisions are kept. The paper
    functions remain retrieval detail; joining a child does not invent another
    major commitment for the containing block.
    """
    standalone = set(standalone_ids or ())
    functions = {item.function_id: item for item in description.functions}
    owners: dict[str, set[int]] = {}
    for index, block in enumerate(blocks):
        for function_id in block.function_ids:
            owners.setdefault(function_id, set()).add(index)
    joined: dict[int, list[PaperFunction]] = {}
    attached: list[str] = []
    for function in description.functions:
        if (function.function_id in owners or function.function_id in standalone
                or behavior_review_scope(function)[0] == "excluded"):
            continue
        ancestors = _valid_block_ancestors(function.function_id, functions, standalone)
        if ancestors is None:
            continue
        destinations = {index for ancestor in ancestors for index in owners.get(ancestor, ())}
        if len(destinations) != 1:
            continue
        index = next(iter(destinations))
        joined.setdefault(index, []).append(function)
        attached.append(function.function_id)
    updated = []
    for index, block in enumerate(blocks):
        children = joined.get(index, [])
        if not children:
            updated.append(block)
            continue
        updated.append(replace(
            block,
            function_ids=[*block.function_ids, *(item.function_id for item in children)],
            evidence_ids=list(dict.fromkeys([
                *block.evidence_ids, *(ref for item in children for ref in item.evidence_ids),
            ])),
        ))
    return updated, attached


def complete_block_coverage(
    description: SystemDescription, blocks: list[PaperBlock],
    *, standalone_ids: set[str] | None = None,
) -> tuple[list[PaperBlock], list[str]]:
    """Review every residual capability, keeping valid child steps with their root."""
    standalone = set(standalone_ids or ())
    updated, _ = attach_unassigned_block_children(
        description, blocks, standalone_ids=standalone,
    )
    remaining = set(unassigned_block_functions(description, updated))
    functions = {item.function_id: item for item in description.functions}
    residual_groups: dict[str, list[PaperFunction]] = {}
    for function in description.functions:
        if function.function_id not in remaining:
            continue
        ancestors = _valid_block_ancestors(function.function_id, functions, standalone)
        # An ambiguous existing-block ancestry cannot become a new joint block.
        root_id = (ancestors[-1] if ancestors else function.function_id) if (
            ancestors is not None and all(ref in remaining for ref in ancestors)
        ) else function.function_id
        residual_groups.setdefault(root_id, []).append(function)
    used = {block.block_id for block in blocks}
    fallback_ids = []
    for root_id, members in residual_groups.items():
        function = functions[root_id]
        members = [function, *(item for item in members if item.function_id != root_id)]
        base = f"B_STANDALONE_{function.function_id}"
        block_id = base
        suffix = 2
        while block_id in used:
            block_id = f"{base}_{suffix}"
            suffix += 1
        used.add(block_id)
        updated.append(PaperBlock(
            block_id=block_id, name=function.name, purpose=function.purpose,
            function_ids=[item.function_id for item in members],
            evidence_ids=list(dict.fromkeys(ref for item in members for ref in item.evidence_ids)),
        ))
        fallback_ids.append(block_id)
    return updated, fallback_ids


def ensure_block_commitments(
    blocks: list[PaperBlock], block_ids: set[str],
) -> tuple[list[PaperBlock], list[str]]:
    """Give a block derived after the projection its own commitment record.

    A residual block or a split data-handling promise was never put to the
    projection, so no commitment list was ever asked of it and its review would
    fall back to the block-wide label this pass exists to replace. Its name and
    purpose state the one headline promise such a block exists for; that single
    record keeps the block on the same per-commitment contract without
    inventing a second capability. A projected block is left as answered.
    """
    updated: list[PaperBlock] = []
    synthesized: list[str] = []
    for block in blocks:
        statement = block.purpose.strip() or block.name.strip()
        if block.block_id not in block_ids or block.commitments or not statement:
            updated.append(block)
            continue
        updated.append(replace(block, commitments=[BlockCommitment(
            commitment_id=f"{block.block_id}_CMT1",
            statement=statement[:400],
            evidence_ids=list(block.evidence_ids),
        )]))
        synthesized.append(block.block_id)
    return updated, synthesized


#: A claim about handling personal data -- not gathering identifying
#: information, anonymizing or de-identifying what is kept -- is verified
#: against the runtime data path, while hosting, deployment and algorithm
#: promises are verified against other material. A block that mixes the two
#: lets one class's unresolved question decide the other class's verdict
#: though its own evidence is complete (case1 C04: a merged deployment and
#: privacy block left the deployment gate unconfirmed). The class pairs an
#: action with what it acts on, the shape the deployment class uses.
_DATA_HANDLING_ACTIONS = frozenset({
    "gather", "gathered", "gathering", "collect", "collected", "collecting",
    "collection", "store", "stored", "storing", "storage", "record", "recorded",
    "recording", "save", "saved", "saving", "retain", "retained",
    "handle", "handled", "handling", "protect", "protected", "protecting",
    "protection", "avoid", "avoided", "avoiding",
    "anonymize", "anonymized", "anonymizing", "anonymization",
    "deidentify", "deidentified", "deidentifying", "deidentification",
    "\u6536\u96c6", "\u91c7\u96c6", "\u4fdd\u5b58", "\u5b58\u50a8", "\u4fdd\u7559", "\u5904\u7406", "\u4fdd\u62a4", "\u907f\u514d", "\u533f\u540d", "\u53bb\u6807",
})
_DATA_HANDLING_SUBJECTS = frozenset({
    "identity", "identifying", "identifiable", "identification", "personal",
    "private", "privacy", "confidential", "confidentiality",
    "anonymity", "anonymous", "anonymized", "anonymised", "anonymize",
    "deidentified", "deidentify", "deidentification",
    "\u8eab\u4efd", "\u9690\u79c1", "\u4e2a\u4eba", "\u533f\u540d", "\u6807\u8bc6",
})


def _handles_personal_data(function: PaperFunction) -> bool:
    """True when the promise's own claim is personal-data handling.

    Only the function's own statement counts -- name, purpose and claimed
    behavior. A precondition that quotes the paper's privacy promise beside
    an unrelated capability is not that capability's claim (case1 C01 folds
    "does not gather identifying information" into a course-data function's
    required conditions).
    """
    terms = _semantic_tokens(" ".join([
        function.name, function.purpose, *function.inputs,
        *function.main_behavior, *function.outputs,
    ]))
    return bool(terms & _DATA_HANDLING_ACTIONS) and bool(terms & _DATA_HANDLING_SUBJECTS)


def separate_data_handling_blocks(
    description: SystemDescription, blocks: list[PaperBlock],
) -> tuple[list[PaperBlock], list[str]]:
    """Move a data-handling promise out of a block that mixes evidence classes.

    The moved promise keeps its own review and verdict as its own block; the
    remaining block keeps its ID, name and purpose and the functions its
    evidence actually decides.
    """
    by_id = {item.function_id: item for item in description.functions}
    updated: list[PaperBlock] = []
    split_ids: list[str] = []
    used = {block.block_id for block in blocks}
    for block in blocks:
        handled = [
            function_id for function_id in block.function_ids
            if function_id in by_id and _handles_personal_data(by_id[function_id])
        ]
        rest = [function_id for function_id in block.function_ids if function_id not in handled]
        if not handled or not rest:
            updated.append(block)
            continue
        rest_evidence = {ref for function_id in rest for ref in by_id[function_id].evidence_ids}
        handled_evidence = {ref for function_id in handled for ref in by_id[function_id].evidence_ids}
        updated.append(replace(
            block, function_ids=rest,
            evidence_ids=[ref for ref in block.evidence_ids
                          if ref in rest_evidence or ref not in handled_evidence],
        ))
        base = f"B_DATA_{handled[0]}"
        block_id = base
        suffix = 2
        while block_id in used:
            block_id = f"{base}_{suffix}"
            suffix += 1
        used.add(block_id)
        lead = by_id[handled[0]]
        updated.append(PaperBlock(
            block_id=block_id, name=lead.name, purpose=lead.purpose,
            function_ids=handled,
            evidence_ids=[
                ref for function_id in handled for ref in by_id[function_id].evidence_ids
            ],
        ))
        split_ids.append(block_id)
    return updated, split_ids


def build_block_assignment_prompt(
    description: SystemDescription,
    blocks: list[PaperBlock],
    unassigned_ids: list[str],
) -> tuple[str, list[str]]:
    """Ask which existing block each unassigned function belongs to."""
    by_id = {item.function_id: item for item in description.functions}
    function_rows = []
    for function_id in unassigned_ids:
        function = by_id[function_id]
        function_rows.append({
            "function_id": function.function_id,
            "name": function.name,
            "purpose": function.purpose,
            "phase": function.phase or "unknown",
            "executor": function.executor or "unknown",
        })
    block_rows = [
        {
            "block_id": block.block_id,
            "name": block.name,
            "purpose": block.purpose,
            "function_ids": list(block.function_ids),
        }
        for block in blocks
    ]
    prompt = (
        "These functions were extracted from the paper but belong to no block. "
        "Assign each one to the existing block whose capability it serves, or "
        "report it as standalone. Return JSON only: "
        '{"assignments":[{"function_id":"PF016","block_id":"BLK003",'
        '"reason":"..."}],"standalone":["PF099"],"caveats":[]}.\n'
        "Rules. Use only the listed function and block IDs. A function goes to "
        "at most one block. Assign by what the function does for that block's "
        "capability, not by name similarity alone. A function that serves no "
        "listed block goes in standalone, never forced into a block.\n"
        f"PROMPT_VERSION={SYSTEM_BLOCK_ASSIGNMENT_PROMPT_VERSION}\n"
        "INPUT_JSON:\n" + json.dumps(
            {"unassigned_functions": function_rows, "existing_blocks": block_rows},
            ensure_ascii=False, separators=(",", ":"),
        )
    )
    return prompt, unassigned_ids


def parse_block_assignment(
    raw: Any,
    unassigned_ids: list[str],
    block_ids: list[str],
) -> tuple[dict[str, str], list[str], list[str]]:
    """Accept at most one block per offered function, plus standalone reports.

    A function the review reports as serving no block stays visible as a
    standalone record instead of being forced into a block or flagged later.
    """
    payload = raw.get("block_assignment", raw) if isinstance(raw, dict) else {}
    if not isinstance(payload, dict):
        payload = {}
    known_functions = set(unassigned_ids)
    known_blocks = set(block_ids)
    caveats: list[str] = []
    assignments: dict[str, str] = {}
    for item in _mappings(payload.get("assignments")):
        function_id = _string(item.get("function_id"))
        block_id = _string(item.get("block_id"))
        if function_id not in known_functions or block_id not in known_blocks:
            caveats.append(
                f"block assignment named IDs that were not offered "
                f"({function_id or '(empty)'} -> {block_id or '(empty)'}); it was ignored"
            )
            continue
        if function_id in assignments:
            caveats.append(
                f"block assignment gave {function_id} a second block; the later one was ignored"
            )
            continue
        assignments[function_id] = block_id
    standalone = [
        value for value in dict.fromkeys(_strings(payload.get("standalone")))
        if value in known_functions and value not in assignments
    ]
    if standalone:
        caveats.append(
            "functions reported as serving no block and left standalone: "
            + ", ".join(standalone)
        )
    caveats.extend(_strings(payload.get("caveats")))
    return assignments, standalone, caveats


def _extend_unique(target: list[str], values: list[str]) -> None:
    for value in values:
        if value not in target:
            target.append(value)


def parse_system_description_response(
    raw: Any,
    source_spans: list[Any],
) -> tuple[SystemDescription, list[str]]:
    """Parse a model response while rejecting unanchored paper evidence."""
    if not isinstance(raw, dict):
        return SystemDescription(), ["system description response is not a JSON object"]
    payload = raw.get("system_description", raw)
    if not isinstance(payload, dict):
        return SystemDescription(), ["system_description field is not an object"]

    by_span = {
        str(span.span_id): span
        for span in source_spans
        if getattr(span, "kind", "sentence") == "sentence"
        and getattr(span, "span_id", "")
    }
    evidence: list[SystemEvidence] = []
    valid_evidence_ids: set[str] = set()
    issues: list[str] = []
    for index, item in enumerate(_mappings(payload.get("evidence")), 1):
        evidence_id = _string(item.get("evidence_id") or item.get("id")) or f"PE{index:03d}"
        if evidence_id in valid_evidence_ids:
            issues.append(f"discarded duplicate paper evidence {evidence_id}")
            continue
        span_id = _string(item.get("span_id"))
        quote = _string(item.get("quote"))
        span = by_span.get(span_id)
        if span is None or not quote_is_anchored(quote, getattr(span, "text", "")):
            issues.append(f"discarded unanchored paper evidence {evidence_id}")
            continue
        locator = (
            f"{getattr(span, 'section_label', '')}, paragraph "
            f"{getattr(span, 'paragraph_index', 0)}, sentence "
            f"{getattr(span, 'sentence_index', 0)}"
        ).strip(", ")
        evidence.append(SystemEvidence(
            evidence_id=evidence_id,
            kind="paper_quote",
            locator=locator,
            claim=quote,
            source_hash=str(getattr(span, "source_sha256", "")),
            directly_observed=True,
            span_id=span_id,
            quote=quote,
        ))
        valid_evidence_ids.add(evidence_id)

    caveats = _strings(payload.get("caveats"))
    functions: list[PaperFunction] = []
    pending_functions: list[PaperFunction] = []
    diagnostics: list[dict[str, Any]] = []
    seen_function_ids: set[str] = set()
    for index, item in enumerate(_mappings(payload.get("functions")), 1):
        function_id = _string(item.get("function_id") or item.get("id")) or f"PF{index:03d}"
        if function_id in seen_function_ids:
            caveats.append(f"discarded duplicate paper function {function_id}")
            continue
        phase = _string(item.get("phase"))
        if phase not in {"evaluation_runtime", "offline_preparation", "experimental_review", "unknown"}:
            phase = "unknown"
        executor = _string(item.get("executor"))
        if executor not in {"system", "human", "external", "unknown"}:
            executor = "unknown"
        boundary = _string(item.get("boundary"))
        if boundary not in {"runtime", "offline", "human", "external", "unknown"}:
            boundary = _boundary_from(phase, executor)
        commitment_subject = _string(item.get("commitment_subject"))
        if commitment_subject not in COMMITMENT_SUBJECTS:
            commitment_subject = ""
        execution_mode = _string(item.get("execution_mode"))
        if execution_mode not in EXECUTION_MODES:
            execution_mode = ""
        applicability = _string(item.get("code_review_applicability"))
        if applicability not in CODE_REVIEW_APPLICABILITIES:
            applicability = ""
        applicability_basis = _string(item.get("applicability_basis"))
        if applicability == "not_applicable" and not applicability_basis:
            # An exclusion without a basis cannot be checked, so it is not one.
            caveats.append(
                f"paper function {function_id} was marked not_applicable without a basis; "
                "the mark was ignored"
            )
            applicability = ""
        function_evidence_ids = _strings(item.get("evidence_ids"))
        unknown_function_evidence = set(function_evidence_ids) - valid_evidence_ids
        if unknown_function_evidence:
            caveats.append(f"paper function {function_id} cited unavailable evidence: {', '.join(sorted(unknown_function_evidence))}")
        if not any(ref in valid_evidence_ids for ref in function_evidence_ids):
            issues.append(f"discarded paper function {function_id} without anchored evidence")
        seen_function_ids.add(function_id)
        target = functions if any(ref in valid_evidence_ids for ref in function_evidence_ids) else pending_functions
        if unknown_function_evidence or target is pending_functions:
            diagnostics.append({"kind": "function_evidence_gap", "function_id": function_id,
                                "unavailable_evidence_ids": sorted(unknown_function_evidence),
                                "pending": target is pending_functions})
        target.append(PaperFunction(
            function_id=function_id,
            name=_string(item.get("name")),
            purpose=_string(item.get("purpose")),
            inputs=_strings(item.get("inputs")),
            main_behavior=_strings(item.get("main_behavior")),
            outputs=_strings(item.get("outputs")),
            required_conditions=_strings(item.get("required_conditions")),
            boundary=boundary,
            phase=phase,
            executor=executor,
            commitment_subject=commitment_subject,
            execution_mode=execution_mode,
            code_review_applicability=applicability,
            applicability_basis=applicability_basis,
            evidence_ids=[ref for ref in function_evidence_ids if ref in valid_evidence_ids],
            evidence_status="needs_review" if unknown_function_evidence or target is pending_functions else "anchored",
            unavailable_evidence_ids=sorted(unknown_function_evidence),
            parent_id=_string(item.get("parent_id")),
            required=bool(item.get("required", True)),
        ))

    function_ids = {item.function_id for item in functions}
    relations: list[PaperProcessRelation] = []
    seen_relation_ids: set[str] = set()
    allowed_kinds = {"calls", "produces", "consumes", "precedes", "branches_to", "loops_to", "parallel_with", "reads", "writes", "routes_to", "depends_on"}
    for index, item in enumerate(_mappings(payload.get("relations")), 1):
        relation_id = _string(item.get("relation_id") or item.get("id")) or f"PR{index:03d}"
        if relation_id in seen_relation_ids:
            caveats.append(f"discarded duplicate paper relation {relation_id}")
            continue
        source_id = _string(item.get("source_function_id") or item.get("source"))
        target_id = _string(item.get("target_function_id") or item.get("target"))
        kind = _string(item.get("kind"))
        if source_id not in function_ids or target_id not in function_ids or kind not in allowed_kinds:
            caveats.append(f"discarded invalid paper relation {relation_id}")
            diagnostics.append({"kind": "invalid_relation", "record": deepcopy(item),
                                "reason": "missing_endpoint" if source_id not in function_ids or target_id not in function_ids else "invalid_kind"})
            continue
        relation_evidence_ids = _strings(item.get("evidence_ids"))
        unknown_relation_evidence = set(relation_evidence_ids) - valid_evidence_ids
        if unknown_relation_evidence:
            caveats.append(f"paper relation {relation_id} cited unavailable evidence: {', '.join(sorted(unknown_relation_evidence))}")
        if not any(ref in valid_evidence_ids for ref in relation_evidence_ids):
            issues.append(f"discarded paper relation {relation_id} without anchored evidence")
            diagnostics.append({"kind": "relation_evidence_gap", "record": deepcopy(item)})
            continue
        seen_relation_ids.add(relation_id)
        relations.append(PaperProcessRelation(
            relation_id=relation_id,
            source_function_id=source_id,
            target_function_id=target_id,
            kind=kind,  # type: ignore[arg-type]
            data_object=_string(item.get("data_object")),
            condition=_string(item.get("condition")),
            required=bool(item.get("required", True)),
            evidence_ids=[ref for ref in relation_evidence_ids if ref in valid_evidence_ids],
        ))

    relation_ids = {item.relation_id for item in relations}
    flows: list[PaperFlow] = []
    seen_flow_ids: set[str] = set()
    for index, item in enumerate(_mappings(payload.get("flows")), 1):
        flow_id = _string(item.get("flow_id") or item.get("id")) or f"FLOW{index:03d}"
        if flow_id in seen_flow_ids:
            caveats.append(f"discarded duplicate paper flow {flow_id}")
            continue
        flow_function_ids = [ref for ref in _strings(item.get("function_ids")) if ref in function_ids]
        flow_relation_ids = [ref for ref in _strings(item.get("relation_ids")) if ref in relation_ids]
        flow_evidence_ids = _strings(item.get("evidence_ids"))
        unknown_flow_evidence = set(flow_evidence_ids) - valid_evidence_ids
        if unknown_flow_evidence:
            caveats.append(f"paper flow {flow_id} cited unavailable evidence: {', '.join(sorted(unknown_flow_evidence))}")
        if not any(ref in valid_evidence_ids for ref in flow_evidence_ids):
            issues.append(f"discarded paper flow {flow_id} without anchored evidence")
            continue
        seen_flow_ids.add(flow_id)
        flows.append(PaperFlow(
            flow_id=flow_id,
            name=_string(item.get("name")),
            trigger=_string(item.get("trigger")),
            function_ids=flow_function_ids,
            relation_ids=flow_relation_ids,
            evidence_ids=[ref for ref in flow_evidence_ids if ref in valid_evidence_ids],
            optional_paths=_strings(item.get("optional_paths")),
        ))

    description = SystemDescription(
        schema_version=_string(payload.get("schema_version")) or "1.0",
        system_name=_string(payload.get("system_name")),
        objective=_string(payload.get("objective")),
        paper_locator=_string(payload.get("paper_locator")),
        functions=functions,
        relations=relations,
        flows=flows,
        evidence=evidence,
        caveats=caveats + issues,
        pending_functions=pending_functions,
        extraction_diagnostics=diagnostics,
    )
    return description, issues


#: Markdown decoration the layout-aware conversion leaves inside the text. A
#: quote is checked against the span it names, and a model that retypes the
#: sentence without the emphasis markers still quoted the paper -- it was told
#: not to hand back markup. Comparing with decoration ignored on both sides
#: keeps the evidence instead of discarding an accurately quoted sentence.
_MARKDOWN_DECORATION = re.compile(r"[*_`|#>~]+")


def _normalise_quote(value: str) -> str:
    """Markup-insensitive comparison form shared by quotes and span bodies."""
    return " ".join(_MARKDOWN_DECORATION.sub(" ", value).split()).casefold()


def quote_is_anchored(quote: str, span_text: str) -> bool:
    """True when the quote is a verbatim substring of the span it names.

    A span with no words after normalisation cannot anchor anything, so an empty
    comparison never passes.
    """
    if not str(quote).strip():
        return False
    body = _normalise_quote(str(span_text))
    needle = _normalise_quote(str(quote))
    return bool(body and needle) and needle in body


def _boundary_from(phase: str, executor: str) -> str:
    """Compatibility boundary derived from the phase/executor pair."""
    if executor in {"human", "external"}:
        return executor
    if phase == "evaluation_runtime":
        return "runtime"
    if phase in {"offline_preparation", "experimental_review"}:
        return "offline"
    return "unknown"


@dataclass
class EvidenceRepair:
    """Outcome of one repair attempt over quotes that failed to anchor."""

    quotes: dict[str, str] = field(default_factory=dict)
    span_ids: dict[str, str] = field(default_factory=dict)
    still_failing: dict[str, str] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)


#: A repair prompt carries the failed quotes and the span they named, so it only
#: needs room for the spans themselves.
REPAIR_MAX_PROMPT_CHARS = 60_000
#: Per-span text shown to the repair step.
REPAIR_SPAN_CHARS = 2_000


def unanchored_evidence(raw: Any, spans: list[Any]) -> list[tuple[str, str, str]]:
    """Failed evidence as (evidence_id, span_id, quote) in response order."""
    payload = raw.get("system_description", raw) if isinstance(raw, dict) else {}
    if not isinstance(payload, dict):
        return []
    by_id = {str(getattr(span, "span_id", "")): span for span in spans
             if getattr(span, "kind", "sentence") == "sentence"}
    failures: list[tuple[str, str, str]] = []
    for index, item in enumerate(_mappings(payload.get("evidence")), 1):
        evidence_id = _string(item.get("evidence_id") or item.get("id")) or f"PE{index:03d}"
        span_id = _string(item.get("span_id"))
        quote = _string(item.get("quote"))
        span = by_id.get(span_id)
        if span is not None and quote_is_anchored(quote, getattr(span, "text", "")):
            continue
        failures.append((evidence_id, span_id, quote))
    declared = {_string(e.get("evidence_id") or e.get("id")) or f"PE{i:03d}"
                for i, e in enumerate(_mappings(payload.get("evidence")), 1)}
    for group in ("functions", "relations", "flows"):
        for item in _mappings(payload.get(group)):
            for ref in _strings(item.get("evidence_ids")):
                if ref not in declared:
                    failures.append((ref, "", ""))
                    declared.add(ref)
    return failures


def _repair_candidates(failure: tuple[str, str, str], spans: list[Any]) -> list[Any]:
    _, named, quote = failure
    sentences = [s for s in spans if getattr(s, "kind", "sentence") == "sentence"]
    own = [s for s in sentences if s.span_id == named]
    if own:
        return own
    if not quote:
        return []  # Missing citations need claim context, not an arbitrary sentence.
    needle = _normalise_quote(quote)
    ranked = sorted(sentences, key=lambda s: SequenceMatcher(
        None, needle, _normalise_quote(s.text), autojunk=False).ratio(), reverse=True)
    return ranked[:4]


def build_evidence_repair_prompt(
    failures: list[tuple[str, str, str]],
    spans: list[Any],
) -> tuple[str, list[str]]:
    """Offer bounded real source candidates for each rejected citation."""
    by_id = {str(getattr(span, "span_id", "")): span for span in spans}
    items: list[dict[str, Any]] = []
    for evidence_id, span_id, quote in failures:
        candidates = _repair_candidates((evidence_id, span_id, quote), spans)
        if not candidates:
            continue
        span = by_id.get(span_id)
        body = str(getattr(span, "text", ""))[:REPAIR_SPAN_CHARS]
        items.append({
            "evidence_id": evidence_id,
            "span_id": span_id,
            "attempted_quote": quote,
            "span_text": body,
            "candidate_spans": [{"span_id": s.span_id, "text": s.text[:REPAIR_SPAN_CHARS]}
                                for s in candidates],
        })

    def render(rows: list[dict[str, Any]]) -> str:
        return json.dumps({"evidence_to_repair": rows}, ensure_ascii=False, separators=(",", ":"))

    while len(render(items)) > REPAIR_MAX_PROMPT_CHARS and items:
        items.pop()
    prompt = (
        "These evidence quotes did not appear verbatim in the span they name, so "
        "the program rejected them. Return JSON only: "
        '{"repairs":[{"evidence_id":"PE001","span_id":"supplied ID","quote":"..."}],"caveats":[]}.\n'
        "Rules. Repair only the listed evidence IDs and never add one. Each quote "
        "must be copied character for character from one candidate_spans entry for that "
        "same evidence_id, with its supplied span_id; the program rejects anything that "
        "does not match exactly. Do not paraphrase, shorten, or rejoin the text. "
        "If a span_text does not support a quote the earlier step intended, omit "
        "that evidence_id and say why in caveats.\n"
        f"PROMPT_VERSION={SYSTEM_EVIDENCE_REPAIR_PROMPT_VERSION}\n"
        "INPUT_JSON:\n" + render(items)
    )
    return prompt, [item["evidence_id"] for item in items]


def parse_evidence_repair(
    raw: Any,
    failures: list[tuple[str, str, str]],
    spans: list[Any],
) -> EvidenceRepair:
    """Accept only exact quotes from candidates actually offered for this ID."""
    payload = raw.get("repair_result", raw) if isinstance(raw, dict) else {}
    if not isinstance(payload, dict):
        payload = {}
    by_id = {str(getattr(span, "span_id", "")): span for span in spans}
    span_for = {evidence_id: span_id for evidence_id, span_id, _quote in failures}
    offered_spans = {failure[0]: {s.span_id: s.text[:REPAIR_SPAN_CHARS]
                               for s in _repair_candidates(failure, spans)} for failure in failures}
    attempted = {evidence_id: quote for evidence_id, _span_id, quote in failures}
    repair = EvidenceRepair()
    for item in _mappings(payload.get("repairs")):
        evidence_id = _string(item.get("evidence_id"))
        quote = _string(item.get("quote"))
        if evidence_id not in span_for:
            repair.caveats.append(
                f"repair named evidence that was not listed and it was ignored: {evidence_id or '(empty)'}"
            )
            continue
        selected = _string(item.get("span_id")) or span_for[evidence_id]
        span = by_id.get(selected)
        if (span is None or selected not in offered_spans[evidence_id]
                or not quote_is_anchored(quote, offered_spans[evidence_id][selected])):
            repair.still_failing[evidence_id] = "the repaired quote still does not appear in its span"
            continue
        repair.quotes[evidence_id] = quote
        repair.span_ids[evidence_id] = selected
    for evidence_id, _span_id, quote in failures:
        if evidence_id in repair.quotes:
            continue
        repair.still_failing.setdefault(
            evidence_id,
            "no repaired quote was returned in the one repair attempt",
        )
    repair.caveats.extend(_strings(payload.get("caveats")))
    return repair


def apply_evidence_repair(raw: Any, repair: EvidenceRepair) -> dict[str, Any]:
    """Fold repaired quotes back into the response before it is parsed again."""
    payload = raw.get("system_description", raw) if isinstance(raw, dict) else {}
    if not isinstance(payload, dict):
        return {}
    if not repair.quotes:
        return dict(payload)
    patched = copy.deepcopy(payload)
    for index, item in enumerate(_mappings(patched.get("evidence")), 1):
        if not isinstance(item, dict):
            continue
        evidence_id = _string(item.get("evidence_id") or item.get("id")) or f"PE{index:03d}"
        replacement = repair.quotes.get(evidence_id)
        if replacement:
            item["quote"] = replacement
            if evidence_id in repair.span_ids:
                item["span_id"] = repair.span_ids[evidence_id]
    return patched
