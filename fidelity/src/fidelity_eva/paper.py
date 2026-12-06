"""Paper source indexing, complete-context delivery and method-section locating."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any



@dataclass
class PaperSourceSpan:
    """A stable, exact slice of the extracted paper source document."""

    span_id: str
    source_sha256: str = ""
    kind: str = "sentence"
    section_id: str = ""
    section_label: str = ""
    paragraph_id: str = ""
    paragraph_index: int = 0
    sentence_index: int = 0
    start_char: int = 0
    end_char: int = 0
    text: str = ""
    # Exact separator from the preceding indexed sentence; permits verified
    # cross-sentence citations without inventing missing source text.
    gap_before: str = ""


DEFAULT_MAX_PAGES = 20

#: Reader that produced the document text, recorded with the run so a result can
#: be traced back to the conversion that supplied its structure.
PDF_MARKDOWN_BACKEND = "pymupdf4llm_markdown"

METHOD_START_HEADINGS = (
    "methodology", "materials and methods", "method", "methods",
    "proposed method", "proposed approach", "approach", "implementation",
    "model architecture", "network architecture",
)
METHOD_SUBSECTION_HEADINGS = (
    "architecture", "algorithm", "workflow", "pipeline", "preprocessing",
    "data processing", "data collection", "feature extraction", "training",
    "inference", "optimization", "optimisation", "parameter estimation",
    "loss", "validation", "implementation details",
)
METHOD_STOP_HEADINGS = (
    "abstract", "introduction", "related work", "background", "results",
    "experiments", "experimental results", "evaluation", "model evaluation",
    "model performance", "benchmarking", "discussion", "conclusion",
    "references", "acknowledgement", "acknowledgements",
    "acknowledgment", "acknowledgments", "appendix", "effect of input",
)
CHINESE_METHOD_START_HEADINGS = ("\u65b9\u6cd5", "\u7b97\u6cd5", "\u5b9e\u73b0", "\u6a21\u578b\u67b6\u6784", "\u7f51\u7edc\u67b6\u6784")
CHINESE_METHOD_SUBSECTION_HEADINGS = ("\u6570\u636e", "\u9884\u5904\u7406", "Model", "\u8bad\u7ec3", "\u63a8\u7406", "Assessment")
CHINESE_METHOD_STOP_HEADINGS = ("\u5f15\u8a00", "\u80cc\u666f", "\u76f8\u5173\u5de5\u4f5c", "\u5b9e\u9a8c\u7ed3\u679c", "\u7ed3\u679c", "\u8ba8\u8bba", "\u7ed3\u8bba", "\u53c2\u8003\u6587\u732e")

#: Section titles that read as experiments, results, or apparatus. Such a
#: section still contains the operational sentences a system description needs,
#: so the title only narrows the section to those sentences instead of dropping
#: the whole thing. The Chinese terms name the same sections; without them a
#: A Chinese results heading was previously dropped in full, making the report imply the paper
#: never mentioned what only that section described.
EXCLUDED_SECTION_TERMS = (
    "result", "experiment", "evaluation", "benchmark", "discussion",
    "conclusion", "reference", "acknowledg",
    "\u7ed3\u679c", "\u5b9e\u9a8c", "Assessment", "\u8ba8\u8bba", "\u7ed3\u8bba", "\u53c2\u8003\u6587\u732e", "\u81f4\u8c22",
)

#: Section titles that name a bibliography. A reference list is never the
#: paper's own description of its system, yet runner text inside entries
#: ("Yandex Metrica", "we conducted ...") matched the operational cues and
#: individual entries leaked into extraction. Such a section is dropped whole.
BIBLIOGRAPHY_SECTION_TERMS = ("reference", "bibliography", "\u53c2\u8003\u6587\u732e")

#: Section titles that describe the system itself rather than one experiment.
#: A capability named only in the introduction is still a capability the paper
#: states, so these sections are kept whole.
OVERVIEW_SECTION_TERMS = (
    "abstract", "introduction", "overview", "system", "architecture",
    "workflow", "pipeline", "approach", "method", "implementation",
    "\u6458\u8981", "\u5f15\u8a00", "\u6982\u8ff0", "\u7cfb\u7edf", "\u67b6\u6784", "\u6d41\u7a0b", "\u65b9\u6cd5", "\u5b9e\u73b0", "\u8bbe\u8ba1",
)

#: Sentence-level cues that a paragraph says what the system does: how inputs
#: are built, how the model is called, how answers are scored, and how results
#: are stored or aggregated. Chinese sentences state the subject in words, so
#: Multilingual action cues carry the same meaning as their English counterparts, such as 'we build'.
OPERATIONAL_SENTENCE_CUES = (
    "we construct", "we build", "we assemble", "we have built", "we present",
    "we introduce", "we propose", "we implement", "we develop", "we designed",
    "is constructed", "are constructed",
    "conversation history", "we call ", "call the model", "invoke", "query the model",
    "prompt the model", "we evaluate", "is evaluated", "are evaluated",
    "we score", "is scored", "are scored", "scoring", "judge", "judged",
    "metric", "we save", "is saved", "are saved", "we record", "is recorded",
    "we aggregate", "aggregate", "summariz", "we report ", "stored",
    "\u6211\u4eec\u6784\u5efa", "\u6211\u4eec\u5b9e\u73b0", "\u6211\u4eec\u63d0\u51fa", "\u6211\u4eec\u8bbe\u8ba1", "\u6211\u4eec\u5f00\u53d1", "\u6211\u4eec\u8bad\u7ec3",
    "\u6211\u4eec\u91c7\u7528", "\u6211\u4eec\u4f7f\u7528", "\u6211\u4eec\u8c03\u7528", "\u6211\u4eec\u8ba1\u7b97", "\u6211\u4eec\u8bc4\u5206", "\u6211\u4eec\u8bb0\u5f55",
    "\u6211\u4eec\u4fdd\u5b58", "\u6211\u4eec\u5b58\u50a8", "\u6211\u4eec\u751f\u6210", "\u6211\u4eec\u63d0\u53d6", "\u6211\u4eec\u89e3\u6790", "\u6211\u4eec\u6536\u96c6",
    "\u672c\u6587\u6784\u5efa", "\u672c\u6587\u5b9e\u73b0", "\u672c\u6587\u63d0\u51fa", "\u672c\u6587\u8bbe\u8ba1", "\u672c\u6587\u5f00\u53d1", "\u672c\u6587\u91c7\u7528",
)

#: Sentence-level cues that a paragraph reports a finding rather than behaviour.
RESULT_SENTENCE_CUES = (
    "outperform", "achiev", "significantly", "compared to", "compared with",
    "baseline", "we observe", "results show", "rank", "highest", "lowest",
    "better than", "worse than", "on average",
    "\u4f18\u4e8e", "\u663e\u8457", "\u76f8\u6bd4", "\u5bf9\u6bd4", "\u7ed3\u679c\u8868\u660e", "\u5e73\u5747", "\u6392\u540d", "\u57fa\u7ebf",
    "\u6700\u9ad8", "\u6700\u4f4e",
)

#: Sentence-level cues that name apparatus or hyperparameters. The module does
#: not audit the experimental setup, so these never make a sentence operational
#: even when it sits in a section that otherwise describes scoring.
APPARATUS_SENTENCE_CUES = (
    "temperature", "learning rate", "batch size", "epoch", "random seed", "top-p",
    "top_p", "max tokens", "max_tokens", "gpu", "a100", "h100", "hardware",
    "checkpoint", "fp16", "bf16",
    "\u6e29\u5ea6", "\u5b66\u4e60\u7387", "\u6279\u91cf\u5927\u5c0f", "\u6279\u6b21\u5927\u5c0f", "\u8f6e\u6b21", "\u968f\u673a\u79cd\u5b50", "\u663e\u5361",
    "\u786c\u4ef6", "\u68c0\u67e5\u70b9", "\u8d85\u53c2\u6570",
)


def _describes_operation(text: str) -> bool:
    """True when a sentence states what the system does, not what it scored."""
    if _is_layout_debris(text) or _is_apparatus(text):
        return False
    folded = text.casefold()
    return any(cue in folded for cue in OPERATIONAL_SENTENCE_CUES)


def _reports_result(text: str) -> bool:
    """True when a sentence reports an experimental finding or comparison."""
    folded = text.casefold()
    return any(cue in folded for cue in RESULT_SENTENCE_CUES)


def _is_apparatus(text: str) -> bool:
    """True when a sentence states experiment configuration rather than behaviour."""
    folded = text.casefold()
    return any(cue in folded for cue in APPARATUS_SENTENCE_CUES)


def _is_layout_debris(text: str) -> bool:
    """True for table rows and HTML fragments that a converter left in the text."""
    stripped = text.strip()
    return (
        stripped.startswith("|")
        or "<br>" in stripped
        or "</mark>" in stripped
        or "<mark>" in stripped
    )


#: The layout-aware conversion folds the abstract into the title's chunk whenever
#: the front matter has no heading of its own: the chunk heading names the paper
#: (case1's "A Misconception-Driven Adaptive Tutor for LTL"), the overview rule
#: sees no overview word, and the paper's own summary of what the system does
#: never reached extraction. The marker is read from the chunk body.
_ABSTRACT_MARKER = re.compile(
    r"(?:^|\n)\s*(?:\*\*|__|#{1,6}\s*)?\s*(?:abstract\b|\u6458\u8981)",
    re.IGNORECASE,
)


def _reads_as_abstract(chunk_text: str) -> bool:
    """True when the chunk body carries an abstract marker of its own."""
    return bool(_ABSTRACT_MARKER.search(chunk_text))


def _title_term_matches(folded_title: str, term: str) -> bool:
    """Match a section-title term at a word start, not inside another word.

    A substring test read Bloom's "Ambient Display Theme Preference Study" as a
    references section, because "reference" sits inside "preference". Latin
    terms only match when a word begins with them, so "results" still matches
    "result" while "preference" does not match "reference". Chinese terms keep
    the substring test: without word separators a boundary rule would read
    A compound results heading must match its shorter results term.
    """
    if term.isascii():
        return re.search(rf"(?<![a-z]){re.escape(term)}", folded_title) is not None
    return term in folded_title


def _parent_chapters(sections: list[tuple[str, str, str, int]]) -> dict[str, str]:
    """Map each section id to its enclosing chapter's heading title.

    ``sections`` are ``(section_id, heading_title, heading_number,
    heading_level)`` rows in document order. Enclosure is read from the section
    number ("3.4.1" belongs to "3.4") or from heading depth for unnumbered
    headings; a section whose enclosing chapter cannot be told apart stays
    without one. Chapters carry no sentences sometimes and are absent from the
    chunk outline; they are still read here from the section index.
    """
    by_number = {number: title for _id, title, number, _level in sections if number}
    parents: dict[str, str] = {}
    stack: list[tuple[str, str, str, int]] = []
    for section in sections:
        section_id, _title, number, level = section
        parent_title = ""
        if number and "." in number:
            parent_title = by_number.get(number.rsplit(".", 1)[0], "")
        elif level and not number:
            parent_title = next(
                (candidate[1] for candidate in reversed(stack)
                 if candidate[3] and candidate[3] < level),
                "",
            )
        if parent_title:
            parents[section_id] = parent_title
        if level:
            while stack and stack[-1][3] >= level:
                stack.pop()
            stack.append(section)
    return parents


@dataclass
class PaperMethodSelection:
    """Selected implementation sections with stable source sentence evidence."""

    sections: list[tuple[str, str]]
    text: str
    confidence: float
    reasons: list[str]
    start_heading: str = ""
    end_heading: str = ""
    source_sha256: str = ""
    source_spans: list[PaperSourceSpan] = field(default_factory=list)


@dataclass
class PaperChunk:
    """One Markdown heading and the paragraphs that belong under it.

    A chunk is the unit the paper itself sizes: a heading names a system unit
    and the paragraphs under it describe that unit. Keeping the outline explicit
    gives the extraction stage a stable denominator and a stable order key,
    instead of leaving the model to guess where one described unit ends.
    """

    chunk_id: str
    heading_title: str = ""
    heading_number: str = ""
    heading_level: int = 0
    outline_path: str = ""
    paragraph_count: int = 0
    sentence_count: int = 0
    start_char: int = 0
    end_char: int = 0
    #: Whether any sentence of this chunk survives section selection.
    selected: bool = True
    text: str = ""

    def outline_row(self) -> dict[str, Any]:
        """Plain summary used in the run metadata."""
        return {
            "chunk_id": self.chunk_id,
            "heading_number": self.heading_number,
            "heading_title": self.heading_title,
            "heading_level": self.heading_level,
            "paragraphs": self.paragraph_count,
            "sentences": self.sentence_count,
            "selected": self.selected,
        }


@dataclass
class PaperSystemSelection:
    """Paper spans selected for system-function and workflow extraction."""

    source_sha256: str
    source_spans: list[PaperSourceSpan] = field(default_factory=list)
    selected_sections: list[str] = field(default_factory=list)
    omitted_sections: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    #: Outline of the document as Markdown chunks, in document order. Selected
    #: chunks are the ones the extraction prompt receives.
    chunks: list[PaperChunk] = field(default_factory=list)
    #: Per-section decision and its reason, so a run records why text was left
    #: out instead of only listing the section names.
    section_decisions: list[dict[str, Any]] = field(default_factory=list)
    #: Legacy lexical omission diagnostics. Whole-context delivery is audited
    #: with source_sentence_count/excluded_sentence_span_ids instead.
    omission_review: list[str] = field(default_factory=list)
    omitted_operation_sentences: int = 0
    #: Which reader produced the text, so a run records whether the structure it
    #: relied on came from a layout-aware conversion or a plain fallback.
    text_backend: str = ""
    selection_policy: str = "whole_document_except_bibliography.v1"
    source_sentence_count: int = 0
    excluded_sentence_span_ids: list[str] = field(default_factory=list)


def load_paper_system_sections(
    path: Path,
    max_pages: int | None = None,
) -> PaperSystemSelection:
    """Read paper context without removing prose on lexical relevance guesses."""
    text, backend = read_document_text_with_backend(path, max_pages)
    return locate_paper_system_sections(text, text_backend=backend)


def locate_paper_system_sections(
    text: str,
    *,
    text_backend: str = "",
) -> PaperSystemSelection:
    """Keep complete paper context, excluding only explicit bibliography regions.

    Selection is a delivery decision, not a functional classification. Results,
    background and appendices can contain the only description of a capability;
    the extraction stage decides what those passages commit the system to do.
    """
    source_sha256, all_spans = build_paper_source_spans(text)
    sections: dict[str, list[PaperSourceSpan]] = {}
    for span in all_spans:
        if span.kind == "sentence":
            sections.setdefault(span.section_id or span.section_label, []).append(span)

    selected_ids: set[str] = set()
    excluded_ids: list[str] = []
    section_decisions: list[dict[str, Any]] = []
    chunks = build_paper_chunks(text, all_spans)
    bibliography_sections: set[str] = set()
    bibliography_root: tuple[str, int] | None = None
    for span in all_spans:
        if span.kind != "section":
            continue
        heading_line = span.text.splitlines()[0] if span.text else ""
        heading_title, _numbered = _heading_info(heading_line)
        compact_label = _compact_heading(heading_title or span.section_label)
        title_is_bibliography = any(
            _heading_term_matches(compact_label, _compact_heading(term))
            for term in BIBLIOGRAPHY_SECTION_TERMS
        )
        # Reference lists can have subheadings; a later appendix must resume
        # delivery even when a converter recovered inconsistent heading depths.
        starts_appendix = (
            compact_label.startswith(("appendix", "appendices", "\u9644\u5f55"))
            or bool(re.match(r"^[A-Z](?:\.\d+)*[.)]?\s+\S", heading_title or ""))
        )
        inside_bibliography = (
            bibliography_root is not None
            and not starts_appendix
            and _is_child_of_section(heading_line, *bibliography_root)
        )
        if title_is_bibliography and not inside_bibliography:
            bibliography_root = (_heading_number(heading_line), _markdown_level(heading_line))
        elif not inside_bibliography:
            bibliography_root = None
        if title_is_bibliography or inside_bibliography:
            bibliography_sections.add(span.section_id)

    for section_id, spans in sections.items():
        label = spans[0].section_label or "unsectioned"
        if section_id in bibliography_sections:
            excluded_ids.extend(span.span_id for span in spans)
            section_decisions.append({
                "section_id": section_id,
                "section": label,
                "decision": "excluded",
                "reason": (
                    "the heading names or belongs to a bibliography; a reference list is not "
                    "the paper's own description of its system"
                ),
                "sentences": len(spans),
                "kept_sentences": 0,
            })
        else:
            selected_ids.update(span.span_id for span in spans)
            section_decisions.append({
                "section_id": section_id,
                "section": label,
                "decision": "included",
                "reason": (
                    "complete paper context retained; section titles and sentence "
                    "keywords do not establish functional relevance or irrelevance"
                ),
                "sentences": len(spans),
                "kept_sentences": len(spans),
            })

    selected = [
        span for span in all_spans
        if span.kind == "sentence" and span.span_id in selected_ids
    ]
    selected_sections = [
        record["section"] for record in section_decisions if record["kept_sentences"]
    ]
    omitted_sections = [
        record["section"] for record in section_decisions if not record["kept_sentences"]
    ]

    # Account for every indexed sentence without reusing a lexical filter to
    # certify its own omissions. This measures delivery, not semantic recall.
    sentence_ids = {span.span_id for span in all_spans if span.kind == "sentence"}
    if selected_ids & set(excluded_ids) or sentence_ids != (selected_ids | set(excluded_ids)):
        raise ValueError("paper selection did not account for every source sentence")
    selected_keys = {(span.section_id or span.section_label) for span in selected}
    for chunk in chunks:
        chunk.selected = chunk.chunk_id in selected_keys

    caveats = [
        "Text extraction does not inspect figure pixels; component connections shown only in figures require separate review.",
        "The input retains full context outside the bibliography. Inclusion does not imply every paragraph describes system functionality, nor that all core capabilities were extracted.",
    ]
    if not selected:
        caveats.append("No body text outside the bibliography is available for extraction.")
    if omitted_sections:
        # A title alone hid the abstract once (case1: the paper's own summary of
        # the tutor); the count says how much text each exclusion covers, so a
        # reader can tell a skipped bibliography from a skipped summary.
        counts = {
            record["section"]: record.get("sentences", 0)
            for record in section_decisions if not record.get("kept_sentences")
        }
        caveats.append(
            "Paper sections excluded from input (with sentence counts): "
            + "，".join(f"{name}（{counts.get(name, 0)}）" for name in omitted_sections)
        )
    return PaperSystemSelection(
        source_sha256=source_sha256,
        source_spans=selected,
        selected_sections=selected_sections,
        omitted_sections=omitted_sections,
        caveats=caveats,
        chunks=chunks,
        section_decisions=section_decisions,
        source_sentence_count=len(sentence_ids),
        excluded_sentence_span_ids=excluded_ids,
        text_backend=text_backend,
    )


def locate_paper_method_sections(text: str) -> PaperMethodSelection:
    """Lock method and implementation sections before system-behavior extraction."""
    source_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    lines = text.splitlines()
    line_starts = _line_start_offsets(text)
    start_index = -1
    start_heading = ""
    start_score = 0
    full_text_note = ""
    for index, line in enumerate(lines):
        title = _heading_title(line)
        if not title:
            continue
        score = _method_start_score(title)
        if score > start_score:
            start_index = index
            start_heading = title
            start_score = score

    if start_index < 0:
        fallback, full_text_note = _method_start_after_related_work(lines)
        if fallback is not None:
            start_index, start_heading = fallback
            start_score = 1

    if start_index >= 0:
        start_level = _markdown_level(lines[start_index])
        end_index = len(lines)
        end_heading = ""
        for index in range(start_index + 1, len(lines)):
            title = _heading_title(lines[index])
            if not title or not _is_stop_heading(title):
                continue
            if _is_subsection_heading(lines[index]):
                continue
            level = _markdown_level(lines[index])
            if start_level and level and level > start_level:
                # A heading below the method chapter's own level is one of its
                # subsections; the chapter's title decides the block, so a child
                # called "Graph Readout" or even "Experiments" does not end it.
                continue
            end_index = index
            end_heading = title
            break
        block_lines = lines[start_index:end_index]
        sections = _sections_from_block(block_lines, start_heading)
        reasons = [
            f"Matched method start heading: {start_heading}."
            if start_score > 1 else
            f"No explicit method heading; located the first main section after related work: {start_heading}."
        ]
        if end_heading:
            reasons.append(f"Stopped before heading: {end_heading}.")
        else:
            reasons.append("No stop heading matched; used the end of the method block.")
        subsection_count = max(0, len(sections) - 1)
        base_confidence = 0.55 if start_score == 1 else 0.78
        ceiling = 0.70 if start_score == 1 else 0.98
        confidence = min(
            ceiling,
            base_confidence + (0.10 if end_heading else 0.0)
            + min(0.08, subsection_count * 0.015),
        )
        return PaperMethodSelection(
            sections=sections,
            text="\n".join(block_lines).strip(),
            confidence=round(confidence, 3),
            reasons=reasons,
            start_heading=start_heading,
            end_heading=end_heading,
            source_sha256=source_sha256,
            source_spans=_source_spans_for_range(
                text,
                line_starts[start_index],
                line_starts[end_index] if end_index < len(line_starts) else len(text),
                source_sha256,
            ),
        )

    return PaperMethodSelection(
        sections=[("full_text", text.strip())],
        text=text.strip(),
        confidence=0.15,
        reasons=[
            *([full_text_note] if full_text_note else []),
            "No explicit Method/Methodology/Implementation heading; fell back to the full text.",
        ],
        source_sha256=source_sha256,
        source_spans=_source_spans_for_range(text, 0, len(text), source_sha256),
    )


def build_paper_chunks(
    text: str,
    spans: list[PaperSourceSpan] | None = None,
) -> list[PaperChunk]:
    """Split a document into Markdown chunks: heading, then its paragraphs.

    The chunk is the paper's own unit of description. Headings set the
    boundaries and the paragraphs inside a heading stay together, so the
    extraction stage can size a function the way the paper sizes it and can
    report a stable denominator instead of a count that drifts between runs.
    """
    if spans is None:
        _, spans = build_paper_source_spans(text)
    heading_line_by_section: dict[str, str] = {}
    grouped: dict[str, list[PaperSourceSpan]] = {}
    order: list[str] = []
    for span in spans:
        if span.kind == "section":
            first_line = span.text.splitlines()[0] if span.text else ""
            heading_line_by_section.setdefault(span.section_id, first_line)
            continue
        if span.kind != "sentence" or not span.text.strip():
            continue
        key = span.section_id or span.section_label
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(span)

    chunks: list[PaperChunk] = []
    for key in order:
        items = grouped[key]
        line = heading_line_by_section.get(key, "")
        title, _numbered = _heading_info(line) if line else (items[0].section_label, False)
        number = _heading_number(line)
        chunks.append(PaperChunk(
            chunk_id=key,
            heading_title=title or items[0].section_label,
            heading_number=number,
            heading_level=_markdown_level(line),
            outline_path=_outline_path(number),
            paragraph_count=len({span.paragraph_id for span in items if span.paragraph_id}),
            sentence_count=len(items),
            start_char=min(span.start_char for span in items),
            end_char=max(span.end_char for span in items),
            text=text[min(span.start_char for span in items):max(span.end_char for span in items)],
        ))
    return chunks


def _markdown_level(line: str) -> int:
    """Heading depth from the Markdown markers; 0 when the line carries none."""
    marks = re.match(r"^(#{1,6})\s+", line.strip())
    return len(marks.group(1)) if marks else 0


def _heading_number(line: str) -> str:
    """The section number a heading states, or an empty string."""
    stripped = line.strip()
    markdown = re.match(r"^#{1,6}\s+(.+?)\s*$", stripped)
    candidate = _strip_markdown_emphasis(markdown.group(1)) if markdown else stripped
    numbered = _NUMBERED_SECTION.match(candidate)
    return numbered.group(0).strip(" .)") if numbered else ""


def _outline_path(number: str) -> str:
    """Ancestor chain of a section number: ``3.2.1`` -> ``3 > 3.2 > 3.2.1``."""
    if not number:
        return ""
    parts = number.split(".")
    return " > ".join(".".join(parts[:index]) for index in range(1, len(parts) + 1))


def build_paper_source_spans(
    text: str,
) -> tuple[str, list[PaperSourceSpan]]:
    """Build a source index for callers that provide text directly."""
    source_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return source_sha256, _source_spans_for_range(
        text, 0, len(text), source_sha256,
    )


def _line_start_offsets(text: str) -> list[int]:
    starts: list[int] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        starts.append(offset)
        offset += len(line)
    return starts or [0]


def _source_spans_for_range(
    text: str,
    start: int,
    end: int,
    source_sha256: str,
) -> list[PaperSourceSpan]:
    """Build section, paragraph, and sentence spans with source offsets."""
    start = max(0, min(start, len(text)))
    end = max(start, min(end, len(text)))
    if start == end:
        return []
    lines = text.splitlines(keepends=True)
    line_offset = 0
    headings: list[tuple[int, str]] = []
    for line in lines:
        line_text = line.rstrip("\r\n")
        if start <= line_offset < end:
            title, _numbered = _heading_info(line_text)
            if title:
                headings.append((line_offset, title))
        line_offset += len(line)

    if headings and start < headings[0][0]:
        headings.insert(0, (start, "unsectioned"))
    if not headings:
        headings = [(start, "method")]
    section_rows: list[tuple[int, int, str, str]] = []
    for index, (section_start, label) in enumerate(headings):
        section_end = headings[index + 1][0] if index + 1 < len(headings) else end
        section_start = max(start, section_start)
        section_end = min(end, section_end)
        if section_start >= section_end:
            continue
        section_id = _stable_span_id(source_sha256, "section", section_start, section_end)
        section_rows.append((section_start, section_end, section_id, label))

    spans: list[PaperSourceSpan] = []
    for section_start, section_end, section_id, label in section_rows:
        spans.append(PaperSourceSpan(
            span_id=section_id,
            source_sha256=source_sha256,
            kind="section",
            section_id=section_id,
            section_label=label,
            start_char=section_start,
            end_char=section_end,
            text=text[section_start:section_end],
        ))
        paragraph_ranges = _paragraph_ranges(text, section_start, section_end)
        for paragraph_index, (paragraph_start, paragraph_end) in enumerate(
            paragraph_ranges, 1,
        ):
            paragraph_text = text[paragraph_start:paragraph_end]
            if _is_heading_only_paragraph(paragraph_text):
                # A layout-aware conversion puts each heading on its own line.
                # The heading already travels as the span's section label, so
                # sending it as body text would only invite quotes that consist
                # of Markdown markers instead of paper prose.
                continue
            # A heading followed immediately by body text is one paragraph in
            # Markdown. Keep the heading as metadata, not as quoted prose.
            paragraph_lines = paragraph_text.splitlines(keepends=True)
            if paragraph_lines and _heading_info(paragraph_lines[0].strip())[0]:
                paragraph_start += len(paragraph_lines[0])
                paragraph_text = text[paragraph_start:paragraph_end].lstrip()
                paragraph_start = paragraph_end - len(paragraph_text)
                if not paragraph_text:
                    continue
            paragraph_id = _stable_span_id(
                source_sha256, "paragraph", paragraph_start, paragraph_end,
            )
            spans.append(PaperSourceSpan(
                span_id=paragraph_id,
                source_sha256=source_sha256,
                kind="paragraph",
                section_id=section_id,
                section_label=label,
                paragraph_id=paragraph_id,
                paragraph_index=paragraph_index,
                start_char=paragraph_start,
                end_char=paragraph_end,
                text=paragraph_text,
            ))
            for sentence_index, (sentence_start, sentence_end) in enumerate(
                _sentence_ranges(paragraph_text, paragraph_start), 1,
            ):
                spans.append(PaperSourceSpan(
                    span_id=_stable_span_id(
                        source_sha256, "sentence", sentence_start, sentence_end,
                    ),
                    source_sha256=source_sha256,
                    kind="sentence",
                    section_id=section_id,
                    section_label=label,
                    paragraph_id=paragraph_id,
                    paragraph_index=paragraph_index,
                    sentence_index=sentence_index,
                    start_char=sentence_start,
                    end_char=sentence_end,
                    text=text[sentence_start:sentence_end],
                ))
    previous_end = None
    for span in spans:
        if span.kind == "sentence":
            if previous_end is not None:
                span.gap_before = text[previous_end:span.start_char]
            previous_end = span.end_char
    return spans


_PARAGRAPH_SEPARATOR = re.compile(r"(?:\r?\n)[ \t]*(?:\r?\n)+")
#: Latin sentence punctuation is only a boundary when a space or the paragraph
#: end follows, so decimals and abbreviations survive. Full-width stops end a
#: sentence in Chinese by themselves: without this half, a whole Chinese
#: paragraph stayed one span and one result cue hid the operational sentence
#: next to it.
_SENTENCE_END = re.compile(r"[.!?]+[\"'”’\)\]]*(?=\s|$)|[。！？]+[\"'”’\)\]]*")


def _is_heading_only_paragraph(value: str) -> bool:
    """True when a paragraph is nothing but a section heading line."""
    lines = [line for line in value.splitlines() if line.strip()]
    if len(lines) != 1:
        return False
    return bool(_heading_info(lines[0].strip())[0])


def _paragraph_ranges(text: str, start: int, end: int) -> list[tuple[int, int]]:
    segment = text[start:end]
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for separator in _PARAGRAPH_SEPARATOR.finditer(segment):
        _append_trimmed_range(ranges, segment, cursor, separator.start(), start)
        cursor = separator.end()
    _append_trimmed_range(ranges, segment, cursor, len(segment), start)
    # A paragraph that ends with a colon is completed by a following value
    # line -- "It is hosted for free online:" then a bare URL. The two halves
    # are one statement: kept apart, a quote of the introducing sentence reads
    # as incomplete and the value it carries looks absent from the paper.
    joined: list[tuple[int, int]] = []
    for item in ranges:
        if joined:
            previous = text[joined[-1][0]:joined[-1][1]]
            following = text[item[0]:item[1]]
            if (
                previous.rstrip().endswith(":") and _paragraph_is_continuation(following)
                or _continues_unfinished_prose(previous, following)
            ):
                joined[-1] = (joined[-1][0], item[1])
                continue
        joined.append(item)
    return joined


def _continues_unfinished_prose(previous: str, following: str) -> bool:
    """Keep a converter's blank-line break inside an unfinished prose sentence.

    The source slice is never rewritten. Joining paragraph boundaries only
    prevents the batcher from separating e.g. 'identifying' from 'thematic
    elements ...'. Headings, lists, tables and code remain separate.
    """
    before = previous.strip()
    after = following.strip()
    if not before or not after:
        return False
    if _is_heading_only_paragraph(before) or _heading_info(after.splitlines()[0])[0]:
        return False
    if before.startswith(("|", "```", "~~~", "- ", "* ")):
        return False
    return bool(re.search(r"[A-Za-z]{2,}$", before) and re.match(r"[a-z][A-Za-z-]*\b", after))


#: A continuation line is short and carries no sentence punctuation of its
#: own; a URL's dots and slashes pass, a following full sentence does not.
_VALUE_LINE_CHARS = 200


def _paragraph_is_continuation(value: str) -> bool:
    lines = [line for line in value.splitlines() if line.strip()]
    if len(lines) != 1:
        return False
    body = lines[0].strip()
    return len(body) <= _VALUE_LINE_CHARS and not _SENTENCE_END.search(body)


def _append_trimmed_range(
    output: list[tuple[int, int]],
    text: str,
    start: int,
    end: int,
    base: int,
) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        output.append((base + start, base + end))


def _sentence_ranges(
    paragraph: str,
    base: int,
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for boundary in _SENTENCE_END.finditer(paragraph):
        prefix = paragraph[:boundary.end()]
        if re.search(r"\b(?:Sect|Sec|Fig|Eq|Dr|Mr|Mrs|Prof|vs|et al|e\.g|i\.e)\.$", prefix, re.I):
            continue
        _append_trimmed_range(ranges, paragraph, cursor, boundary.end(), base)
        cursor = boundary.end()
    _append_trimmed_range(ranges, paragraph, cursor, len(paragraph), base)
    return ranges or [(base, base + len(paragraph))]


def _stable_span_id(
    source_sha256: str,
    kind: str,
    start: int,
    end: int,
) -> str:
    return f"sp_{kind[:1]}_{source_sha256[:16]}_{start}_{end}"


def read_document_text_with_backend(
    path: Path,
    max_pages: int | None = None,
) -> tuple[str, str]:
    """Return the document text and the reader that produced it.

    A PDF is always read as layout-aware Markdown. The heading hierarchy,
    paragraph breaks, and reading order that conversion recovers are what the
    later stages use to locate sections and to anchor quotes, so there is no
    second, plain-text reader: a PDF that cannot be converted is a hard error
    rather than a result built on text with no recoverable structure.

    Plain text, Markdown, and LaTeX inputs are already text and are read
    directly.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf_markdown(path, max_pages), PDF_MARKDOWN_BACKEND
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".tex":
        return _latex_to_plain_text(text), "latex_plain"
    return text, "text_plain"


def _read_pdf_markdown(path: Path, max_pages: int | None = None) -> str:
    """Convert a PDF to Markdown with PyMuPDF4LLM.

    Raises when the converter is missing or the PDF yields no text, because
    continuing without structure would silently degrade every later stage.
    """
    try:
        import contextlib
        import io

        import pymupdf
        import pymupdf4llm
    except Exception as exc:  # pragma: no cover - dependency installation issue
        raise RuntimeError(
            "PyMuPDF4LLM is required to read PDF input; install it with "
            "`pip install pymupdf4llm` (it is a declared dependency)."
        ) from exc
    limit = DEFAULT_MAX_PAGES if max_pages is None else max_pages
    if limit <= 0:
        raise ValueError("max_pages must be positive")
    with pymupdf.open(str(path)) as document:
        page_count = len(document)
    pages = list(range(min(limit, page_count)))
    # The converter reports progress on stdout; the stage log owns that channel.
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            markdown = pymupdf4llm.to_markdown(str(path), pages=pages) or ""
    except Exception as exc:
        raise RuntimeError(
            f"PyMuPDF4LLM could not convert {path.name} to Markdown: {str(exc)[:300]}"
        ) from exc
    if not markdown.strip():
        raise RuntimeError(
            f"PyMuPDF4LLM produced no text for {path.name}; the PDF may have no "
            "extractable text layer."
        )
    return markdown


#: Math regions keep their raw LaTeX: `\alpha = 0.5`, `\frac{1}{2}` and
#: `x \leq y` carry the quantities, operators and relations a fidelity
#: comparison needs, and the generic command strip turned them into "= 0.5",
#: "12" and "x y".  Only the delimiters and sizing commands are removed.
_MATH_ENVIRONMENT = (
    r"(?:equation\*?|align\*?|aligned|gather\*?|multline\*?|eqnarray\*?"
    r"|displaymath|math|cases\*?)"
)
_MATH_ENV_PATTERN = re.compile(
    rf"\\begin\{{{_MATH_ENVIRONMENT}\}}.*?\\end\{{{_MATH_ENVIRONMENT}\}}",
    re.DOTALL,
)
# DOTALL: `\[ ... \]` blocks span lines, and a display formula that loses its
# braces loses the grouping of its numerator and denominator.
_INLINE_MATH_PATTERN = re.compile(
    r"\$\$?[^$]+\$\$?|\\\[.*?\\\]|\\\(.*?\\\)", re.DOTALL,
)
_MATH_DELIMITERS = re.compile(r"\$\$?|\\\[|\\\]|\\\(|\\\)")
_MATH_SIZING = re.compile(r"\\(?:left|right)\s*")
_MATH_PLACEHOLDER = "\x00MATH{}\x00"
#: Commands whose argument is prose: the marker goes, the words stay.
_PROSE_COMMANDS = (
    "textbf", "textit", "texttt", "textsc", "textrm", "textsf", "emph",
    "underline", "uline", "textsuperscript", "textsubscript", "mbox", "text",
)
_PROSE_COMMAND_PATTERN = re.compile(
    rf"\\(?:{'|'.join(_PROSE_COMMANDS)})\*?(?:\[[^\]]*\])?"
)
#: Layout-only commands with nothing to keep.
_LAYOUT_COMMAND_PATTERN = re.compile(
    r"\\(?:noindent|centering|small|large|Large|hline|clearpage|newline|"
    r"hspace\*?|vspace\*?|raggedright|bigskip|medskip|smallskip)"
    r"(?:\[[^\]]*\])?(?:\{[^{}]*\})?"
)


def _latex_to_plain_text(text: str) -> str:
    converted = text
    converted = re.sub(r"\\title\{([^{}]+)\}", r"# \1\n", converted)
    converted = re.sub(r"\\(?:section|subsection|subsubsection)\*?\{([^{}]+)\}", r"\n# \1\n", converted)
    converted = re.sub(r"\\(?:paragraph|subparagraph)\*?\{([^{}]+)\}", r"\n\1\n", converted)
    converted = re.sub(r"\\begin\{(?:abstract|itemize|enumerate)\}", "\n", converted)
    converted = re.sub(r"\\end\{(?:abstract|itemize|enumerate)\}", "\n", converted)
    converted = re.sub(r"\\item\s+", "\n- ", converted)
    converted = re.sub(r"\\(?:cite|citep|citet|ref|label)\{[^{}]*\}", "", converted)

    # Park the math aside before the layout rules: `$x \leq y$` and an
    # `equation` block carry the quantities and operators a fidelity comparison
    # needs, and the layout rules below would eat their commands.
    kept_math: list[str] = []

    def _keep_math(match: re.Match) -> str:
        kept_math.append(match.group(0))
        return _MATH_PLACEHOLDER.format(len(kept_math) - 1)

    converted = _MATH_ENV_PATTERN.sub(_keep_math, converted)
    converted = _INLINE_MATH_PATTERN.sub(_keep_math, converted)

    # Only layout and prose-markup commands are stripped, and each one is
    # named: a catch-all `\[a-zA-Z]+...` rule deleted math commands too, which
    # turned `\alpha = 0.5` into "= 0.5", `\frac{1}{2}` into "12" and
    # `x \leq y` into "x y" -- losing the values, operators and relations the
    # comparison has to check.  Unknown commands survive as text instead.
    converted = _LAYOUT_COMMAND_PATTERN.sub("", converted)
    converted = _PROSE_COMMAND_PATTERN.sub("", converted)
    converted = re.sub(r"\\(?:begin|end)\{[^{}]*\}", "", converted)
    converted = re.sub(r"[{}]", "", converted)

    def _restore_math(match: re.Match) -> str:
        raw = _MATH_DELIMITERS.sub("", kept_math[int(match.group(1))])
        return _MATH_SIZING.sub("", raw).strip()

    converted = re.sub(r"\x00MATH(\d+)\x00", _restore_math, converted)
    converted = re.sub(r"\n{3,}", "\n\n", converted)
    return converted.strip()


def _heading_title(line: str) -> str:
    title, _numbered = _heading_info(line)
    return title


def _heading_info(line: str) -> tuple[str, bool]:
    """Return a heading title and whether it has an explicit section number."""
    stripped = line.strip()
    if not stripped or len(stripped) > 90:
        return "", False
    markdown = re.match(r"^#{1,6}\s+(.+?)\s*$", stripped)
    if markdown:
        # A Markdown heading is a layout-derived fact, not a guess from a short
        # line, so it is trusted once its text is not obviously not-a-title.
        candidate = _strip_markdown_emphasis(markdown.group(1))
        if not _is_markdown_heading_text(candidate):
            return "", False
        numbered = _NUMBERED_SECTION.match(candidate)
        if numbered:
            remaining = candidate[numbered.end():].strip(" .)")
            if remaining:
                # The label stays the paper's own words. Keeping the number here
                # would break the heading-term comparison that decides start,
                # stop, and overview roles.
                return remaining, True
        return candidate, False
    plain = stripped
    if plain[:1] in {"*", "_", "`"}:
        # A bold heading the layout-aware converter left without its ## markers
        # is still a heading; matching it with the emphasis on would hide the
        # section number and the paper's own words.
        plain = _strip_markdown_emphasis(plain) or plain
    numbered = re.match(r"^\d+(?:\.\d+)*[.)]?\s+(.+?)\s*$", plain)
    if numbered:
        candidate = numbered.group(1).strip()
        return (candidate, True) if _is_numbered_heading(candidate) else ("", False)
    if _is_heading_candidate(plain):
        return plain, False
    return "", False


#: Leading section number of a heading, kept in the label as a stable order key.
_NUMBERED_SECTION = re.compile(r"^\d+(?:\.\d+)*[.)]?(?=\s|$)")


def _strip_markdown_emphasis(value: str) -> str:
    """Remove Markdown decoration so a heading label is the paper's own words."""
    return re.sub(r"[*_`]+", "", value).strip()


#: At most this many words after a colon read as a name or subtitle
#: ("3 Proposed Method: RACE") rather than as prose ("Method: we first ...").
_COLON_TAIL_WORDS = 4
_COLON_SPLIT = re.compile(r"[:：]")


def _heading_role_texts(value: str) -> tuple[str, ...]:
    """Texts a heading's start/stop/known role may be read from.

    A colon in a title introduces a name or subtitle, not a new role: the whole
    title, the part before the colon, and a short tail are all considered, so
    "3 Proposed Method: RACE" and "Bloom: System Overview" state their roles.
    """
    parts = _COLON_SPLIT.split(value, maxsplit=1)
    if len(parts) != 2:
        return (value,)
    head, tail = parts[0].strip(), parts[1].strip()
    variants = [value]
    if head:
        variants.append(head)
    if head and tail and len(tail.split()) <= _COLON_TAIL_WORDS:
        variants.append(tail)
    return tuple(dict.fromkeys(variants))


def _strip_trailing_colon(value: str) -> str:
    """A heading that ends in a colon sizes its own label."""
    return value.rstrip("：:").strip()


def _is_markdown_heading_text(value: str) -> bool:
    """Reject things a converter marks as headings but that are not titles.

    A Markdown heading is a layout-derived fact rather than a guess about a
    short line, so it is trusted. Only debris is refused: publisher PDFs put
    JSON snippets, code fragments, and table remnants on their own short lines,
    and a layout-aware converter can promote those to headings.
    """
    if not value or len(value) > 90:
        return False
    if value.endswith((":", "：")):
        # A colon-suffixed heading still states its role before the colon. A
        # numbered one is trusted like its un-suffixed twin; an unnumbered one
        # keeps the colon only when it names a known role ("Related Work:",
        # A localized method heading), so a stray 'Table 3:' or prose lead-in still fails.
        core = _strip_trailing_colon(value)
        head = _NUMBERED_SECTION.match(core)
        remainder = core[head.end():].strip(" .)") if head else core
        if head and remainder:
            value = remainder
        elif remainder and _is_known_heading(remainder):
            value = remainder
        else:
            return False
    if _has_markup_punctuation(value):
        return False
    if value.endswith((".", ",", ";", "。", "，", "；", "！", "？", "]", ")", "-")):
        return False
    if re.search(r"[.!?。！？；;]\s", value):
        return False
    # A title carries words; a stray number or symbol does not.
    return re.search(r"[A-Za-z\u4e00-\u9fff]", value) is not None


def _colon_suffix_core(value: str) -> str:
    """The label a colon-suffixed heading states, or "" when it states none."""
    if not value.endswith((":", "：")):
        return ""
    core = _strip_trailing_colon(value)
    return core if core and _is_known_heading(core) else ""


def _is_heading_candidate(value: str) -> bool:
    core = _colon_suffix_core(value)
    if core:
        value = core
    if (
        len(value) > 80
        or _has_markup_punctuation(value)
        or value.startswith("(")
        or value.endswith("-")
        or value.endswith((".", ",", ";", ":", "。", "，", "；", "：", "！", "？"))
        or re.search(r"[.!?。！？；;]\s", value)
    ):
        return False
    words = value.split()
    if not words or len(words) > 9:
        return False
    first = words[0].lower()
    if first in {"the", "we", "this", "these", "those", "given", "to", "for", "in", "our", "however", "although"}:
        return False
    return _is_known_heading(value)


def _has_markup_punctuation(value: str) -> bool:
    """True for text that belongs to markup rather than to a section title.

    Publisher PDFs leak JSON keys, HTML fragments, and code snippets into short
    lines. Without this, a line like `"validation": {` is accepted as a section
    heading because its bare word matches a known heading term.
    """
    return any(char in value for char in '<>{}"')


def _is_numbered_heading(value: str) -> bool:
    core = _colon_suffix_core(value)
    if core:
        value = core
    if (
        len(value) > 80
        or _has_markup_punctuation(value)
        or value.startswith("(")
        or value.endswith("-")
        or value.endswith((".", ",", ";", ":", "。", "，", "；", "：", "！", "？"))
    ):
        return False
    return _is_known_heading(value) or _looks_like_numbered_section(value)


def _is_known_heading(value: str) -> bool:
    known = (
        METHOD_START_HEADINGS
        + METHOD_SUBSECTION_HEADINGS
        + METHOD_STOP_HEADINGS
        + CHINESE_METHOD_START_HEADINGS
        + CHINESE_METHOD_SUBSECTION_HEADINGS
        + CHINESE_METHOD_STOP_HEADINGS
    )
    for variant in _heading_role_texts(value):
        compact = _compact_heading(variant)
        if any(_heading_term_matches(compact, _compact_heading(term)) for term in known):
            return True
    return False


def _compact_heading(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "", value.lower())


def _method_start_score(title: str) -> int:
    return max((_method_start_score_one(variant) for variant in _heading_role_texts(title)), default=0)


def _method_start_score_one(title: str) -> int:
    compact = _compact_heading(title)
    if any(_heading_term_matches(compact, _compact_heading(term)) for term in CHINESE_METHOD_START_HEADINGS):
        return 3
    exact = [term for term in METHOD_START_HEADINGS if compact == _compact_heading(term)]
    if exact:
        return 3
    contained = [
        term for term in METHOD_START_HEADINGS
        if re.search(rf"(?:^|[\s&:/-]){re.escape(term)}$", title, re.IGNORECASE)
    ]
    return 2 if contained else 0


def _is_subsection_heading(line: str) -> bool:
    """True for a numbered subsection, in plain text, bold, or Markdown form."""
    stripped = line.strip()
    markdown = re.match(r"^#{1,6}\s+(.+?)\s*$", stripped)
    if markdown:
        stripped = _strip_markdown_emphasis(markdown.group(1))
    elif stripped[:1] in {"*", "_", "`"}:
        stripped = _strip_markdown_emphasis(stripped)
    return bool(re.match(r"^\d+\.\d", stripped))


def _method_start_after_related_work(
    lines: list[str],
) -> tuple[tuple[int, str] | None, str]:
    """Use the next main section when a paper names its method after the system.

    Only a main chapter counts. The related-work chapter's own subsections
    belong to it -- RACE's "5.1 Binary Classification" was once read as the
    method block -- so they are stepped over before a candidate is considered.
    When the related-work chapter is the paper's last main chapter, only back
    matter follows and the "after related work comes the method" guess is
    declined with a note instead of being forced onto a conclusion section.
    """
    related_at = -1
    related_title = ""
    related_number = ""
    related_level = 0
    for index, line in enumerate(lines):
        # Read the heading through the same detector as everywhere else so the
        # plain-text and Markdown forms are treated alike.
        title, _numbered = _heading_info(line)
        if not title:
            continue
        if related_at < 0:
            if "relatedwork" in _compact_heading(title):
                related_at = index
                related_title = title
                related_number = _heading_number(line)
                related_level = _markdown_level(line)
            continue
        if _is_child_of_section(line, related_number, related_level):
            continue
        if _is_stop_heading(title):
            return None, (
                f"The first main section after related work ({related_title}) is a stop section "
                f"({title}); the paper ends with related work, so the method-after-related-work assumption was not applied."
            )
        return (index, title), ""
    if related_at >= 0:
        return None, f"No main section follows related work ({related_title}); the method-after-related-work assumption was not applied."
    return None, ""


def _is_child_of_section(line: str, parent_number: str, parent_level: int) -> bool:
    """True when a heading line is a subsection of the given parent chapter."""
    number = _heading_number(line)
    if parent_number and number:
        return number.startswith(parent_number + ".")
    level = _markdown_level(line)
    return bool(parent_level and level and level > parent_level)


def _is_stop_heading(title: str) -> bool:
    for variant in _heading_role_texts(title):
        compact = _compact_heading(variant)
        if any(_heading_term_matches(compact, _compact_heading(term)) for term in CHINESE_METHOD_STOP_HEADINGS):
            return True
        if any(_heading_term_matches(compact, _compact_heading(term)) for term in METHOD_STOP_HEADINGS):
            return True
    return False


def _heading_term_matches(value: str, term: str) -> bool:
    """Match a heading term without treating morphological prefixes as titles.

    A plural heading names the same section as its singular form -- "10
    Conclusions" stops a method block like "Conclusion" does, and "5 Related
    Works" reads as "Related Work" -- while a longer word that merely starts
    with the term ("evaluations2", "methodology") still does not match.
    """
    return (
        value == term or value == term + "s"
        or value.startswith(term + "and") or value.startswith(term + "sand")
    )


def _looks_like_numbered_section(value: str) -> bool:
    words = value.split()
    if not 1 <= len(words) <= 12:
        return False
    if any(char in value for char in ".,;:!?。；：！？"):
        return False
    first = words[0]
    return bool(first) and (first[0].isupper() or "\u4e00" <= first[0] <= "\u9fff")


def _sections_from_block(block_lines: list[str], fallback_name: str) -> list[tuple[str, str]]:
    headings: list[tuple[int, str, bool]] = []
    for index, line in enumerate(block_lines):
        title, numbered = _heading_info(line)
        if title:
            headings.append((index, title, numbered))
    if not headings:
        return [(fallback_name, "\n".join(block_lines).strip())]

    # PDF text extraction places diagram labels into the same text stream as
    # prose. Once explicit section numbers are present, use them as the outline
    # and ignore unnumbered labels.
    if any(numbered for _index, _title, numbered in headings):
        headings = [item for item in headings if item[2]]

    sections: list[tuple[str, str]] = []
    for position, (line_index, title, _numbered) in enumerate(headings):
        end = headings[position + 1][0] if position + 1 < len(headings) else len(block_lines)
        body = "\n".join(block_lines[line_index + 1:end]).strip()
        sections.append((title, body))
    return [(name, body) for name, body in sections if name or body]
