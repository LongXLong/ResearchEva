"""Shared, local PDF source parsing and atomic artifact utilities."""

from __future__ import annotations
import hashlib
import json
import logging
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from effectiveness_eva.core.logging_utils import task_label

logger = logging.getLogger(__name__)

SECTION_NUMBER = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.?)\s+[A-Z\u4e00-\u9fff]")
SEMANTIC_HEADING = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*\.?|[IVX]+\.?)\s+)?(?:introduction|"
    r"experimental\s+(?:results|evaluation|setup)|experiments?|evaluation|"
    r"empirical\s+(?:study|results)|user\s+stud(?:y|ies)|case\s+stud(?:y|ies)|"
    r"performance\s+evaluation|implementation\s+and\s+evaluation|"
    r"results\s+and\s+discussion|\u5f15\u8a00|\u5b9e\u9a8c|\u8bc4\u4f30|\u8bc4\u6d4b)\b", re.I,
)


def atomic_json(path: Path, data: Any) -> None:
    """Publish one JSON artifact atomically, including interruption-safe state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def source_index(paragraphs: list[dict]) -> dict[str, dict]:
    """Validate original source identities before any model request."""
    sources = {}
    for paragraph in paragraphs:
        identifier = paragraph.get("paragraph_id") if isinstance(paragraph, dict) else None
        if (not isinstance(identifier, str) or not identifier.strip() or identifier in sources
                or not isinstance(paragraph.get("text"), str)
                or type(paragraph.get("pdf_page")) is not int or paragraph["pdf_page"] < 1):
            raise ValueError("Paper source requires unique original IDs, text and positive PDF pages")
        sources[identifier] = paragraph
    if not sources:
        raise ValueError("Paper source paragraphs are empty")
    return sources


def resolve_paragraph_ids(document: Any, allowed, task: str) -> list[tuple[str, str]]:
    """Correct cited IDs whose page prefix is wrong but whose sequence number is unique.

    The sequence number after the page prefix counts paragraphs across the whole
    paper, so it identifies exactly one paragraph. Unmatched IDs stay invalid.
    """
    by_sequence: dict[str, list[str]] = {}
    for identifier in allowed:
        by_sequence.setdefault(identifier.rpartition("_")[2], []).append(identifier)
    corrections = []
    def visit(node):
        if isinstance(node, dict):
            value = node.get("paragraph_id")
            if isinstance(value, str) and value not in allowed:
                matches = by_sequence.get(value.rpartition("_")[2], [])
                if len(matches) == 1:
                    node["paragraph_id"] = matches[0]
                    corrections.append((value, matches[0]))
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)
    visit(document)
    if corrections:
        logger.warning("%s | Corrected page prefixes in evidence paragraph IDs: count=%d, IDs=%s.", task_label(task), len(corrections),
                       "；".join(f"{old}→{new}" for old, new in corrections))
    return corrections


def read_pdf_paragraphs(path: Path) -> list[dict[str, Any]]:
    """Keep PDF content-stream order, splitting actual heading lines from bodies.

    Sorting all lines by y would interleave the two columns of many papers.
    Each paragraph retains page/bbox, allowing the extracted order to be inspected.
    """
    import fitz

    paragraphs: list[dict[str, Any]] = []
    with fitz.open(path) as document:
        outlines: dict[int, set[str]] = {}
        for _, title, page_number in document.get_toc():
            normalized = re.sub(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.?)\s+", "", title)
            outlines.setdefault(page_number, set()).add(" ".join(normalized.split()).rstrip(".").casefold())
        for page_index, page in enumerate(document, 1):
            blocks = page.get_text("dict")['blocks']
            sizes: Counter[float] = Counter()
            for block in blocks:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        sizes[round(span["size"], 1)] += len(span["text"])
            body_size = sizes.most_common(1)[0][0] if sizes else 10
            page_paragraphs: list[dict[str, Any]] = []
            for block in blocks:
                body: list[str] = []
                body_bbox: list[float] | None = None

                def flush() -> None:
                    if body:
                        text = re.sub(r"(?<=\w)-\n(?=\w)", "", "\n".join(body))
                        page_paragraphs.append({"text": text, "heading": False, "bbox": body_bbox})
                        body.clear()

                for line in block.get("lines", []):
                    spans = line["spans"]
                    text = "".join(span["text"] for span in spans).strip()
                    if not text:
                        continue
                    bold = any("bold" in s["font"].lower() or s["flags"] & 16 for s in spans)
                    larger = any(s["size"] > body_size + .6 for s in spans)
                    short = len(text) < 130 and len(text.split()) <= 18
                    title_shape = not text.endswith((".", ";", ":", ",", "-"))
                    semantic_title = bool(SEMANTIC_HEADING.search(text)) and len(text.split()) <= 10
                    normalized = re.sub(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.?)\s+", "", text)
                    normalized = " ".join(normalized.split()).rstrip(".").casefold()
                    outline_match = normalized in outlines.get(page_index, set())
                    heading = outline_match or short and title_shape and (
                        (bool(SECTION_NUMBER.match(text)) and (bold or larger or len(text.split()) <= 10))
                        or (semantic_title and (bold or text.isupper()))
                        or (larger and text.lower() in {"abstract", "references", "conclusion", "appendix"})
                    )
                    if heading:
                        flush()
                        page_paragraphs.append({"text": text, "heading": True, "bbox": list(line["bbox"])})
                    else:
                        if not body:
                            body_bbox = list(line["bbox"])
                        body.append(text)
                flush()
            for item in page_paragraphs:
                item["paragraph_id"] = f"p{page_index:03d}_{len(paragraphs) + 1:05d}"
                item["pdf_page"] = page_index
                paragraphs.append(item)
    if sum(len(p["text"]) for p in paragraphs) < 1000:
        raise ValueError(f"PDF text is insufficient for paper preparation: {path}")
    return paragraphs
