"""Batch PDF parsing adapted from PRISMA workflow 2."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from novelty_eva.schemas.research import DownloadedPaper, ParsedPaper


class ResearchPdfParser:
    """Parse PDFs into structured text records with graceful fallback."""

    def parse_many(
        self,
        downloads: list[DownloadedPaper],
        progress_callback: Callable[[int, int, int], None] | None = None,
    ) -> list[ParsedPaper]:
        """Parse successful downloaded papers only."""
        parsed: list[ParsedPaper] = []
        total = len(downloads)
        progress_interval = max(1, total // 20) if total else 1
        for index, item in enumerate(downloads, start=1):
            if item.success and item.file_path:
                try:
                    parsed.append(self.parse(Path(item.file_path), item.paper_id, item.title))
                except Exception:
                    pass
            if progress_callback and (index % progress_interval == 0 or index == total):
                progress_callback(index, total, len(parsed))
        return parsed

    def parse(self, pdf_path: Path, paper_id: str, title: str = "") -> ParsedPaper:
        """Parse one PDF with PyMuPDF, pdfminer, then pypdf fallback."""
        for engine, parser in [
            ("pymupdf", self._parse_pymupdf),
            ("pdfminer", self._parse_pdfminer),
            ("pypdf", self._parse_pypdf),
        ]:
            try:
                sections, paper_text = parser(pdf_path)
                if paper_text.strip():
                    abstract = _extract_abstract(sections, paper_text)
                    return ParsedPaper(
                        paper_id=paper_id,
                        title=title or _guess_title(paper_text) or paper_id,
                        local_path=str(pdf_path),
                        abstract=abstract,
                        paper_text=paper_text,
                        sections=sections,
                        references=_extract_references(sections),
                        parse_engine=engine,
                    )
            except Exception:
                continue
        raise ValueError(f"could not parse PDF text: {pdf_path}")

    def _parse_pymupdf(self, pdf_path: Path) -> tuple[dict[str, str], str]:
        import fitz
        doc = fitz.open(str(pdf_path))
        sections: dict[str, str] = {"preamble": ""}
        current = "preamble"
        for page in doc:
            for block in page.get_text("blocks"):
                text = str(block[4]).strip()
                if not text:
                    continue
                if _looks_like_heading(text):
                    current = text[:120]
                    sections.setdefault(current, "")
                else:
                    sections[current] = (sections.get(current, "") + " " + text).strip()
        doc.close()
        return sections, _flatten_sections(sections)

    def _parse_pdfminer(self, pdf_path: Path) -> tuple[dict[str, str], str]:
        from pdfminer.high_level import extract_text
        text = extract_text(str(pdf_path)) or ""
        return _sections_from_text(text), text

    def _parse_pypdf(self, pdf_path: Path) -> tuple[dict[str, str], str]:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        chunks = []
        for index, page in enumerate(reader.pages, start=1):
            chunks.append(f"\n\n[Page {index}]\n{page.extract_text() or ''}")
        text = "\n".join(chunks).strip()
        return _sections_from_text(text), text


def _looks_like_heading(text: str) -> bool:
    cleaned = " ".join(text.split())
    return len(cleaned) < 90 and (cleaned.isupper() or bool(re.match(r"^\d+(\.\d+)*\s+\w+", cleaned)))


def _sections_from_text(text: str) -> dict[str, str]:
    sections: dict[str, str] = {"preamble": ""}
    current = "preamble"
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        if _looks_like_heading(cleaned):
            current = cleaned[:120]
            sections.setdefault(current, "")
        else:
            sections[current] = (sections.get(current, "") + " " + cleaned).strip()
    return sections


def _flatten_sections(sections: dict[str, str]) -> str:
    chunks: list[str] = []
    for title, body in sections.items():
        if title != "preamble":
            chunks.append(title)
        if body:
            chunks.append(body)
    return "\n\n".join(chunks).strip()


def _extract_abstract(sections: dict[str, str], paper_text: str) -> str:
    for title, body in sections.items():
        if "abstract" in title.casefold():
            return body[:2000]
    match = re.search(r"abstract\s+(.{200,2000}?)(?:\n\s*(?:1\.|introduction|keywords)\b)", paper_text, flags=re.I | re.S)
    if match:
        return " ".join(match.group(1).split())[:2000]
    return " ".join(paper_text.split())[:800]


def _extract_references(sections: dict[str, str]) -> list[str]:
    for title, body in sections.items():
        if "reference" in title.casefold() or "bibliography" in title.casefold():
            return [item.strip() for item in re.split(r"\[\d+\]|\n", body) if item.strip()][:50]
    return []


def _guess_title(paper_text: str) -> str:
    for line in paper_text.splitlines():
        cleaned = line.strip()
        if 10 <= len(cleaned) <= 180:
            return cleaned
    return ""
