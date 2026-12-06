"""Build compact evidence packs from parsed paper sections."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from novelty_eva.schemas.research import EvidencePackSection, PaperEvidencePack, ParsedPaper


SECTION_PRIORITIES = {
    "abstract": 1.00,
    "introduction": 0.82,
    "background": 0.35,
    "related": 0.25,
    "method": 0.95,
    "approach": 0.95,
    "model": 0.70,
    "framework": 0.78,
    "algorithm": 0.82,
    "experiment": 0.48,
    "evaluation": 0.42,
    "discussion": 0.38,
    "conclusion": 0.45,
    "reference": -0.80,
    "appendix": -0.30,
}

SIGNAL_TERMS = {
    "problem", "challenge", "gap", "limitation", "objective", "task", "target",
    "propose", "proposed", "method", "approach", "framework", "architecture",
    "component", "module", "workflow", "pipeline", "algorithm", "mechanism",
    "contribution", "evaluate", "experiment", "result", "baseline",
}

DEFAULT_EVIDENCE_CHAR_BUDGET = 12000
MAX_EVIDENCE_CHAR_BUDGET = 18000
DEFAULT_SECTION_CHAR_BUDGET = 3200
PREAMBLE_CHAR_BUDGET = 1800
CHUNK_CHAR_BUDGET = 1200


@dataclass(frozen=True)
class _Chunk:
    title: str
    text: str
    score: float
    reason: str
    order: int


class PaperEvidencePackBuilder:
    """Select high-value paper fragments for contribution extraction."""

    def build(self, paper: ParsedPaper, focus_text: str, max_chars: int) -> PaperEvidencePack:
        """Build one evidence pack from parsed sections and metadata."""
        max_chars = min(max(1000, max_chars), MAX_EVIDENCE_CHAR_BUDGET)
        chunks = self._coverage_first_chunks(self._chunks(paper, focus_text))
        header = self._format_header(paper)
        content_budget = max(0, max_chars - len(header) - 2)
        selected: list[_Chunk] = []
        used = 0
        used_by_title: Counter[str] = Counter()
        for chunk in chunks:
            remaining = content_budget - used
            if remaining <= 0:
                break
            section_remaining = self._section_budget(chunk.title) - used_by_title[chunk.title]
            if section_remaining <= 0:
                continue
            text = chunk.text[: min(remaining, section_remaining)].strip()
            if not text:
                continue
            selected.append(_Chunk(chunk.title, text, chunk.score, chunk.reason, chunk.order))
            used += len(text) + len(chunk.title) + 8
            used_by_title[chunk.title] += len(text)
        if not selected and paper.paper_text.strip():
            text = paper.paper_text[:content_budget].strip()
            selected.append(_Chunk("paper_text", text, 0.0, "fallback_full_text_prefix", 0))
        selected.sort(key=lambda item: item.order)
        body = self._format_pack(header, selected)
        section_stats = self._section_stats(selected)
        selected_titles = {item.title for item in selected}
        discarded = [
            title
            for title in paper.sections
            if title not in selected_titles
        ][:30]
        return PaperEvidencePack(
            paper_id=paper.paper_id,
            title=paper.title,
            text=body[:max_chars],
            char_count=min(len(body), max_chars),
            source_char_count=len(paper.paper_text),
            selected_sections=section_stats,
            discarded_sections=discarded,
            max_chars=max_chars,
        )

    def _chunks(self, paper: ParsedPaper, focus_text: str) -> list[_Chunk]:
        focus_tokens = _token_set(_normalize_text(focus_text))
        sections = paper.sections or {"paper_text": paper.paper_text}
        chunks: list[_Chunk] = []
        order = 0
        for title, body in sections.items():
            title = self._clean_section_title(title or "untitled_section")
            if self._skip_section(title):
                continue
            for paragraph in self._paragraphs(body):
                if self._is_noise_paragraph(paragraph):
                    order += 1
                    continue
                score, reason = self._score(title, paragraph, focus_tokens)
                chunks.append(_Chunk(title=title, text=paragraph, score=score, reason=reason, order=order))
                order += 1
        chunks.sort(key=lambda item: (-item.score, item.order))
        return self._add_parser_resilient_anchors(chunks, paper.paper_text, order)

    def _coverage_first_chunks(self, chunks: list[_Chunk]) -> list[_Chunk]:
        """Cover central scientific claims before incidental parser sections."""
        by_section: dict[str, list[_Chunk]] = {}
        for chunk in chunks:
            by_section.setdefault(chunk.title, []).append(chunk)
        representatives = [values[0] for values in by_section.values()]
        selected: list[_Chunk] = []
        for role in ("abstract", "opening", "method", "conclusion"):
            candidates = [item for item in representatives if self._section_role(item.title) == role]
            if candidates:
                selected.append(min(candidates, key=lambda item: (-item.score, item.order)))
        selected_ids = {id(item) for item in selected}
        remaining = [item for item in chunks if id(item) not in selected_ids]
        return [*selected, *remaining]

    def _add_parser_resilient_anchors(self, chunks: list[_Chunk], paper_text: str, order: int) -> list[_Chunk]:
        """Recover opening and closing evidence when section headings are unreliable."""
        roles = {self._section_role(item.title) for item in chunks}
        text = re.sub(r"\s+", " ", paper_text or "").strip()
        if len(text) < 800:
            return chunks
        anchors: list[_Chunk] = []
        if "opening" not in roles and "abstract" not in roles:
            for index, paragraph in enumerate(self._paragraphs(text[:4200])[:3]):
                anchors.append(_Chunk("full_text_opening", paragraph, 0.74, "parser_resilient_opening", order + index))
        if "conclusion" not in roles:
            for index, paragraph in enumerate(self._paragraphs(text[-5200:])[-3:]):
                anchors.append(_Chunk("full_text_conclusion", paragraph, 0.70, "parser_resilient_conclusion", order + 20 + index))
        return [*chunks, *anchors]

    def _paragraphs(self, text: str) -> list[str]:
        normalized = re.sub(r"\s+", " ", text or "").strip()
        if not normalized:
            return []
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", normalized)
        paragraphs: list[str] = []
        buffer = ""
        for part in parts:
            candidate = f"{buffer} {part}".strip()
            if len(candidate) < 350:
                buffer = candidate
                continue
            paragraphs.append(candidate[:CHUNK_CHAR_BUDGET])
            buffer = ""
        if buffer:
            paragraphs.append(buffer[:CHUNK_CHAR_BUDGET])
        return [item for item in paragraphs if len(item) >= 40]

    def _score(self, title: str, text: str, focus_tokens: set[str]) -> tuple[float, str]:
        title_score = self._section_priority(title)
        tokens = _token_set(_normalize_text(" ".join([title, text])))
        overlap = len(tokens & focus_tokens) / max(len(focus_tokens), 1)
        signal = len(tokens & SIGNAL_TERMS) / max(len(SIGNAL_TERMS), 1)
        score = max(0.0, title_score + 1.3 * overlap + 0.8 * signal)
        reasons = []
        if title_score:
            reasons.append(f"section_priority={title_score:.2f}")
        if overlap:
            reasons.append(f"focus_overlap={overlap:.2f}")
        if signal:
            reasons.append(f"extraction_signal={signal:.2f}")
        return round(score, 4), "; ".join(reasons)

    def _section_priority(self, title: str) -> float:
        normalized = _normalize_text(title)
        for key, value in SECTION_PRIORITIES.items():
            if key in normalized:
                return value
        return 0.18

    @staticmethod
    def _section_role(title: str) -> str:
        normalized = _normalize_text(title)
        if "abstract" in normalized:
            return "abstract"
        if any(term in normalized for term in ("introduction", "background", "preamble", "full text opening")):
            return "opening"
        if any(term in normalized for term in ("method", "approach", "framework", "algorithm", "model", "pipeline")):
            return "method"
        if any(term in normalized for term in ("conclusion", "discussion", "full text conclusion")):
            return "conclusion"
        return "other"

    def _clean_section_title(self, title: str) -> str:
        cleaned = re.sub(r"\s+", " ", title or "").strip()
        if not cleaned:
            return "untitled_section"
        alpha_count = sum(1 for char in cleaned if char.isalpha())
        if len(cleaned) > 90 or alpha_count / max(len(cleaned), 1) < 0.35:
            return "untitled_section"
        return cleaned[:90]

    def _skip_section(self, title: str) -> bool:
        normalized = _normalize_text(title)
        return any(term in normalized for term in ["reference", "bibliography", "appendix", "acknowledgement"])

    def _is_noise_paragraph(self, text: str) -> bool:
        if not text.strip():
            return True
        chars = [char for char in text if not char.isspace()]
        if not chars:
            return True
        alpha_ratio = sum(1 for char in chars if char.isalpha()) / len(chars)
        digit_ratio = sum(1 for char in chars if char.isdigit()) / len(chars)
        symbol_ratio = sum(1 for char in chars if not char.isalnum() and char not in {".", ",", ";", ":", "-", "(", ")"}) / len(chars)
        words = re.findall(r"[A-Za-z][A-Za-z-]{2,}", text)
        if len(words) < 10:
            return True
        if alpha_ratio < 0.45 or digit_ratio > 0.30 or symbol_ratio > 0.18:
            return True
        if len(set(words)) / max(len(words), 1) < 0.22:
            return True
        return False

    def _section_budget(self, title: str) -> int:
        normalized = _normalize_text(title)
        if normalized in {"preamble", "untitled section", "untitled_section"}:
            return PREAMBLE_CHAR_BUDGET
        if "abstract" in normalized:
            return 2200
        if any(term in normalized for term in ["method", "approach", "framework", "algorithm"]):
            return 4200
        return DEFAULT_SECTION_CHAR_BUDGET

    def _format_header(self, paper: ParsedPaper) -> str:
        header = [
            f"Paper ID: {paper.paper_id}",
            f"Title: {paper.title}",
            f"Year: {paper.year or ''}",
            f"Venue: {paper.venue or ''}",
            f"Parse engine: {paper.parse_engine}",
        ]
        if paper.abstract:
            header.extend(["Abstract:", paper.abstract.strip()[:2000]])
        return "\n".join(header).strip()

    @staticmethod
    def _format_pack(header: str, chunks: list[_Chunk]) -> str:
        body = [header]
        for chunk in chunks:
            body.append(f"\n[{chunk.title}]\n{chunk.text}")
        return "\n\n".join(item for item in body if item.strip()).strip()

    def _section_stats(self, chunks: list[_Chunk]) -> list[EvidencePackSection]:
        characters: Counter[str] = Counter()
        scores: dict[str, float] = defaultdict(float)
        reasons: dict[str, str] = {}
        for chunk in chunks:
            characters[chunk.title] += len(chunk.text)
            scores[chunk.title] = max(scores[chunk.title], chunk.score)
            reasons.setdefault(chunk.title, chunk.reason)
        return [
            EvidencePackSection(
                title=title,
                characters=count,
                score=round(scores[title], 4),
                reason=reasons.get(title, ""),
            )
            for title, count in characters.items()
        ]


def _normalize_text(value: str) -> str:
    return " ".join(re.findall(r"[A-Za-z0-9_-]+", value.casefold()))


def _token_set(value: str) -> set[str]:
    return {token for token in value.split() if len(token) > 1}
