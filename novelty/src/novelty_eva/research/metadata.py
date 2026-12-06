"""DOI-anchored metadata enrichment for reproducible literature corpora."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

import requests

from novelty_eva.research.downloader import PdfDownloader
from novelty_eva.research.pdf_parser import ResearchPdfParser
from novelty_eva.schemas.research import CorpusPaperRecord
from novelty_eva.utils.http import credential_safe_request


class OpenAlexMetadataEnricher:
    """Fill missing paper abstracts from OpenAlex using exact DOI lookups."""

    def __init__(
        self,
        *,
        request_timeout_seconds: float = 30.0,
        min_interval_seconds: float = 0.3,
        batch_size: int = 5,
    ):
        self.request_timeout_seconds = request_timeout_seconds
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self.batch_size = max(1, batch_size)
        self.diagnostics: dict[str, object] = {
            "looked_up": 0,
            "matched": 0,
            "abstracts_filled": 0,
            "authors_filled": 0,
            "rate_limited": False,
            "anonymous_fallbacks": 0,
            "unresolved_count": 0,
            "unresolved": [],
        }

    def enrich(
        self,
        records: list[CorpusPaperRecord],
        *,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ) -> list[CorpusPaperRecord]:
        """Return records with missing abstracts filled from exact DOI matches."""
        candidates = [record for record in records if not record.abstract.strip() and record.doi.strip()]
        replacements: dict[str, CorpusPaperRecord] = {}
        for offset in range(0, len(candidates), self.batch_size):
            batch = candidates[offset : offset + self.batch_size]
            replacements.update(self._lookup_batch(batch))
            completed = offset + len(batch)
            if progress_callback:
                progress_callback(completed, len(candidates), int(self.diagnostics["abstracts_filled"]))
            if self.diagnostics["rate_limited"]:
                break
            if completed < len(candidates) and self.min_interval_seconds:
                time.sleep(self.min_interval_seconds)
        return [replacements.get(record.record_id, record) for record in records]

    def _lookup_batch(self, records: list[CorpusPaperRecord]) -> dict[str, CorpusPaperRecord]:
        self.diagnostics["looked_up"] = int(self.diagnostics["looked_up"]) + len(records)
        api_key = os.getenv("OPENALEX_API_KEY")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        params = {
            "filter": "doi:" + "|".join(record.doi for record in records),
            "per-page": len(records),
            "select": "title,doi,abstract_inverted_index,primary_location,open_access",
        }
        try:
            response = credential_safe_request(
                "GET",
                "https://api.openalex.org/works",
                params=params,
                headers=headers,
                timeout=self.request_timeout_seconds,
            )
            if response.status_code == 429 and headers:
                self.diagnostics["anonymous_fallbacks"] = int(self.diagnostics["anonymous_fallbacks"]) + 1
                response = credential_safe_request(
                    "GET",
                    "https://api.openalex.org/works",
                    params=params,
                    timeout=self.request_timeout_seconds,
                )
            if response.status_code == 429:
                self.diagnostics["rate_limited"] = True
                for record in records:
                    self._unresolved(record, "HTTP 429 rate limit")
                return {}
            response.raise_for_status()
            results = response.json().get("results", [])
            if not isinstance(results, list):
                raise ValueError("OpenAlex response has no results list")
        except Exception as exc:
            for record in records:
                self._unresolved(record, f"{type(exc).__name__}: {exc}")
            return {}
        by_doi = {_normalize_doi(item.get("doi", "")): item for item in results}
        replacements: dict[str, CorpusPaperRecord] = {}
        for record in records:
            item = by_doi.get(_normalize_doi(record.doi))
            if item is None:
                self._unresolved(record, "no DOI match")
                continue
            abstract = openalex_abstract(item.get("abstract_inverted_index"))
            if not abstract:
                self._unresolved(record, "matched record has no abstract")
                continue
            self.diagnostics["matched"] = int(self.diagnostics["matched"]) + 1
            self.diagnostics["abstracts_filled"] = int(self.diagnostics["abstracts_filled"]) + 1
            location = item.get("primary_location") or {}
            open_access = item.get("open_access") or {}
            url = record.url or open_access.get("oa_url") or location.get("landing_page_url") or ""
            replacements[record.record_id] = record.model_copy(update={
                "abstract": abstract,
                "url": url,
                "provenance": _merge_provenance(record.provenance, record.source, record.source_db, "openalex_metadata"),
            })
        return replacements

    def _unresolved(self, record: CorpusPaperRecord, reason: str) -> None:
        self.diagnostics["unresolved_count"] = int(self.diagnostics["unresolved_count"]) + 1
        unresolved = self.diagnostics["unresolved"]
        if isinstance(unresolved, list) and len(unresolved) < 20:
            unresolved.append({"record_id": record.record_id, "doi": record.doi, "reason": reason})


class SemanticScholarMetadataEnricher:
    """Fill missing abstracts through exact DOI lookups in Semantic Scholar."""

    def __init__(
        self,
        *,
        request_timeout_seconds: float = 45.0,
        min_interval_seconds: float = 1.0,
        batch_size: int = 20,
        max_rate_limit_retries: int = 12,
        default_retry_seconds: float = 30.0,
    ):
        self.request_timeout_seconds = request_timeout_seconds
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self.batch_size = max(1, batch_size)
        self.max_rate_limit_retries = max(0, max_rate_limit_retries)
        self.default_retry_seconds = max(1.0, default_retry_seconds)
        self.diagnostics: dict[str, object] = {
            "looked_up": 0,
            "matched": 0,
            "abstracts_filled": 0,
            "rate_limited": False,
            "rate_limit_retries": 0,
            "unresolved_count": 0,
            "unresolved": [],
        }

    def enrich(
        self,
        records: list[CorpusPaperRecord],
        *,
        progress_callback: Callable[[int, int, int], None] | None = None,
        status_callback: Callable[[str], None] | None = None,
    ) -> list[CorpusPaperRecord]:
        """Return records with missing abstracts restored from DOI-matched metadata."""
        candidates = [record for record in records if (not record.abstract.strip() or not record.authors.strip()) and record.doi.strip()]
        replacements: dict[str, CorpusPaperRecord] = {}
        for offset in range(0, len(candidates), self.batch_size):
            batch = candidates[offset : offset + self.batch_size]
            retries = 0
            while True:
                batch_result = self._lookup_batch(batch)
                if batch_result is not None:
                    replacements.update(batch_result)
                    break
                if retries >= self.max_rate_limit_retries:
                    self.diagnostics["rate_limited"] = True
                    for record in batch:
                        self._unresolved(record, "HTTP 429 rate limit")
                    break
                retries += 1
                self.diagnostics["rate_limit_retries"] = int(self.diagnostics["rate_limit_retries"]) + 1
                wait_seconds = self._retry_after_seconds()
                if status_callback:
                    status_callback(f"Semantic Scholar returned HTTP 429; retrying the current batch in {wait_seconds:.0f}s.")
                time.sleep(wait_seconds)
            completed = offset + len(batch)
            if progress_callback:
                progress_callback(completed, len(candidates), int(self.diagnostics["abstracts_filled"]))
            if self.diagnostics["rate_limited"]:
                break
            if completed < len(candidates) and self.min_interval_seconds:
                time.sleep(self.min_interval_seconds)
        return [replacements.get(record.record_id, record) for record in records]

    def _lookup_batch(self, records: list[CorpusPaperRecord]) -> dict[str, CorpusPaperRecord] | None:
        self.diagnostics["looked_up"] = int(self.diagnostics["looked_up"]) + len(records)
        # Abstract completion talks to the same service as retrieval, so it must
        # present the same credential (header, never a query parameter).
        api_key = os.getenv("S2_API_KEY", "").strip()
        headers = {"x-api-key": api_key} if api_key else {}
        try:
            response = credential_safe_request(
                "POST",
                "https://api.semanticscholar.org/graph/v1/paper/batch",
                params={"fields": "title,abstract,authors,externalIds,openAccessPdf"},
                json={"ids": [f"DOI:{record.doi}" for record in records]},
                headers=headers,
                timeout=self.request_timeout_seconds,
            )
            if response.status_code == 429:
                self._last_retry_after = getattr(response, "headers", {}).get("Retry-After", "")
                return None
            response.raise_for_status()
            items = response.json()
            if not isinstance(items, list):
                raise ValueError("batch response is not a list")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if api_key:
                message = message.replace(api_key, "[redacted]")
            for record in records:
                self._unresolved(record, message)
            return {}

        by_doi = {
            _normalize_doi(str((item.get("externalIds") or {}).get("DOI") or "")): item
            for item in items
            if isinstance(item, dict)
        }
        replacements: dict[str, CorpusPaperRecord] = {}
        for record in records:
            item = by_doi.get(_normalize_doi(record.doi))
            abstract = " ".join(str((item or {}).get("abstract") or "").split())
            authors = "; ".join(
                str(author.get("name") or "").strip()
                for author in (item or {}).get("authors", [])
                if isinstance(author, dict) and str(author.get("name") or "").strip()
            )
            abstract_filled = not record.abstract.strip() and bool(abstract)
            authors_filled = not record.authors.strip() and bool(authors)
            if not abstract_filled and not authors_filled:
                self._unresolved(record, "no DOI-matched metadata")
                continue
            self.diagnostics["matched"] = int(self.diagnostics["matched"]) + 1
            if abstract_filled:
                self.diagnostics["abstracts_filled"] = int(self.diagnostics["abstracts_filled"]) + 1
            if authors_filled:
                self.diagnostics["authors_filled"] = int(self.diagnostics["authors_filled"]) + 1
            open_access = (item or {}).get("openAccessPdf") or {}
            replacements[record.record_id] = record.model_copy(update={
                "abstract": abstract[:2000] or record.abstract,
                "authors": record.authors or authors,
                "url": record.url or str(open_access.get("url") or ""),
                "provenance": _merge_provenance(
                    record.provenance, record.source, record.source_db, "semantic_scholar_metadata",
                ),
            })
        return replacements

    def _retry_after_seconds(self) -> float:
        try:
            return max(1.0, float(getattr(self, "_last_retry_after", "")))
        except (TypeError, ValueError):
            return self.default_retry_seconds

    def _unresolved(self, record: CorpusPaperRecord, reason: str) -> None:
        self.diagnostics["unresolved_count"] = int(self.diagnostics["unresolved_count"]) + 1
        unresolved = self.diagnostics["unresolved"]
        if isinstance(unresolved, list) and len(unresolved) < 100:
            unresolved.append({"record_id": record.record_id, "doi": record.doi, "reason": reason})


class PdfAbstractEnricher:
    """Complete missing screening evidence from publicly accessible paper PDFs."""

    def __init__(
        self,
        *,
        downloader: PdfDownloader | None = None,
        parser: ResearchPdfParser | None = None,
    ):
        self.downloader = downloader or PdfDownloader()
        self.parser = parser or ResearchPdfParser()
        self.diagnostics: dict[str, object] = {
            "records_considered": 0,
            "pdf_downloaded": 0,
            "pdf_parsed": 0,
            "abstracts_filled": 0,
            "unresolved_count": 0,
            "unresolved": [],
        }

    def enrich(
        self,
        records: list[CorpusPaperRecord],
        *,
        cache_dir: Path,
        progress_callback: Callable[[int, int, int, int], None] | None = None,
    ) -> list[CorpusPaperRecord]:
        """Persist PDF-backed abstracts and local paths for records lacking abstracts."""
        candidates = [record for record in records if not record.abstract.strip()]
        candidate_ids = {record.record_id for record in candidates}
        self.diagnostics["records_considered"] = len(candidates)
        if not candidates:
            return records

        downloads = self.downloader.resolve_many(candidates, cache_dir, len(candidates))
        self.diagnostics["pdf_downloaded"] = sum(item.success for item in downloads)
        parsed_by_id = {}
        for item in downloads:
            if not item.success or not item.file_path:
                self._unresolved(item.record_id, "full text unavailable")
                continue
            try:
                parsed_by_id[item.paper_id] = self.parser.parse(Path(item.file_path), item.paper_id, item.title)
                self.diagnostics["pdf_parsed"] = int(self.diagnostics["pdf_parsed"]) + 1
            except Exception as exc:
                self._unresolved(item.record_id, f"PDF parse failed: {type(exc).__name__}")

        download_by_id = {item.paper_id: item for item in downloads}
        updated: list[CorpusPaperRecord] = []
        total = len(candidates)
        completed = 0
        for record in records:
            if record.record_id not in candidate_ids:
                updated.append(record)
                continue
            completed += 1
            paper_id = _paper_id(record)
            download = download_by_id.get(paper_id)
            parsed = parsed_by_id.get(paper_id)
            changes: dict[str, str] = {}
            if download and download.file_path:
                changes["local_path"] = download.file_path
            abstract = _usable_pdf_abstract(parsed.abstract if parsed else "", record.title)
            if abstract:
                changes["abstract"] = abstract
                changes["provenance"] = _merge_provenance(
                    record.provenance, record.source, record.source_db, "pdf_abstract",
                )
                self.diagnostics["abstracts_filled"] = int(self.diagnostics["abstracts_filled"]) + 1
            elif download and download.success:
                self._unresolved(record.record_id, "PDF has no usable abstract")
            updated.append(record.model_copy(update=changes) if changes else record)
            if progress_callback:
                progress_callback(
                    completed,
                    total,
                    int(self.diagnostics["pdf_downloaded"]),
                    int(self.diagnostics["abstracts_filled"]),
                )
        return updated

    def _unresolved(self, record_id: str, reason: str) -> None:
        self.diagnostics["unresolved_count"] = int(self.diagnostics["unresolved_count"]) + 1
        unresolved = self.diagnostics["unresolved"]
        if isinstance(unresolved, list) and len(unresolved) < 100:
            unresolved.append({"record_id": record_id, "reason": reason})


class LandingPageAbstractEnricher:
    """Recover abstract metadata exposed by a paper's public landing page."""

    def __init__(self, *, request_timeout_seconds: float = 20.0, min_interval_seconds: float = 0.25):
        self.request_timeout_seconds = request_timeout_seconds
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 novelty-eva/0.1", "Accept": "text/html,application/xhtml+xml"})
        self.diagnostics: dict[str, object] = {
            "looked_up": 0,
            "abstracts_filled": 0,
            "unresolved_count": 0,
            "unresolved": [],
        }

    def enrich(
        self,
        records: list[CorpusPaperRecord],
        *,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ) -> list[CorpusPaperRecord]:
        candidates = [record for record in records if not record.abstract.strip()]
        replacements: dict[str, CorpusPaperRecord] = {}
        for index, record in enumerate(candidates, start=1):
            replacement = self._lookup(record)
            if replacement:
                replacements[record.record_id] = replacement
            if progress_callback:
                progress_callback(index, len(candidates), int(self.diagnostics["abstracts_filled"]))
            if index < len(candidates) and self.min_interval_seconds:
                time.sleep(self.min_interval_seconds)
        return [replacements.get(record.record_id, record) for record in records]

    def _lookup(self, record: CorpusPaperRecord) -> CorpusPaperRecord | None:
        self.diagnostics["looked_up"] = int(self.diagnostics["looked_up"]) + 1
        url = record.url or (f"https://doi.org/{record.doi}" if record.doi else "")
        if not url:
            self._unresolved(record, "no landing-page URL")
            return None
        try:
            response = self.session.get(url, timeout=self.request_timeout_seconds, allow_redirects=True)
            response.raise_for_status()
            abstract = _landing_page_abstract(response.text)
        except Exception as exc:
            self._unresolved(record, f"{type(exc).__name__}: {exc}")
            return None
        if not _usable_pdf_abstract(abstract, record.title):
            self._unresolved(record, "landing page has no usable abstract")
            return None
        self.diagnostics["abstracts_filled"] = int(self.diagnostics["abstracts_filled"]) + 1
        return record.model_copy(update={
            "abstract": abstract[:2000],
            "provenance": _merge_provenance(record.provenance, record.source, record.source_db, "landing_page_abstract"),
        })

    def _unresolved(self, record: CorpusPaperRecord, reason: str) -> None:
        self.diagnostics["unresolved_count"] = int(self.diagnostics["unresolved_count"]) + 1
        unresolved = self.diagnostics["unresolved"]
        if isinstance(unresolved, list) and len(unresolved) < 100:
            unresolved.append({"record_id": record.record_id, "url": record.url, "reason": reason})


def openalex_abstract(inverted_index: object) -> str:
    """Restore ordered abstract text from OpenAlex's inverted-index encoding."""
    if not isinstance(inverted_index, dict):
        return ""
    positions = [
        (position, token)
        for token, indexes in inverted_index.items()
        if isinstance(token, str) and isinstance(indexes, list)
        for position in indexes
        if isinstance(position, int)
    ]
    return " ".join(token for _position, token in sorted(positions))


def _merge_provenance(*values: str) -> str:
    sources = {item.strip() for value in values for item in value.split(";") if item.strip()}
    return ";".join(sorted(sources))


def _normalize_doi(value: object) -> str:
    return str(value or "").strip().casefold().removeprefix("https://doi.org/").removeprefix("doi:")


def _paper_id(record: CorpusPaperRecord) -> str:
    import re

    return re.sub(r"[^a-zA-Z0-9]+", "_", record.paper_id or record.record_id).strip("_").casefold() or "paper"


def _usable_pdf_abstract(value: str, title: str) -> str:
    text = " ".join(value.split())
    if len(text) < 160:
        return ""
    if text.casefold() == " ".join(title.split()).casefold():
        return ""
    return text[:2000]


def _landing_page_abstract(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for attributes in (
        {"name": "citation_abstract"},
        {"name": "dc.description"},
        {"property": "og:description"},
        {"name": "description"},
    ):
        meta = soup.find("meta", attrs=attributes)
        content = str(meta.get("content") or "").strip() if meta else ""
        if content:
            return " ".join(content.split())
    for selector in (".abstract", "#abstract", "[data-title='Abstract']"):
        node = soup.select_one(selector)
        text = " ".join(node.get_text(" ", strip=True).split()) if node else ""
        if text:
            return text
    main = soup.select_one("main, article")
    if main:
        paragraphs = [" ".join(node.get_text(" ", strip=True).split()) for node in main.find_all("p")]
        body = [text for text in paragraphs if _looks_like_abstract_paragraph(text)]
        if body:
            return " ".join(body[:2])
    return ""


def _looks_like_abstract_paragraph(text: str) -> bool:
    if len(text) < 120 or len(text) > 1800:
        return False
    words = text.casefold().split()
    first_words = set(words[:12])
    if "abstract" in first_words or "introduction" in first_words:
        return False
    author_markers = sum(token.endswith(",") for token in words[:30])
    if author_markers >= 4 or text.count(";") >= 3:
        return False
    return any(marker in f" {text.casefold()} " for marker in (" we ", " this paper ", " we propose ", " we present "))
