"""Metadata retrieval and bibliographic normalization for taxonomy spaces."""

from __future__ import annotations

import csv
import hashlib
import os
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Mapping

import requests

from novelty_eva.research.metadata import openalex_abstract
from novelty_eva.schemas.research import CorpusPaperRecord
from novelty_eva.utils.http import credential_safe_request


class CorpusSearchService:
    """Retrieve paper metadata from the configured public scholarly sources."""

    S2_FIELDS = "title,authors,year,externalIds,abstract,venue,openAccessPdf,paperId,url"
    ARXIV_PAGE_SIZE = 100
    ARXIV_ALLOWED_CATEGORY_PREFIXES = ("cs.",)
    RETRYABLE_HTTP_STATUS_CODES = {408, 429, 500, 502, 503, 504}

    def __init__(
        self,
        request_timeout_seconds: float = 20.0,
        openalex_min_interval_seconds: float = 1.0,
        semantic_scholar_min_interval_seconds: float = 3.0,
        arxiv_min_interval_seconds: float = 3.0,
        max_http_retries: int = 3,
        retry_base_seconds: float = 3.0,
        progress_callback: Callable[[str, dict[str, object]], None] | None = None,
    ):
        self.diagnostics: list[dict[str, object]] = []
        # Raw backend entry counts per (source, query), before local lexical or
        # category filters.  Kept separate from retained-record diagnostics so a
        # repeated paper returned by several queries is never counted as a
        # unique paper.
        self._last_returned: dict[tuple[str, str], int] = {}
        self.request_timeout_seconds = request_timeout_seconds
        self.openalex_min_interval_seconds = openalex_min_interval_seconds
        self.semantic_scholar_min_interval_seconds = semantic_scholar_min_interval_seconds
        self.arxiv_min_interval_seconds = arxiv_min_interval_seconds
        self.max_http_retries = max(0, max_http_retries)
        self.retry_base_seconds = max(0.0, retry_base_seconds)
        self.progress_callback = progress_callback
        self._next_request_at: dict[str, float] = {
            "openalex": 0.0,
            "semantic_scholar": 0.0,
            "arxiv": 0.0,
            "ieee": 0.0,
        }

    def search(
        self,
        query: str,
        databases: list[str],
        start_year: int,
        end_year: int,
        max_results: int,
        source_queries: dict[str, str] | None = None,
        source_max_results: dict[str, int] | None = None,
        source_query_groups: dict[str, tuple[tuple[str, ...], ...]] | None = None,
    ) -> list[CorpusPaperRecord]:
        """Search each source and retain records aligned with planned topic groups."""
        source_records: list[list[CorpusPaperRecord]] = []
        for database in databases:
            query_for_source = (source_queries or {}).get(database, query)
            max_results_for_source = (source_max_results or {}).get(database, max_results)
            if database == "openalex":
                records = self.search_openalex(query_for_source, start_year, end_year, max_results_for_source)
            elif database == "semantic_scholar":
                records = self.search_semantic_scholar(query_for_source, start_year, end_year, max_results_for_source)
            elif database == "arxiv":
                records = self.search_arxiv(query_for_source, start_year, end_year, max_results_for_source)
            elif database == "ieee":
                records = self.search_ieee(query_for_source, start_year, end_year, max_results_for_source)
            else:
                self._record_diagnostic(database, query_for_source, 0, "unsupported database")
                continue
            returned = self._last_returned.get((database, query_for_source), len(records))
            source_filtered = len(records)
            records = self._retain_query_aligned_records(
                records,
                (source_query_groups or {}).get(database, ()),
            )
            # Keep records compatible with legacy readers: the count retained after local term filtering.
            # New fields separately record service-returned and source-filtered counts.
            self._record_diagnostic(
                database, query_for_source, len(records), "",
                returned_records=returned, source_filtered_records=source_filtered,
            )
            self._emit_progress("source_completed", {
                "source": database,
                "query": query_for_source,
                "returned": returned,
                "source_filtered": source_filtered,
                "records": len(records),
            })
            source_records.append(records)
        merged: list[CorpusPaperRecord] = []
        aggregate_limit = None if source_max_results else max_results
        for index in range(max((len(records) for records in source_records), default=0)):
            for records in source_records:
                if index < len(records):
                    merged.append(records[index])
                    if aggregate_limit and len(merged) >= aggregate_limit:
                        return merged
        return merged

    @staticmethod
    def _retain_query_aligned_records(
        records: list[CorpusPaperRecord],
        query_groups: tuple[tuple[str, ...], ...],
    ) -> list[CorpusPaperRecord]:
        """Require evidence for every planned concept group in title or abstract.

        Search engines use different ranking and Boolean semantics. This shared
        lexical check prevents a broad backend interpretation from admitting a
        record that covers only an incidental fragment of the planned topic.
        """
        if not query_groups:
            return records
        retained: list[CorpusPaperRecord] = []
        for record in records:
            text = " ".join((record.title, record.abstract)).casefold()
            tokens = set(re.findall(r"[a-z0-9][a-z0-9+-]*", text))
            if all(any(term.casefold() in tokens for term in group) for group in query_groups):
                retained.append(record)
        return retained

    @staticmethod
    def _redact(message: str, *secrets: str) -> str:
        """Keep credential values out of diagnostics and error strings.

        ``requests`` exceptions embed the full request URL, so a key carried as
        a query parameter (IEEE ``apikey``) would otherwise reach diagnostic
        files and progress events unchanged."""
        text = f"{message}"
        for secret in secrets:
            if secret:
                text = text.replace(secret, "[redacted]")
        return text

    def search_openalex(self, query: str, start_year: int, end_year: int, max_results: int) -> list[CorpusPaperRecord]:
        api_key = os.getenv("OPENALEX_API_KEY", "").strip()
        params = {
            "search": query,
            "filter": f"from_publication_date:{start_year}-01-01,to_publication_date:{end_year}-12-31",
            "per-page": min(max_results, 200),
            "select": "id,title,publication_year,doi,abstract_inverted_index,primary_location,open_access,authorships",
        }
        try:
            # OpenAlex accepts the key as a Bearer header; keeping it out of the
            # URL means redirect/error text can never carry it.
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
            response = self._request_get("openalex", "https://api.openalex.org/works", params=params, headers=headers)
            payload = response.json()
            if not isinstance(payload.get("results"), list):
                raise ValueError("OpenAlex response has no results list")
        except Exception as exc:
            self._record_diagnostic("openalex", query, 0, self._redact(f"{type(exc).__name__}: {exc}", api_key))
            return []
        retrieved_count = len(payload["results"])
        self._last_returned[("openalex", query)] = retrieved_count
        records: list[CorpusPaperRecord] = []
        for index, item in enumerate(payload.get("results", []), start=1):
            location = item.get("primary_location") or {}
            source = location.get("source") or {}
            authors = "; ".join(
                (item.get("author") or {}).get("display_name", "")
                for item in item.get("authorships") or []
                if (item.get("author") or {}).get("display_name")
            )
            record = CorpusPaperRecord(
                record_id=f"openalex_{index:04d}",
                paper_id=str(item.get("id") or "").rsplit("/", 1)[-1] or None,
                title=_clean_title(item.get("title")) or "untitled paper",
                authors=authors,
                year=_to_year(item.get("publication_year")),
                doi=_clean_doi(item.get("doi")),
                abstract=openalex_abstract(item.get("abstract_inverted_index")),
                venue=source.get("display_name") or "",
                url=(item.get("open_access") or {}).get("oa_url") or location.get("landing_page_url") or item.get("doi") or "",
                source_db="openalex",
            )
            records.append(record)
        self._emit_progress("source_records_received", {
            "source": "openalex",
            "query": query,
            "retrieved": retrieved_count,
            "retained": len(records),
        })
        return records

    def search_semantic_scholar(self, query: str, start_year: int, end_year: int, max_results: int) -> list[CorpusPaperRecord]:
        api_key = os.getenv("S2_API_KEY", "").strip()
        headers = {"x-api-key": api_key} if api_key else {}
        params = {"query": query, "fields": self.S2_FIELDS, "limit": min(max_results, 100), "year": f"{start_year}-{end_year}"}
        try:
            response = self._request_get("semantic_scholar", "https://api.semanticscholar.org/graph/v1/paper/search", params=params, headers=headers)
            payload = response.json()
        except Exception as exc:
            self._record_diagnostic("semantic_scholar", query, 0, self._redact(f"{type(exc).__name__}: {exc}", api_key))
            return []
        self._last_returned[("semantic_scholar", query)] = len(payload.get("data", []))
        return [
            CorpusPaperRecord(
                record_id=f"semantic_scholar_{index:04d}",
                paper_id=item.get("paperId"),
                title=_clean_title(item.get("title")) or "untitled paper",
                authors="; ".join(author.get("name", "") for author in item.get("authors") or []),
                year=_to_year(item.get("year")),
                doi=_clean_doi((item.get("externalIds") or {}).get("DOI")),
                abstract=item.get("abstract") or "",
                venue=item.get("venue") or "",
                url=((item.get("openAccessPdf") or {}).get("url") or item.get("url") or ""),
                source_db="semantic_scholar",
            )
            for index, item in enumerate(payload.get("data", []), start=1)
        ]

    def search_arxiv(self, query: str, start_year: int, end_year: int, max_results: int) -> list[CorpusPaperRecord]:
        namespace = {"atom": "http://www.w3.org/2005/Atom"}
        records: list[CorpusPaperRecord] = []
        expression = query if re.search(r"\b(?:ti|abs|all|cat):", query) else "all:" + " AND all:".join(re.findall(r"[A-Za-z0-9_-]+", query))
        retrieved_count = 0
        returned_count = 0
        for start in range(0, max_results, self.ARXIV_PAGE_SIZE):
            page_size = min(self.ARXIV_PAGE_SIZE, max_results - start)
            params = {"search_query": expression, "start": start, "max_results": page_size, "sortBy": "relevance", "sortOrder": "descending"}
            try:
                response = self._request_get(
                    "arxiv",
                    "https://export.arxiv.org/api/query",
                    params=params,
                    headers={"User-Agent": "novelty-eva/2.0"},
                    timeout_seconds=max(self.request_timeout_seconds, 30.0),
                )
                root = ET.fromstring(response.text)
            except Exception as exc:
                self._record_diagnostic("arxiv", expression, len(records), f"{type(exc).__name__}: {exc}")
                break
            entries = root.findall("atom:entry", namespace)
            returned_count += len(entries)
            for entry in entries:
                categories = [item.get("term", "").casefold() for item in entry.findall("atom:category", namespace)]
                if not any(category.startswith(self.ARXIV_ALLOWED_CATEGORY_PREFIXES) for category in categories):
                    continue
                retrieved_count += 1
                year = _to_year(_xml_text(entry, "atom:published", namespace))
                if year is not None and not start_year <= year <= end_year:
                    continue
                entry_id = _xml_text(entry, "atom:id", namespace)
                pdf_url = next((link.get("href", "") for link in entry.findall("atom:link", namespace) if link.get("title") == "pdf"), "")
                record = CorpusPaperRecord(
                    record_id=f"arxiv_{retrieved_count:04d}", paper_id=entry_id.rsplit("/", 1)[-1] or None,
                    title=_clean_title(_xml_text(entry, "atom:title", namespace)) or "untitled arXiv paper",
                    authors="; ".join(_xml_text(author, "atom:name", namespace) for author in entry.findall("atom:author", namespace)),
                    year=year, abstract=" ".join(_xml_text(entry, "atom:summary", namespace).split()), venue="arXiv",
                    url=pdf_url or entry_id, source_db="arxiv",
                )
                records.append(record)
            if len(entries) < page_size:
                break
        self._last_returned[("arxiv", expression)] = returned_count
        self._emit_progress("source_records_received", {
            "source": "arxiv",
            "query": expression,
            "returned": returned_count,
            "retrieved": retrieved_count,
            "retained": len(records),
        })
        return records

    def search_ieee(self, query: str, start_year: int, end_year: int, max_results: int) -> list[CorpusPaperRecord]:
        api_key = os.getenv("IEEE_API_KEY", "").strip()
        if not api_key:
            self._record_diagnostic("ieee", query, 0, "IEEE_API_KEY is not configured")
            return []
        # IEEE only documents the apikey query parameter; the key therefore
        # lives in the URL, so every diagnostic string is redacted and the
        # shared request helper strips it from any cross-host redirect hop.
        params = {"apikey": api_key, "format": "json", "querytext": query, "start_year": start_year, "end_year": end_year, "max_records": min(max_results, 200)}
        try:
            response = self._request_get("ieee", "https://ieeexploreapi.ieee.org/api/v1/search/articles", params=params)
            payload = response.json()
            if not isinstance(payload.get("articles"), list):
                raise ValueError("IEEE response has no articles list")
        except Exception as exc:
            self._record_diagnostic("ieee", query, 0, self._redact(f"{type(exc).__name__}: {exc}", api_key))
            return []
        self._last_returned[("ieee", query)] = len(payload.get("articles", []))
        return [CorpusPaperRecord(record_id=f"ieee_{index:04d}", title=_clean_title(item.get("title")) or "untitled paper", authors=item.get("authors", {}).get("authors", ""), year=_to_year(item.get("publication_year")), doi=_clean_doi(item.get("doi")), abstract=item.get("abstract") or "", venue=item.get("publication_title") or "", url=item.get("pdf_url") or item.get("html_url") or "", source_db="ieee") for index, item in enumerate(payload.get("articles", []), start=1)]

    def _wait(self, source: str, interval: float) -> None:
        wait_seconds = self._next_request_at[source] - time.monotonic()
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        self._next_request_at[source] = time.monotonic() + interval

    def _request_get(
        self,
        source: str,
        url: str,
        *,
        params: Mapping[str, object],
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float | None = None,
    ):
        """Issue one public-source request with source-aware pacing and retries."""
        interval = {
            "openalex": self.openalex_min_interval_seconds,
            "semantic_scholar": self.semantic_scholar_min_interval_seconds,
            "arxiv": self.arxiv_min_interval_seconds,
            "ieee": 0.0,
        }.get(source, 0.0)
        self._wait(source, interval)
        for attempt in range(self.max_http_retries + 1):
            # OpenAlex/S2 keys travel in headers and IEEE's key in the query
            # string; redirects are followed hop by hop and credentials are
            # stripped from any cross-host hop instead of being replayed.
            response = credential_safe_request(
                "GET",
                url,
                params=params,
                headers=dict(headers or {}),
                timeout=timeout_seconds or self.request_timeout_seconds,
            )
            status_code = getattr(response, "status_code", 200)
            if status_code not in self.RETRYABLE_HTTP_STATUS_CODES or attempt >= self.max_http_retries:
                response.raise_for_status()
                return response
            delay_seconds = self._retry_delay_seconds(response, attempt)
            self._emit_progress("source_retry_scheduled", {
                "source": source,
                "attempt": attempt + 1,
                "max_retries": self.max_http_retries,
                "status_code": status_code,
                "delay_seconds": delay_seconds,
            })
            time.sleep(delay_seconds)
        raise RuntimeError("unreachable request retry state")

    def _retry_delay_seconds(self, response, attempt: int) -> float:
        retry_after = getattr(response, "headers", {}).get("Retry-After", "")
        try:
            return max(0.0, float(retry_after))
        except (TypeError, ValueError):
            return self.retry_base_seconds * (2 ** attempt)

    def _record_diagnostic(
        self,
        database: str,
        query: str,
        records: int,
        error: str,
        *,
        returned_records: int | None = None,
        source_filtered_records: int | None = None,
    ) -> None:
        self.diagnostics.append({
            "database": database,
            "query": query,
            # Legacy field: local term-filtered retained count.
            "records": records,
            "returned_records": returned_records if returned_records is not None else records,
            "source_filtered_records": source_filtered_records if source_filtered_records is not None else records,
            "error": error,
        })

    def set_progress_callback(self, callback: Callable[[str, dict[str, object]], None] | None) -> None:
        self.progress_callback = callback

    def _emit_progress(self, event: str, payload: dict[str, object]) -> None:
        if self.progress_callback:
            self.progress_callback(event, payload)


class RecordNormalizer:
    """Normalize and de-duplicate search, seed, and manually supplied records."""

    FIELDS = ["record_id", "paper_id", "title", "authors", "year", "doi", "abstract", "venue", "url", "source_db", "local_path", "source", "provenance", "screening_status", "screening_reason", "screening_evidence", "screening_task_evidence", "screening_primary_task", "screening_primary_contribution", "screening_claim_form", "screening_intervention_target", "screening_operating_context", "screening_generality_claim", "screening_scope_relation", "screening_scope_claim_basis", "screening_scope_claim_evidence", "screening_confidence", "screening_reviewed", "screening_relevance_tier", "screening_contribution_role", "screening_coverage_topics", "screening_publication_evidence", "screening_reference_value"]

    def from_csv(self, path: Path) -> list[CorpusPaperRecord]:
        rows: list[CorpusPaperRecord] = []
        with Path(path).open(newline="", encoding="utf-8") as handle:
            for index, row in enumerate(csv.DictReader(handle), start=1):
                title = _clean_title(row.get("title"))
                if not title:
                    continue
                source = row.get("source") or "csv"
                rows.append(CorpusPaperRecord(
                    record_id=row.get("record_id") or row.get("paper_id") or f"csv_{index:04d}",
                    paper_id=row.get("paper_id") or None,
                    title=title,
                    authors=row.get("authors", ""),
                    year=_to_year(row.get("year")),
                    doi=_clean_doi(row.get("doi")),
                    abstract=row.get("abstract", ""),
                    venue=row.get("venue", ""),
                    url=row.get("url", ""),
                    source_db=row.get("source_db") or source,
                    local_path=row.get("local_path") or None,
                    source=source,
                    provenance=row.get("provenance") or source,
                    screening_status=row.get("screening_status") or "unreviewed",
                    screening_reason=row.get("screening_reason") or "",
                    screening_evidence=row.get("screening_evidence") or "",
                    screening_task_evidence=row.get("screening_task_evidence") or "",
                    screening_primary_task=row.get("screening_primary_task") or "",
                    screening_primary_contribution=row.get("screening_primary_contribution") or "",
                    screening_claim_form=row.get("screening_claim_form") or "",
                    screening_intervention_target=row.get("screening_intervention_target") or "",
                    screening_operating_context=row.get("screening_operating_context") or "",
                    screening_generality_claim=row.get("screening_generality_claim") or "",
                    screening_scope_relation=row.get("screening_scope_relation") or "",
                    screening_scope_claim_basis=row.get("screening_scope_claim_basis") or "",
                    screening_scope_claim_evidence=row.get("screening_scope_claim_evidence") or "",
                    screening_confidence=_to_float(row.get("screening_confidence")),
                    screening_reviewed=_to_bool(row.get("screening_reviewed")),
                    screening_relevance_tier=row.get("screening_relevance_tier") or "",
                    screening_contribution_role=row.get("screening_contribution_role") or "",
                    screening_coverage_topics=row.get("screening_coverage_topics") or "",
                    screening_publication_evidence=row.get("screening_publication_evidence") or "",
                    screening_reference_value=row.get("screening_reference_value") or "",
                ))
        return rows

    def normalize(
        self,
        records: Iterable[CorpusPaperRecord],
        title_threshold: float = 0.88,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ) -> list[CorpusPaperRecord]:
        source_records = list(records)
        total = len(source_records)
        progress_interval = max(1, total // 20) if total else 1
        deduplicated: list[CorpusPaperRecord] = []
        doi_index: dict[str, int] = {}
        exact_title_index: dict[str, list[int]] = {}
        title_token_index: dict[str, set[int]] = {}
        for index, record in enumerate(source_records, start=1):
            normalized = record.model_copy(update={
                "title": _clean_title(record.title),
                "doi": _clean_doi(record.doi),
                "provenance": _merge_provenance(record.provenance, record.source, record.source_db),
            })
            duplicate_index = self._find_duplicate_index(
                normalized,
                deduplicated,
                doi_index,
                exact_title_index,
                title_token_index,
                title_threshold,
            )
            if duplicate_index is None:
                deduplicated.append(normalized)
                duplicate_index = len(deduplicated) - 1
            else:
                deduplicated[duplicate_index] = _merge_duplicate_records(deduplicated[duplicate_index], normalized)
            self._index_record(
                normalized,
                duplicate_index,
                doi_index,
                exact_title_index,
                title_token_index,
            )
            if progress_callback and (index % progress_interval == 0 or index == total):
                progress_callback(index, total, len(deduplicated))
        return _ensure_unique_record_ids(deduplicated)

    @staticmethod
    def _find_duplicate_index(
        record: CorpusPaperRecord,
        records: list[CorpusPaperRecord],
        doi_index: dict[str, int],
        exact_title_index: dict[str, list[int]],
        title_token_index: dict[str, set[int]],
        title_threshold: float,
    ) -> int | None:
        candidate_indices: set[int] = set()
        if record.doi and record.doi in doi_index:
            candidate_indices.add(doi_index[record.doi])
        title_key = _title_key(record.title)
        candidate_indices.update(exact_title_index.get(title_key, []))
        if not record.doi:
            token_candidates = [title_token_index.get(token, set()) for token in _title_tokens(record.title)]
            if token_candidates:
                candidate_indices.update(min(token_candidates, key=len))
        for candidate_index in sorted(candidate_indices):
            if _same_bibliographic_work(records[candidate_index], record, title_threshold):
                return candidate_index
        return None

    @staticmethod
    def _index_record(
        record: CorpusPaperRecord,
        index: int,
        doi_index: dict[str, int],
        exact_title_index: dict[str, list[int]],
        title_token_index: dict[str, set[int]],
    ) -> None:
        if record.doi:
            doi_index[record.doi] = index
        exact_title_index.setdefault(_title_key(record.title), []).append(index)
        for token in _title_tokens(record.title):
            title_token_index.setdefault(token, set()).add(index)

    def write_csv(self, records: list[CorpusPaperRecord], path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDS)
            writer.writeheader()
            writer.writerows(record.model_dump(mode="json") for record in records)
        return path

    def apply_authoritative_updates(
        self,
        records: list[CorpusPaperRecord],
        updates: list[CorpusPaperRecord],
    ) -> list[CorpusPaperRecord]:
        """Apply reviewed metadata updates and normalize newly curated records.

        Updates are keyed by stable record IDs.  A reviewed update may fill any
        metadata field, while its provenance is always added to the existing
        acquisition chain.  New record IDs are normalized with the base corpus
        so a separately curated publication cannot create a duplicate object.
        """
        base_ids = {record.record_id for record in records}
        update_ids = [record.record_id for record in updates]
        if len(update_ids) != len(set(update_ids)):
            raise ValueError("authoritative updates contain duplicate record_id values")
        by_id = {record.record_id: record for record in updates}
        revised: list[CorpusPaperRecord] = []
        for record in records:
            update = by_id.get(record.record_id)
            if update is None:
                revised.append(record)
                continue
            if _clean_title(update.title) != _clean_title(record.title):
                raise ValueError(f"title mismatch for reviewed record {record.record_id}")
            revised.append(_overlay_reviewed_metadata(record, update))
        additions = [record for record in updates if record.record_id not in base_ids]
        return self.normalize([*revised, *additions])


def _clean_title(value: object) -> str:
    return " ".join(str(value or "").split())


def _title_key(value: str) -> str:
    return _clean_title(value).casefold()


def _title_tokens(value: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9][A-Za-z0-9+-]{1,}", value.casefold()))


def _ensure_unique_record_ids(records: list[CorpusPaperRecord]) -> list[CorpusPaperRecord]:
    used_ids: set[str] = set()
    unique_records: list[CorpusPaperRecord] = []
    for position, record in enumerate(records, start=1):
        record_id = record.record_id.strip() or f"record_{position:04d}"
        if record_id in used_ids:
            record_id = _stable_record_id(record)
            suffix = 2
            while record_id in used_ids:
                record_id = f"{_stable_record_id(record)}_{suffix}"
                suffix += 1
        used_ids.add(record_id)
        unique_records.append(record.model_copy(update={"record_id": record_id}))
    return unique_records


def _stable_record_id(record: CorpusPaperRecord) -> str:
    identity = "\x1f".join([
        record.doi.casefold(),
        (record.paper_id or "").casefold(),
        record.url.casefold(),
        _title_key(record.title),
        str(record.year or ""),
        record.authors.casefold(),
    ])
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return f"record_{digest}"


def _clean_doi(value: object) -> str:
    return str(value or "").strip().casefold().removeprefix("https://doi.org/").removeprefix("doi:")


def _to_year(value: object) -> int | None:
    match = re.search(r"(?:18|19|20)\d{2}", str(value or ""))
    return int(match.group()) if match else None


def _to_float(value: object) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _to_bool(value: object) -> bool:
    return str(value or "").strip().casefold() in {"1", "true", "yes"}


def _title_similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, left.casefold(), right.casefold()).ratio()


def _same_bibliographic_work(
    existing: CorpusPaperRecord,
    candidate: CorpusPaperRecord,
    title_threshold: float,
) -> bool:
    if existing.doi and existing.doi == candidate.doi:
        return True
    similarity = _title_similarity(existing.title, candidate.title)
    if not existing.doi and not candidate.doi:
        return similarity >= title_threshold
    if similarity < 0.995 or not _publication_years_compatible(existing, candidate):
        return False
    if not existing.doi or not candidate.doi:
        return True
    if _is_preprint_doi(existing.doi) or _is_preprint_doi(candidate.doi):
        return True
    return existing.year == candidate.year


def _publication_years_compatible(left: CorpusPaperRecord, right: CorpusPaperRecord) -> bool:
    if left.year is None or right.year is None:
        return True
    max_gap = 4 if _is_preprint_record(left) or _is_preprint_record(right) else 2
    return abs(left.year - right.year) <= max_gap


def _is_preprint_doi(doi: str) -> bool:
    return doi.casefold().startswith("10.48550/arxiv.")


def _is_preprint_record(record: CorpusPaperRecord) -> bool:
    return _is_preprint_doi(record.doi) or "arxiv" in record.source_db.casefold() or "arxiv.org" in record.url.casefold()


def _merge_duplicate_records(existing: CorpusPaperRecord, candidate: CorpusPaperRecord) -> CorpusPaperRecord:
    """Keep the strongest metadata while retaining every acquisition source."""
    preferred, alternate = (candidate, existing) if _record_quality(candidate) > _record_quality(existing) else (existing, candidate)
    return preferred.model_copy(update={
        "record_id": existing.record_id,
        "paper_id": preferred.paper_id or alternate.paper_id,
        "authors": preferred.authors or alternate.authors,
        "year": preferred.year or alternate.year,
        "doi": _preferred_doi(preferred.doi, alternate.doi),
        "abstract": preferred.abstract or alternate.abstract,
        "venue": preferred.venue or alternate.venue,
        "url": preferred.url or alternate.url,
        "source": _preferred_source(existing.source, candidate.source),
        "provenance": _merge_provenance(existing.provenance, candidate.provenance, existing.source, candidate.source),
    })


def _preferred_doi(primary: str, secondary: str) -> str:
    if primary and not _is_preprint_doi(primary):
        return primary
    if secondary and not _is_preprint_doi(secondary):
        return secondary
    return primary or secondary


def _overlay_reviewed_metadata(existing: CorpusPaperRecord, update: CorpusPaperRecord) -> CorpusPaperRecord:
    fields = ("paper_id", "authors", "year", "doi", "abstract", "venue", "url", "source_db", "local_path")
    values = {field: getattr(update, field) or getattr(existing, field) for field in fields}
    return existing.model_copy(update={
        **values,
        "provenance": _merge_provenance(existing.provenance, update.provenance, update.source_db, "reviewed_metadata"),
        "screening_status": update.screening_status or existing.screening_status,
        "screening_reason": update.screening_reason or existing.screening_reason,
        "screening_evidence": update.screening_evidence or existing.screening_evidence,
        "screening_task_evidence": update.screening_task_evidence or existing.screening_task_evidence,
        "screening_primary_task": update.screening_primary_task or existing.screening_primary_task,
        "screening_primary_contribution": update.screening_primary_contribution or existing.screening_primary_contribution,
        "screening_claim_form": update.screening_claim_form or existing.screening_claim_form,
        "screening_intervention_target": update.screening_intervention_target or existing.screening_intervention_target,
        "screening_operating_context": update.screening_operating_context or existing.screening_operating_context,
        "screening_generality_claim": update.screening_generality_claim or existing.screening_generality_claim,
        "screening_scope_relation": update.screening_scope_relation or existing.screening_scope_relation,
        "screening_scope_claim_basis": update.screening_scope_claim_basis or existing.screening_scope_claim_basis,
        "screening_scope_claim_evidence": update.screening_scope_claim_evidence or existing.screening_scope_claim_evidence,
        "screening_confidence": update.screening_confidence or existing.screening_confidence,
        "screening_reviewed": update.screening_reviewed or existing.screening_reviewed,
        "screening_relevance_tier": update.screening_relevance_tier or existing.screening_relevance_tier,
        "screening_contribution_role": update.screening_contribution_role or existing.screening_contribution_role,
        "screening_coverage_topics": update.screening_coverage_topics or existing.screening_coverage_topics,
        "screening_publication_evidence": update.screening_publication_evidence or existing.screening_publication_evidence,
        "screening_reference_value": update.screening_reference_value or existing.screening_reference_value,
    })


def _record_quality(record: CorpusPaperRecord) -> int:
    return sum(bool(value) for value in (record.abstract, record.url, record.doi, record.authors, record.venue, record.local_path))


def _preferred_source(left: str, right: str) -> str:
    rank = {"manual": 3, "local": 2, "seed": 1}
    return left if rank.get(left, 0) >= rank.get(right, 0) else right


def _merge_provenance(*values: str) -> str:
    sources = {item.strip() for value in values for item in value.split(";") if item.strip()}
    return ";".join(sorted(sources))


def _xml_text(element, path: str, namespace: dict[str, str]) -> str:
    child = element.find(path, namespace)
    return (child.text or "").strip() if child is not None else ""
