"""PDF download helpers adapted from the PRISMA workflow."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote, urljoin, urlparse

import requests

from novelty_eva.schemas.research import CorpusPaperRecord, DownloadedPaper
from novelty_eva.utils.http import credential_safe_request


PDF_MAGIC = b"%PDF"


class PdfDownloader:
    """Download open-access PDFs without Sci-Hub fallback."""

    def __init__(
        self,
        unpaywall_email: str | None = None,
        delay: float = 0.35,
        timeout_seconds: float = 12.0,
    ):
        self.unpaywall_email = unpaywall_email or ""
        self.delay = delay
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 novelty-eva/0.1",
            "Accept": "application/pdf,text/html,*/*;q=0.9",
        })

    def resolve_many(
        self,
        records: list[CorpusPaperRecord],
        output_dir: Path,
        max_papers: int,
        progress_callback: Callable[[int, int, DownloadedPaper], None] | None = None,
    ) -> list[DownloadedPaper]:
        """Resolve local paths and download PDFs for selected records."""
        output_dir.mkdir(parents=True, exist_ok=True)
        results: list[DownloadedPaper] = []
        selected = records[:max_papers]
        total = len(selected)
        progress_interval = max(1, total // 20) if total else 1
        for index, record in enumerate(selected, start=1):
            if record.local_path and Path(record.local_path).exists() and _is_valid_pdf(Path(record.local_path)):
                paper_id = _paper_id(record)
                result = DownloadedPaper(
                    record_id=record.record_id,
                    paper_id=paper_id,
                    title=record.title,
                    success=True,
                    method="local_path",
                    file_path=record.local_path,
                )
            else:
                result = self.download(record, output_dir)
            results.append(result)
            if progress_callback and (index % progress_interval == 0 or index == total):
                progress_callback(index, total, result)
        return results

    def download(self, record: CorpusPaperRecord, output_dir: Path) -> DownloadedPaper:
        """Try open-access download strategies in priority order."""
        paper_id = _paper_id(record)
        dest = output_dir / f"{paper_id}.pdf"
        for cached_path in _cached_pdf_paths(record, output_dir, dest):
            if _is_valid_pdf(cached_path):
                return DownloadedPaper(
                    record_id=record.record_id,
                    paper_id=paper_id,
                    title=record.title,
                    success=True,
                    method="cached_pdf",
                    file_path=str(cached_path),
                    attempts=["cached_pdf: success"],
                )
        attempts: list[str] = []
        strategies = [
            ("direct_url", lambda: self._try_direct_url(record.url, dest)),
            ("landing_page", lambda: self._try_landing_page(record.url, dest)),
            ("arxiv", lambda: self._try_arxiv(record.doi, record.url, dest)),
            ("openalex_oa", lambda: self._try_openalex(record.doi, dest)),
            ("semantic_scholar_oa", lambda: self._try_semantic_scholar(record.doi, dest)),
            ("crossref_pdf", lambda: self._try_crossref_pdf(record.doi, dest)),
            ("openalex_title_oa", lambda: self._try_openalex_title(record.title, dest)),
            ("semantic_scholar_title_oa", lambda: self._try_semantic_scholar_title(record.title, dest)),
            ("unpaywall", lambda: self._try_unpaywall(record.doi, dest)),
            ("doi_resolve", lambda: self._try_doi_resolve(record.doi, dest)),
            ("publisher_oa", lambda: self._try_publisher_oa(record.doi, record.url, dest)),
        ]
        for name, strategy in strategies:
            ok, reason = strategy()
            attempts.append(f"{name}: {'success' if ok else reason}")
            if ok:
                return DownloadedPaper(record_id=record.record_id, paper_id=paper_id, title=record.title, success=True, method=name, file_path=str(dest), attempts=attempts)
            time.sleep(self.delay)
        placeholder = output_dir / f"{paper_id}.txt"
        placeholder.write_text(_placeholder_text(record, attempts), encoding="utf-8")
        if dest.exists():
            dest.unlink()
        return DownloadedPaper(record_id=record.record_id, paper_id=paper_id, title=record.title, success=False, placeholder_path=str(placeholder), attempts=attempts)

    @staticmethod
    def _openalex_headers() -> dict[str, str]:
        """Per-request OpenAlex credential for metadata lookups.

        The header is passed per call and never merged into the session
        defaults, so publisher/PDF downloads never carry a scholarly key."""
        api_key = os.getenv("OPENALEX_API_KEY", "").strip()
        return {"Authorization": f"Bearer {api_key}"} if api_key else {}

    @staticmethod
    def _semantic_scholar_headers() -> dict[str, str]:
        api_key = os.getenv("S2_API_KEY", "").strip()
        return {"x-api-key": api_key} if api_key else {}

    def _download_pdf(self, url: str, dest: Path) -> tuple[bool, str]:
        if not url:
            return False, "empty url"
        try:
            response = self.session.get(url, timeout=self.timeout_seconds, stream=True)
            if response.status_code != 200:
                return False, f"HTTP {response.status_code}"
            content = response.content
            if not content.startswith(PDF_MAGIC):
                return False, f"not pdf: {content[:8]!r}"
            dest.write_bytes(content)
            return True, ""
        except Exception as exc:
            return False, str(exc)

    def _try_direct_url(self, url: str, dest: Path) -> tuple[bool, str]:
        parsed = urlparse(url or "")
        if not parsed.netloc:
            return False, "no direct url"
        if not (parsed.path.lower().endswith(".pdf") or "pdf" in parsed.path.lower() or "arxiv.org" in parsed.netloc or "semanticscholar.org" in parsed.netloc):
            return False, "url does not look like pdf"
        return self._download_pdf(url, dest)

    def _try_landing_page(self, url: str, dest: Path) -> tuple[bool, str]:
        """Resolve an openly linked PDF from a scholarly landing page.

        Conference proceedings often expose a stable HTML record instead of a
        direct PDF URL.  This resolver only follows explicit PDF metadata or
        PDF-labelled links published on that page; it never attempts access
        control circumvention.
        """
        parsed = urlparse(url or "")
        if not parsed.netloc:
            return False, "no landing page url"
        try:
            response = self.session.get(url, timeout=self.timeout_seconds, allow_redirects=True)
            if response.status_code != 200:
                return False, f"HTTP {response.status_code}"
            content = response.content
            if content.startswith(PDF_MAGIC):
                dest.write_bytes(content)
                return True, ""
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(content, "html.parser")
            candidates = _landing_page_pdf_urls(soup, response.url)
            if not candidates:
                return False, "no explicit pdf link on landing page"
            last_reason = ""
            for candidate in candidates:
                ok, reason = self._download_pdf(candidate, dest)
                if ok:
                    return True, ""
                last_reason = reason
            return False, f"landing page pdf links failed: {last_reason or 'unknown error'}"
        except Exception as exc:
            return False, str(exc)

    def _try_arxiv(self, doi: str, url: str, dest: Path) -> tuple[bool, str]:
        arxiv_id = _extract_arxiv_id(doi) or _extract_arxiv_id(url)
        if not arxiv_id:
            return False, "no arxiv id"
        return self._download_pdf(f"https://arxiv.org/pdf/{arxiv_id}.pdf", dest)

    def _try_unpaywall(self, doi: str, dest: Path) -> tuple[bool, str]:
        if not doi:
            return False, "no doi"
        if not self.unpaywall_email:
            return False, "no unpaywall email"
        try:
            response = self.session.get(
                f"https://api.unpaywall.org/v2/{doi}",
                params={"email": self.unpaywall_email},
                timeout=self.timeout_seconds,
            )
            if response.status_code != 200:
                return False, f"HTTP {response.status_code}"
            data = response.json()
            locations = [data.get("best_oa_location") or {}] + (data.get("oa_locations") or [])
            for item in locations:
                pdf_url = item.get("url_for_pdf") or item.get("url")
                ok, reason = self._download_pdf(pdf_url, dest)
                if ok:
                    return True, ""
            return False, "no oa pdf"
        except Exception as exc:
            return False, str(exc)

    def _try_openalex(self, doi: str, dest: Path) -> tuple[bool, str]:
        """Resolve publicly hosted full text through OpenAlex OA locations."""
        if not doi:
            return False, "no doi"
        try:
            response = credential_safe_request(
                "GET",
                f"https://api.openalex.org/works/https://doi.org/{doi}",
                session=self.session,
                headers=self._openalex_headers(),
                timeout=self.timeout_seconds,
            )
            if response.status_code != 200:
                return False, f"HTTP {response.status_code}"
            data = response.json()
            locations = [data.get("best_oa_location") or {}] + (data.get("locations") or [])
            candidates: list[str] = []
            for location in locations:
                if not isinstance(location, dict):
                    continue
                url = str(location.get("pdf_url") or "").strip()
                if url and url not in candidates:
                    candidates.append(url)
            for url in candidates:
                ok, reason = self._download_pdf(url, dest)
                if ok:
                    return True, ""
            return False, "no oa pdf"
        except Exception as exc:
            return False, str(exc)

    def _try_semantic_scholar(self, doi: str, dest: Path) -> tuple[bool, str]:
        """Resolve a PDF explicitly marked open access for an exact DOI."""
        if not doi:
            return False, "no doi"
        try:
            response = credential_safe_request(
                "GET",
                "https://api.semanticscholar.org/graph/v1/paper/DOI:" + quote(doi, safe=""),
                session=self.session,
                params={"fields": "openAccessPdf"},
                headers=self._semantic_scholar_headers(),
                timeout=self.timeout_seconds,
            )
            if response.status_code != 200:
                return False, f"HTTP {response.status_code}"
            item = response.json()
            open_access = item.get("openAccessPdf") if isinstance(item, dict) else {}
            pdf_url = str((open_access or {}).get("url") or "").strip()
            if not pdf_url:
                return False, "no oa pdf"
            return self._download_pdf(pdf_url, dest)
        except Exception as exc:
            return False, str(exc)

    def _try_crossref_pdf(self, doi: str, dest: Path) -> tuple[bool, str]:
        """Follow PDF links explicitly published in Crossref DOI metadata."""
        if not doi:
            return False, "no doi"
        try:
            response = self.session.get(
                "https://api.crossref.org/works/" + quote(doi, safe=""),
                timeout=self.timeout_seconds,
            )
            if response.status_code != 200:
                return False, f"HTTP {response.status_code}"
            message = response.json().get("message", {})
            links = message.get("link", []) if isinstance(message, dict) else []
            candidates = []
            for link in links if isinstance(links, list) else []:
                if not isinstance(link, dict):
                    continue
                url = str(link.get("URL") or "").strip()
                content_type = str(link.get("content-type") or "").casefold()
                if url and (content_type == "application/pdf" or ".pdf" in url.casefold()):
                    candidates.append(url)
            if not candidates:
                return False, "no published pdf link"
            last_reason = ""
            for url in dict.fromkeys(candidates):
                ok, reason = self._download_pdf(url, dest)
                if ok:
                    return True, ""
                last_reason = reason
            return False, f"published pdf links failed: {last_reason or 'unknown error'}"
        except Exception as exc:
            return False, str(exc)

    def _try_openalex_title(self, title: str, dest: Path) -> tuple[bool, str]:
        """Resolve an OA PDF only after an exact normalized-title match."""
        if not _title_key(title):
            return False, "empty title"
        try:
            response = credential_safe_request(
                "GET",
                "https://api.openalex.org/works",
                session=self.session,
                params={
                    "search": title,
                    "per-page": 10,
                    "select": "title,open_access,primary_location,locations",
                },
                headers=self._openalex_headers(),
                timeout=self.timeout_seconds,
            )
            if response.status_code != 200:
                return False, f"HTTP {response.status_code}"
            items = response.json().get("results", [])
            matches = [item for item in items if isinstance(item, dict) and _same_title(title, item.get("title", ""))]
            if not matches:
                return False, "no exact title match"
            for item in matches:
                for pdf_url in _openalex_pdf_urls(item):
                    ok, reason = self._download_pdf(pdf_url, dest)
                    if ok:
                        return True, ""
            return False, "exact title match has no usable oa pdf"
        except Exception as exc:
            return False, str(exc)

    def _try_semantic_scholar_title(self, title: str, dest: Path) -> tuple[bool, str]:
        """Resolve an OA PDF only after an exact normalized-title match."""
        if not _title_key(title):
            return False, "empty title"
        try:
            response = credential_safe_request(
                "GET",
                "https://api.semanticscholar.org/graph/v1/paper/search",
                session=self.session,
                params={"query": title, "limit": 10, "fields": "title,openAccessPdf"},
                headers=self._semantic_scholar_headers(),
                timeout=self.timeout_seconds,
            )
            if response.status_code != 200:
                return False, f"HTTP {response.status_code}"
            items = response.json().get("data", [])
            matches = [item for item in items if isinstance(item, dict) and _same_title(title, item.get("title", ""))]
            if not matches:
                return False, "no exact title match"
            for item in matches:
                open_access = item.get("openAccessPdf") or {}
                pdf_url = str(open_access.get("url") or "").strip() if isinstance(open_access, dict) else ""
                if not pdf_url:
                    continue
                ok, reason = self._download_pdf(pdf_url, dest)
                if ok:
                    return True, ""
            return False, "exact title match has no usable oa pdf"
        except Exception as exc:
            return False, str(exc)

    def _try_doi_resolve(self, doi: str, dest: Path) -> tuple[bool, str]:
        if not doi:
            return False, "no doi"
        try:
            response = self.session.get(
                f"https://doi.org/{doi}", timeout=self.timeout_seconds, allow_redirects=True
            )
            if response.headers.get("content-type", "").lower().startswith("application/pdf"):
                content = response.content
                if content.startswith(PDF_MAGIC):
                    dest.write_bytes(content)
                    return True, ""
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(response.content, "html.parser")
            for anchor in soup.find_all("a", href=True):
                href = anchor["href"]
                if "pdf" not in href.lower():
                    continue
                if href.startswith("/"):
                    parsed = urlparse(response.url)
                    href = f"{parsed.scheme}://{parsed.netloc}{href}"
                ok, _ = self._download_pdf(href, dest)
                if ok:
                    return True, ""
            return False, "no pdf link on landing page"
        except Exception as exc:
            return False, str(exc)

    def _try_publisher_oa(self, doi: str, url: str, dest: Path) -> tuple[bool, str]:
        candidates: list[str] = []
        if doi:
            candidates.extend([f"https://dl.acm.org/doi/pdf/{doi}", f"https://link.springer.com/content/pdf/{doi}.pdf"])
        if url and "dl.acm.org/doi/" in url:
            candidates.append(url.replace("/doi/", "/doi/pdf/"))
        for candidate in candidates:
            ok, _ = self._download_pdf(candidate, dest)
            if ok:
                return True, ""
        return False, f"tried {len(candidates)} publisher patterns"


def _is_valid_pdf(path: Path) -> bool:
    try:
        return path.read_bytes()[:4] == PDF_MAGIC
    except Exception:
        return False


def _cached_pdf_paths(record: CorpusPaperRecord, output_dir: Path, primary_path: Path) -> list[Path]:
    """Return stable cache locations for paper and DOI-based corpus filenames."""
    paths = [primary_path]
    doi_key = re.sub(r"[^a-zA-Z0-9]+", "_", record.doi or "").strip("_").lower()
    if doi_key:
        paths.append(output_dir / f"doi_{doi_key}.pdf")
    return list(dict.fromkeys(paths))


def _paper_id(record: CorpusPaperRecord) -> str:
    base = record.paper_id or record.record_id
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", base).strip("_").lower()
    return slug or "paper"


def _extract_arxiv_id(text: str | None) -> str | None:
    for pattern in [r"arxiv[:/](\d{4}\.\d{4,5}(?:v\d+)?)", r"abs/(\d{4}\.\d{4,5})", r"(\d{4}\.\d{4,5})"]:
        match = re.search(pattern, text or "", re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def _openalex_pdf_urls(item: dict[str, object]) -> list[str]:
    raw_locations = item.get("locations")
    locations = [item.get("best_oa_location") or {}] + (raw_locations if isinstance(raw_locations, list) else [])
    candidates: list[str] = []
    for location in locations:
        if not isinstance(location, dict):
            continue
        url = str(location.get("pdf_url") or "").strip()
        if url and url not in candidates:
            candidates.append(url)
    return candidates


def _title_key(value: object) -> str:
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    return re.sub(r"[^\w]+", "", text.casefold(), flags=re.UNICODE)


def _same_title(left: object, right: object) -> bool:
    return bool(_title_key(left)) and _title_key(left) == _title_key(right)


def _landing_page_pdf_urls(soup, base_url: str) -> list[str]:
    """Collect a bounded, de-duplicated list of explicitly advertised PDFs."""
    candidates: list[str] = []

    def add(raw_url: object) -> None:
        value = str(raw_url or "").strip()
        if not value:
            return
        absolute = urljoin(base_url, value)
        parsed = urlparse(absolute)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return
        if absolute not in candidates:
            candidates.append(absolute)

    for tag in soup.find_all("meta"):
        name = str(tag.get("name") or tag.get("property") or "").casefold()
        if name in {"citation_pdf_url", "pdf_url", "eprints.document_url"}:
            add(tag.get("content"))
    for tag in soup.find_all("link", href=True):
        media_type = str(tag.get("type") or "").casefold()
        if media_type == "application/pdf":
            add(tag.get("href"))
    for tag in soup.find_all("a", href=True):
        href = str(tag.get("href") or "")
        label = " ".join(tag.stripped_strings).casefold()
        if ".pdf" in href.casefold() or "pdf" in label or "download" in label:
            add(href)
    return candidates[:12]


def _placeholder_text(record: CorpusPaperRecord, attempts: list[str]) -> str:
    return "\n".join([
        "=== PAPER METADATA (Download Failed) ===",
        f"Title: {record.title}",
        f"Authors: {record.authors}",
        f"Year: {record.year or ''}",
        f"DOI: {record.doi}",
        f"URL: {record.url}",
        f"Venue: {record.venue}",
        "",
        "=== DOWNLOAD ATTEMPTS ===",
        *attempts,
        "",
    ])
