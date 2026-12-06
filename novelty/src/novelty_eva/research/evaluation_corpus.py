"""Prepare a reproducible local PDF corpus for paper-input evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from novelty_eva.research.downloader import PdfDownloader
from novelty_eva.schemas.research import CorpusPaperRecord, DownloadedPaper


class EvaluationCorpusPreparer:
    """Materialize manifest records as verified, locally addressable PDFs.

    The input can be any CSV or TSV manifest with a stable record identifier,
    title, and public landing-page or PDF URL.  It preserves the original
    bibliographic fields in the download manifest, allowing later evaluation
    results to be traced back to the curated source record.
    """

    REQUIRED_COLUMNS = {"title"}
    IDENTIFIER_COLUMNS = ("test_id", "record_id", "paper_id")
    URL_COLUMNS = ("pdf_url", "url", "official_metadata_url")

    def __init__(self, downloader: PdfDownloader | None = None):
        self.downloader = downloader or PdfDownloader()

    def prepare(
        self,
        manifest_path: Path,
        output_dir: Path,
        *,
        resume: bool = False,
        progress_callback: Callable[[int, int, dict[str, str]], None] | None = None,
    ) -> dict[str, object]:
        rows = self._read_manifest(manifest_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        pdf_dir = output_dir / "pdf"
        pdf_dir.mkdir(parents=True, exist_ok=True)
        result_rows: list[dict[str, str]] = []
        total = len(rows)
        for index, row in enumerate(rows, start=1):
            record = self._to_record(row)
            downloaded = self.downloader.download(record, pdf_dir)
            result = self._result_row(row, downloaded)
            result_rows.append(result)
            self._write_artifacts(output_dir, result_rows)
            if progress_callback:
                progress_callback(index, total, result)
        summary = self._summary(manifest_path, output_dir, result_rows, resume=resume)
        (output_dir / "download_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary

    def _read_manifest(self, path: Path) -> list[dict[str, str]]:
        path = Path(path)
        delimiter = "\t" if path.suffix.casefold() == ".tsv" else ","
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            fieldnames = set(reader.fieldnames or [])
            missing = self.REQUIRED_COLUMNS - fieldnames
            if missing:
                raise ValueError(f"evaluation manifest missing required columns: {', '.join(sorted(missing))}")
            if not any(column in fieldnames for column in self.IDENTIFIER_COLUMNS):
                raise ValueError("evaluation manifest requires one of: test_id, record_id, paper_id")
            if not any(column in fieldnames for column in self.URL_COLUMNS):
                raise ValueError("evaluation manifest requires one of: pdf_url, official_metadata_url, url")
            rows = [{key: str(value or "") for key, value in row.items()} for row in reader]
        identifiers = [self._record_id(row) for row in rows]
        duplicates = sorted(item for item, count in Counter(identifiers).items() if count > 1)
        if duplicates:
            raise ValueError(f"evaluation manifest has duplicate identifiers: {', '.join(duplicates[:5])}")
        return rows

    def _to_record(self, row: dict[str, str]) -> CorpusPaperRecord:
        record_id = self._record_id(row)
        url = next((row.get(column, "").strip() for column in self.URL_COLUMNS if row.get(column, "").strip()), "")
        return CorpusPaperRecord(
            record_id=record_id,
            paper_id=record_id,
            title=row["title"].strip(),
            authors=row.get("authors", "").strip(),
            year=_to_year(row.get("year", "")),
            doi=row.get("doi", "").strip(),
            abstract=row.get("abstract", "").strip(),
            venue=row.get("venue", "").strip(),
            url=url,
            source_db=row.get("source_db", "").strip() or "evaluation_manifest",
            source="evaluation_manifest",
            provenance=row.get("provenance", "").strip() or "evaluation_manifest",
        )

    def _record_id(self, row: dict[str, str]) -> str:
        return next((row.get(column, "").strip() for column in self.IDENTIFIER_COLUMNS if row.get(column, "").strip()), "")

    def _result_row(self, row: dict[str, str], downloaded: DownloadedPaper) -> dict[str, str]:
        path = Path(downloaded.file_path) if downloaded.success and downloaded.file_path else None
        return {
            **row,
            "download_status": "downloaded" if path and _is_valid_pdf(path) else "failed",
            "download_method": downloaded.method,
            "pdf_path": str(path) if path else "",
            "pdf_sha256": _sha256(path) if path else "",
            "pdf_bytes": str(path.stat().st_size) if path else "",
            "download_attempts": " | ".join(downloaded.attempts),
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
        }

    def _write_artifacts(self, output_dir: Path, rows: list[dict[str, str]]) -> None:
        _write_tsv(output_dir / "download_manifest.tsv", rows)
        paths_by_direction: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            if row.get("download_status") == "downloaded" and row.get("pdf_path"):
                paths_by_direction[row.get("direction", "ungrouped") or "ungrouped"].append(row["pdf_path"])
        path_dir = output_dir / "paper_paths"
        path_dir.mkdir(parents=True, exist_ok=True)
        for direction, paths in paths_by_direction.items():
            safe_name = _safe_filename(direction)
            (path_dir / f"{safe_name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")

    def _summary(
        self,
        manifest_path: Path,
        output_dir: Path,
        rows: list[dict[str, str]],
        *,
        resume: bool,
    ) -> dict[str, object]:
        by_direction: dict[str, dict[str, int]] = {}
        for row in rows:
            direction = row.get("direction", "ungrouped") or "ungrouped"
            group = by_direction.setdefault(direction, {"total": 0, "downloaded": 0, "failed": 0})
            group["total"] += 1
            group[row.get("download_status", "failed")] += 1
        return {
            "manifest_path": str(Path(manifest_path)),
            "output_dir": str(output_dir),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "resume": resume,
            "total": len(rows),
            "downloaded": sum(row.get("download_status") == "downloaded" for row in rows),
            "failed": sum(row.get("download_status") != "downloaded" for row in rows),
            "by_direction": by_direction,
            "download_manifest": str(output_dir / "download_manifest.tsv"),
            "paper_path_directory": str(output_dir / "paper_paths"),
        }


def _to_year(value: str) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_valid_pdf(path: Path) -> bool:
    try:
        return path.read_bytes()[:4] == b"%PDF"
    except OSError:
        return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_filename(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value).strip("_") or "ungrouped"


def _write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
