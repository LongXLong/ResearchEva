"""Phase 5 — dataset format detection and schema inference.

Detects dataset format by examining file extensions, directory structure,
and file contents. Infers schema for tabular and structured data.
"""

from __future__ import annotations

import json
import csv
import os
from pathlib import Path
from typing import Any


#: File extension → format mapping
EXTENSION_FORMAT_MAP: dict[str, str] = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".json": "json",
    ".jsonl": "jsonl",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".h5": "hdf5",
    ".hdf5": "hdf5",
    ".hdf": "hdf5",
    ".npy": "numpy",
    ".npz": "numpy",
    ".pkl": "pickle",
    ".pickle": "pickle",
    ".pth": "pytorch",
    ".pt": "pytorch",
    ".tfrecord": "tfrecord",
    ".tfrecords": "tfrecord",
    ".arrow": "arrow",
    ".feather": "feather",
    ".txt": "text",
    ".text": "text",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".sqlite": "sqlite",
    ".db": "sqlite",
}

#: Image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif", ".webp"}

#: Audio extensions
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"}


def detect_dataset_format(path: Path) -> str:
    """Detect the format of a dataset at a given path.

    Handles:
      - Single files: extension-based detection
      - Directories: content-based detection (image dir, nested dirs, etc.)
    """
    if not path.exists():
        return "unknown"

    if path.is_file():
        return _detect_file_format(path)

    if path.is_dir():
        return _detect_directory_format(path)

    return "unknown"


def _detect_file_format(file_path: Path) -> str:
    """Detect format of a single file by extension and content sampling."""
    suffix = file_path.suffix.lower()
    if suffix in EXTENSION_FORMAT_MAP:
        return EXTENSION_FORMAT_MAP[suffix]

    # Try content-based detection
    try:
        with open(file_path, "rb") as f:
            header = f.read(256)

        # Parquet magic bytes
        if header[:4] == b"PAR1":
            return "parquet"

        # HDF5 magic bytes
        if header[:8] == b"\x89HDF\r\n\x1a\n":
            return "hdf5"

        # Gzip compressed (maybe parquet or csv)
        if header[:2] == b"\x1f\x8b":
            return "gzip_compressed"

    except Exception:
        pass

    return "unknown"


def _detect_directory_format(dir_path: Path) -> str:
    """Detect format of a directory by sampling its contents."""
    contents = list(dir_path.iterdir())
    if not contents:
        return "empty_directory"

    # Sample first 20 items
    sample = contents[:20]
    extensions: dict[str, int] = {}
    for item in sample:
        if item.is_file():
            ext = item.suffix.lower()
            extensions[ext] = extensions.get(ext, 0) + 1

    if not extensions:
        # All subdirectories — might be a class-organized image dataset
        sub_items = []
        for sub in sample[:5]:
            if sub.is_dir():
                sub_contents = list(sub.glob("*"))[:5]
                sub_items.extend(sub_contents)
        sub_exts: dict[str, int] = {}
        for si in sub_items:
            if si.is_file():
                sub_exts[si.suffix.lower()] = sub_exts.get(si.suffix.lower(), 0) + 1
        img_exts = sum(c for e, c in sub_exts.items() if e in IMAGE_EXTENSIONS)
        if img_exts > len(sub_exts) * 0.5:
            return "image_directory"

        # Check for split files (train/, val/, test/)
        sub_names = {s.name.lower() for s in contents if s.is_dir()}
        if sub_names & {"train", "val", "validation", "test"}:
            return "ml_splits_directory"

        return "nested_directory"

    # Check if majority are images
    img_count = sum(c for e, c in extensions.items() if e in IMAGE_EXTENSIONS)
    if img_count > len(sample) * 0.5:
        return "image_directory"

    # Check if majority are audio
    audio_count = sum(c for e, c in extensions.items() if e in AUDIO_EXTENSIONS)
    if audio_count > len(sample) * 0.5:
        return "audio_directory"

    # Check for mixed data (e.g., csv + json)
    if len(extensions) > 2:
        return "mixed_files"

    # Most common extension
    dominant_ext = max(extensions, key=extensions.get)
    if dominant_ext in EXTENSION_FORMAT_MAP:
        return EXTENSION_FORMAT_MAP[dominant_ext]

    return "unknown_directory"


def infer_schema(path: Path, format_: str) -> dict[str, Any]:
    """Infer schema from a dataset file/directory.

    Returns: {columns: [...], types: [...], num_samples: int, sample_rows: [...]}
    """
    schema: dict[str, Any] = {
        "columns": [],
        "types": [],
        "num_samples": 0,
        "sample_rows": [],
        "format": format_,
    }

    if format_ == "csv":
        _infer_csv_schema(path, schema)
    elif format_ == "tsv":
        _infer_csv_schema(path, schema, delimiter="\t")
    elif format_ == "jsonl":
        _infer_jsonl_schema(path, schema)
    elif format_ == "json":
        _infer_json_schema(path, schema)
    elif format_ == "parquet":
        _infer_parquet_schema(path, schema)

    return schema


def _infer_csv_schema(path: Path, schema: dict, delimiter: str = ",") -> None:
    """Infer schema from CSV/TSV file."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f, delimiter=delimiter)
            header = next(reader, None)
            if header:
                schema["columns"] = header
            rows = []
            for i, row in enumerate(reader):
                rows.append(row)
                if i >= 10:
                    break
            schema["sample_rows"] = rows
            schema["num_samples"] = _count_lines(path) - 1  # Subtract header

            # Infer types from sample
            if rows and schema["columns"]:
                schema["types"] = _infer_column_types(schema["columns"], rows)
    except Exception:
        pass


def _infer_jsonl_schema(path: Path, schema: dict) -> None:
    """Infer schema from JSONL file."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            all_keys: set[str] = set()
            rows = []
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        all_keys.update(obj.keys())
                        rows.append(obj)
                except json.JSONDecodeError:
                    continue
                if len(rows) >= 10:
                    break

            schema["columns"] = sorted(all_keys)
            schema["sample_rows"] = rows[:10]
            schema["num_samples"] = _count_lines(path)

            if rows:
                schema["types"] = _infer_dict_column_types(schema["columns"], rows)
    except Exception:
        pass


def _infer_json_schema(path: Path, schema: dict) -> None:
    """Infer schema from JSON file (object or array)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, list) and len(data) > 0:
            all_keys: set[str] = set()
            for item in data[:10]:
                if isinstance(item, dict):
                    all_keys.update(item.keys())
            schema["columns"] = sorted(all_keys)
            schema["sample_rows"] = data[:10]
            schema["num_samples"] = len(data)
            if schema["sample_rows"]:
                schema["types"] = _infer_dict_column_types(schema["columns"], schema["sample_rows"])
        elif isinstance(data, dict):
            schema["columns"] = sorted(data.keys())
            schema["num_samples"] = 1
            schema["sample_rows"] = [data]
    except Exception:
        pass


def _infer_parquet_schema(path: Path, schema: dict) -> None:
    """Infer schema from Parquet file (best-effort, no dependency)."""
    schema["columns"] = []
    schema["types"] = []
    schema["num_samples"] = 0
    schema["note"] = "Parquet schema requires pyarrow or pandas. Install for full support."


def _count_lines(path: Path) -> int:
    """Count lines in a text file efficiently."""
    count = 0
    try:
        with open(path, "rb") as f:
            # Read in chunks for speed
            while True:
                chunk = f.read(8192 * 1024)  # 8MB chunks
                if not chunk:
                    break
                count += chunk.count(b"\n")
    except Exception:
        pass
    return count


def _infer_column_types(columns: list[str], rows: list[list]) -> list[str]:
    """Infer column types from sample rows."""
    types: list[str] = []
    for col_idx in range(len(columns)):
        col_type = "str"
        for row in rows:
            if col_idx < len(row):
                val = row[col_idx].strip() if row[col_idx] else ""
                if val == "":
                    continue
                if _is_int(val):
                    col_type = "int"
                elif _is_float(val) and col_type in ("str", "int"):
                    col_type = "float"
                else:
                    col_type = "str"
                    break
        types.append(col_type)
    return types


def _infer_dict_column_types(columns: list[str], rows: list[dict]) -> list[str]:
    """Infer column types from dict rows."""
    types: list[str] = []
    for col in columns:
        col_type = "str"
        for row in rows:
            val = row.get(col)
            if val is None:
                continue
            if isinstance(val, bool):
                col_type = "bool"
            elif isinstance(val, int) and col_type not in ("float", "str"):
                col_type = "int"
            elif isinstance(val, float) and col_type in ("str", "int", "float"):
                col_type = "float"
            elif isinstance(val, list):
                col_type = "list"
            elif isinstance(val, dict):
                col_type = "dict"
            elif isinstance(val, str):
                col_type = "str"
                break
        types.append(col_type)
    return types


def _is_int(s: str) -> bool:
    try:
        int(s)
        return True
    except ValueError:
        return False


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
