"""Phase 5 — dataset sampler.

Produces representative samples from datasets for schema inference
and LLM-based description generation.
"""

from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Any


def sample_dataset(path: Path, format_: str, max_samples: int = 20) -> dict[str, Any]:
    """Sample a dataset and return structured information.

    Returns: {format, num_samples, columns, types, sample_rows, stats, splits}
    """
    result: dict[str, Any] = {
        "path": str(path),
        "format": format_,
        "num_samples": 0,
        "columns": [],
        "types": [],
        "sample_rows": [],
        "stats": {},
        "splits": {},
    }

    if format_ in ("csv", "tsv"):
        _sample_csv(path, format_, result, max_samples)
    elif format_ == "jsonl":
        _sample_jsonl(path, result, max_samples)
    elif format_ == "json":
        _sample_json(path, result, max_samples)
    elif format_ == "image_directory":
        _sample_image_dir(path, result)
    elif format_ == "ml_splits_directory":
        _sample_ml_splits_dir(path, result)
    elif format_ == "text":
        _sample_text(path, result)

    return result


def _sample_csv(path: Path, format_: str, result: dict, max_samples: int) -> None:
    """Sample a CSV/TSV file."""
    delimiter = "\t" if format_ == "tsv" else ","
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f, delimiter=delimiter)
            header = next(reader, None)
            if header:
                result["columns"] = header
            rows = []
            for i, row in enumerate(reader):
                rows.append(row)
                if i >= max_samples - 1:
                    break
            result["sample_rows"] = rows
            result["num_samples"] = _count_csv_rows(path) - 1  # subtract header

            if rows and result["columns"]:
                from .format_detector import _infer_column_types
                result["types"] = _infer_column_types(result["columns"], rows)
    except Exception:
        pass


def _sample_jsonl(path: Path, result: dict, max_samples: int) -> None:
    """Sample a JSONL file."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            all_keys: set[str] = set()
            rows: list[dict] = []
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
                if len(rows) >= max_samples:
                    break

            result["columns"] = sorted(all_keys)
            result["sample_rows"] = rows
            result["num_samples"] = sum(1 for _ in open(path, "r", encoding="utf-8", errors="replace")
                                       if _.strip())

            if rows:
                from .format_detector import _infer_dict_column_types
                result["types"] = _infer_dict_column_types(result["columns"], rows)
    except Exception:
        pass


def _sample_json(path: Path, result: dict, max_samples: int) -> None:
    """Sample a JSON file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, list):
            result["num_samples"] = len(data)
            all_keys: set[str] = set()
            for item in data[:max_samples]:
                if isinstance(item, dict):
                    all_keys.update(item.keys())
            result["columns"] = sorted(all_keys)
            result["sample_rows"] = data[:max_samples]

            if result["sample_rows"]:
                from .format_detector import _infer_dict_column_types
                result["types"] = _infer_dict_column_types(result["columns"], result["sample_rows"])
        elif isinstance(data, dict):
            result["num_samples"] = 1
            result["columns"] = sorted(data.keys())
            result["sample_rows"] = [data]
    except Exception:
        pass


def _sample_image_dir(path: Path, result: dict) -> None:
    """Sample an image directory."""
    image_exts = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif", ".webp"}
    subdirs = [d for d in path.iterdir() if d.is_dir()]
    all_images: list[Path] = []

    if subdirs:
        # Class-organized: each subdir is a class
        class_counts: dict[str, int] = {}
        for subdir in subdirs:
            images = [f for f in subdir.iterdir() if f.suffix.lower() in image_exts]
            class_counts[subdir.name] = len(images)
            all_images.extend(images[:5])  # sample 5 per class

        result["stats"]["num_classes"] = len(subdirs)
        result["stats"]["classes"] = list(class_counts.keys())[:20]
        result["stats"]["class_counts"] = class_counts
        result["num_samples"] = sum(class_counts.values())
        result["splits"] = {"train": result["num_samples"]}
    else:
        # Flat image directory
        images = [f for f in path.iterdir() if f.suffix.lower() in image_exts]
        result["num_samples"] = len(images)
        result["splits"] = {"all": len(images)}

    # Sample file paths
    result["sample_rows"] = [
        {"file": str(img.relative_to(path))} for img in all_images[:20]
    ]
    result["columns"] = ["file"]


def _sample_ml_splits_dir(path: Path, result: dict) -> None:
    """Sample a directory with train/val/test splits."""
    splits: dict[str, int] = {}
    for split_name in ("train", "val", "validation", "test"):
        split_dir = path / split_name
        if split_dir.is_dir():
            # Count files (or class subdirs)
            count = 0
            subdirs = [d for d in split_dir.iterdir() if d.is_dir()]
            if subdirs:
                for sd in subdirs:
                    count += len(list(sd.iterdir()))
            else:
                count = len(list(split_dir.iterdir()))
            splits[split_name] = count

    result["splits"] = splits
    result["num_samples"] = sum(splits.values())


def _sample_text(path: Path, result: dict) -> None:
    """Sample a text file."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        result["num_samples"] = len(lines)
        result["sample_rows"] = [{"line": l} for l in lines[:20]]
        result["columns"] = ["line"]
    except Exception:
        pass


def _count_csv_rows(path: Path) -> int:
    """Count rows in a CSV file."""
    count = 0
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(8192 * 1024)
                if not chunk:
                    break
                count += chunk.count(b"\n")
    except Exception:
        pass
    return count
