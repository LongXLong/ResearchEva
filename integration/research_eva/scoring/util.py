"""Small, dependency-free helpers shared by the scoring rules."""
from __future__ import annotations
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path

_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st", "\u00ad": ""})


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").translate(_LIGATURES)).strip()


def quote_present(quote: str, corpus: str) -> bool:
    needle = normalize_text(quote)
    return bool(needle) and needle in normalize_text(corpus)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def read_json(path: Path, default=None):
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read result file {path.name}: {exc}") from exc


def finite_number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def round1(value: float | None) -> float | None:
    return None if value is None else round(float(value), 1)


def safe_float(value):
    return finite_number(value)


def excerpt(text: str, limit: int = 1200) -> str:
    text = normalize_text(text)
    return text if len(text) <= limit else text[:limit] + "…"


def public_error(exc: Exception) -> str:
    """Never let a credential value reach a user-facing message."""
    message = str(exc)
    message = re.sub(r"(?i)(api[_-]?key|authorization|bearer)\s*[:=]\s*\S+", r"\1=[redacted]", message)
    return message[:2000]
