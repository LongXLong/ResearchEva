"""Shared metric parsing helpers for generated scripts and result extraction."""

from __future__ import annotations

import json
import re
from typing import Any


GENERIC_METRIC_PATTERNS: dict[str, list[str]] = {
    "accuracy": [r"(?:test[_\s-]*)?(?:acc|accuracy)\s*[=:]\s*([-+0-9.eE]+)", r"Test set results:.*?accuracy=\s*([-+0-9.eE]+)"],
    "loss": [r"(?:test[_\s-]*)?loss\s*[=:]\s*([-+0-9.eE]+)", r"Test set results:.*?loss=\s*([-+0-9.eE]+)"],
    "f1": [r"(?:macro[_\s-]*)?f1(?:[_\s-]*score)?\s*[=:]\s*([-+0-9.eE]+)", r"macro avg\s+[-+0-9.eE]+\s+[-+0-9.eE]+\s+([-+0-9.eE]+)"],
    "time": [r"(?:total[_\s-]*)?(?:time|runtime|latency)\s*[=:]\s*([-+0-9.eE]+)", r"Total time elapsed:\s*([-+0-9.eE]+)s"],
    "regret": [r"(?:simple[_\s-]*regret|cumulative[_\s-]*regret|regret)\s*[=:]\s*([-+0-9.eE]+)"],
    "best": [r"(?:best[_\s-]*(?:target|objective|value)|best|target|objective)\s*[=:]\s*([-+0-9.eE]+)", r"['\"]target['\"]\s*:\s*(?:np\.float64\()?([-+0-9.eE]+)"],
    "iteration": [r"(?:best[_\s-]*)?(?:iteration|iter|n_iter|step)\s*[=:]\s*([-+0-9.eE]+)"],
    "samples": [r"(?:samples?|queries|evaluations?|function[_\s-]*evals?)\s*(?:to[_\s-]*threshold)?\s*[=:]\s*([-+0-9.eE]+)"],
}


def parse_metrics(text: str, expected_metrics: list[str] | None = None) -> dict[str, float]:
    """Parse numeric metrics from noisy stdout/stderr text."""
    text = text or ""
    expected = [str(metric) for metric in (expected_metrics or []) if str(metric).strip()]
    parsed: dict[str, float] = {}

    payload = last_json_object(text)
    if isinstance(payload, dict):
        metric_data = payload.get("metrics", payload.get("results", payload))
        if isinstance(metric_data, dict):
            for key, value in metric_data.items():
                number = _to_float(value)
                if number is not None:
                    parsed[str(key)] = number
            if parsed:
                return parsed

    parsed.update(_parse_key_value_lines(text, expected))
    parsed.update({k: v for k, v in _parse_table_rows(text, expected).items() if k not in parsed})
    parsed.update({k: v for k, v in _parse_generic_patterns(text, expected).items() if k not in parsed})
    return parsed


def metric_records(metrics: dict[str, float]) -> list[dict[str, Any]]:
    """Convert parsed metric dicts to WM result metric records."""
    records = []
    for key, value in metrics.items():
        records.append({
            "metric_name": key,
            "canonical_key": canonical_key(key),
            "category": infer_category(key),
            "value": value,
            "confidence_interval": None,
        })
    return records


def has_useful_metrics(text: str, expected_metrics: list[str] | None = None) -> bool:
    return bool(parse_metrics(text, expected_metrics))


def last_json_object(text: str) -> dict | None:
    """Parse the last JSON object from a log stream."""
    if not text:
        return None
    for match in reversed(list(re.finditer(r"\{", text))):
        try:
            parsed = json.loads(text[match.start():].strip())
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def canonical_key(value: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")
    aliases = {
        "acc": "accuracy",
        "val_acc": "val_accuracy",
        "test_acc": "test_accuracy",
        "macro_f1_score": "macro_f1",
        "f1_score": "f1",
        "runtime_seconds": "runtime",
    }
    return aliases.get(key, key)


def infer_category(metric_name: str) -> str:
    lower = metric_name.lower()
    if any(w in lower for w in ("accuracy", "precision", "recall", "f1", "auc", "mcc")):
        return "accuracy"
    if any(w in lower for w in ("latency", "throughput", "memory", "time", "runtime")):
        return "performance"
    if any(w in lower for w in ("target", "objective", "regret", "convergence", "sampling", "iteration", "best")):
        return "optimization"
    if any(w in lower for w in ("cost", "query", "token")):
        return "cost"
    if any(w in lower for w in ("robust", "attack", "noise")):
        return "robustness"
    if any(w in lower for w in ("general", "cross")):
        return "generalization"
    if any(w in lower for w in ("ablation", "delta")):
        return "ablation"
    return "other"


def _parse_key_value_lines(text: str, expected: list[str]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    expected_by_key = {_compact(metric): metric for metric in expected}
    pattern = re.compile(r"(?P<key>[A-Za-z][A-Za-z0-9_\-/ .]{0,60})\s*[=:]\s*(?P<value>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
    for match in pattern.finditer(text):
        raw_key = match.group("key").strip(" -_|")
        key = _match_expected(raw_key, expected_by_key) or canonical_key(raw_key)
        value = _to_float(match.group("value"))
        if key and value is not None:
            parsed[key] = value
    return parsed


def _parse_table_rows(text: str, expected: list[str]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    expected_by_key = {_compact(metric): metric for metric in expected}
    for line in text.splitlines():
        parts = [part.strip() for part in re.split(r"\||\t| {2,}", line) if part.strip()]
        if len(parts) < 2:
            continue
        for idx, part in enumerate(parts[:-1]):
            value = _to_float(parts[idx + 1])
            if value is None:
                continue
            key = _match_expected(part, expected_by_key) or canonical_key(part)
            if key:
                parsed[key] = value
    return parsed


def _parse_generic_patterns(text: str, expected: list[str]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    keys = expected or ["accuracy", "loss", "f1", "runtime", "best", "regret", "iteration", "samples"]
    for key in keys:
        family = _pattern_family(key)
        value = _last_pattern_value(GENERIC_METRIC_PATTERNS.get(family, []), text)
        if value is not None:
            parsed[key] = value
    return parsed


def _pattern_family(key: str) -> str:
    lower = key.lower()
    if "acc" in lower:
        return "accuracy"
    if "loss" in lower:
        return "loss"
    if "f1" in lower:
        return "f1"
    if any(word in lower for word in ("time", "runtime", "latency")):
        return "time"
    if "regret" in lower:
        return "regret"
    if any(word in lower for word in ("iter", "step")):
        return "iteration"
    if any(word in lower for word in ("sample", "query", "eval")):
        return "samples"
    return "best"


def _last_pattern_value(patterns: list[str], text: str) -> float | None:
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        for match in reversed(matches):
            raw = match[0] if isinstance(match, tuple) else match
            value = _to_float(raw)
            if value is not None:
                return value
    return None


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", value)
        if match:
            try:
                return float(match.group(0))
            except ValueError:
                return None
    return None


def _match_expected(raw_key: str, expected_by_key: dict[str, str]) -> str:
    compact = _compact(raw_key)
    if compact in expected_by_key:
        return expected_by_key[compact]
    for key, metric in expected_by_key.items():
        if compact and (compact in key or key in compact):
            return metric
    return ""


def _compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


EMBEDDED_METRIC_PARSER_SOURCE = r'''
def _parse_metrics(text, expected_metrics):
    import json, re
    text = text or ""
    def last_json_object(value):
        for match in reversed(list(re.finditer(r"\{", value))):
            try:
                parsed = json.loads(value[match.start():].strip())
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        return None
    def to_float(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            match = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", value)
            if match:
                try:
                    return float(match.group(0))
                except ValueError:
                    return None
        return None
    payload = last_json_object(text)
    parsed = {}
    if isinstance(payload, dict):
        metric_data = payload.get("metrics", payload.get("results", payload))
        if isinstance(metric_data, dict):
            for key, value in metric_data.items():
                number = to_float(value)
                if number is not None:
                    parsed[str(key)] = number
            if parsed:
                return parsed
    pattern = re.compile(r"(?P<key>[A-Za-z][A-Za-z0-9_\-/ .]{0,60})\s*[=:]\s*(?P<value>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
    for match in pattern.finditer(text):
        key = re.sub(r"[^a-z0-9]+", "_", match.group("key").lower()).strip("_")
        value = to_float(match.group("value"))
        if key and value is not None:
            parsed[key] = value
    families = {
        "accuracy": [r"(?:test[_\s-]*)?(?:acc|accuracy)\s*[=:]\s*([-+0-9.eE]+)", r"Test set results:.*?accuracy=\s*([-+0-9.eE]+)"],
        "loss": [r"(?:test[_\s-]*)?loss\s*[=:]\s*([-+0-9.eE]+)", r"Test set results:.*?loss=\s*([-+0-9.eE]+)"],
        "f1": [r"(?:macro[_\s-]*)?f1(?:[_\s-]*score)?\s*[=:]\s*([-+0-9.eE]+)"],
        "time": [r"(?:total[_\s-]*)?(?:time|runtime|latency)\s*[=:]\s*([-+0-9.eE]+)", r"Total time elapsed:\s*([-+0-9.eE]+)s"],
        "best": [r"(?:best[_\s-]*(?:target|objective|value)|best|target|objective)\s*[=:]\s*([-+0-9.eE]+)", r"['\"]target['\"]\s*:\s*(?:np\.float64\()?([-+0-9.eE]+)"],
    }
    for key in (expected_metrics or ["accuracy", "loss", "f1", "runtime", "best"]):
        lower = str(key).lower()
        family = "accuracy" if "acc" in lower else "loss" if "loss" in lower else "f1" if "f1" in lower else "time" if any(w in lower for w in ("time", "runtime", "latency")) else "best"
        for pattern in families.get(family, []):
            matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
            if matches:
                value = to_float(matches[-1][0] if isinstance(matches[-1], tuple) else matches[-1])
                if value is not None:
                    parsed[str(key)] = value
                    break
    return parsed
'''
