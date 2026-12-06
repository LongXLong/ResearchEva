"""Outer equal-weight aggregation with strict weight validation."""
from __future__ import annotations
import math

from .constants import DEFAULT_WEIGHTS, STATUS_SCORED, WEIGHT_TOLERANCE
from .util import finite_number, round1

MODULES = ("fidelity", "effectiveness", "novelty")


def _realization_factor(fidelity: float) -> float:
    return math.sqrt(max(fidelity, 0) / 100)


def _effective_novelty(fidelity, novelty):
    if fidelity is None or novelty is None:
        return None
    return novelty * _realization_factor(fidelity)


def _weighted_harmonic(values: dict[str, float], weights: dict[str, float]) -> float:
    values = {**values, "novelty": _effective_novelty(values["fidelity"], values["novelty"])}
    if any(values[module] <= 0 for module in MODULES):
        return 0.0
    return 1.0 / sum(weights[module] / values[module] for module in MODULES)


def _total_proxy(scores: dict[str, dict], weights: dict) -> dict | None:
    novelty = scores.get("novelty") or {}
    proxy = novelty.get("proxy") or {}
    if proxy.get("method") != "pm_weight_renormalization" or proxy.get("formal") is not False:
        return None
    values = {"novelty": finite_number(proxy.get("score"))}
    for module in ("fidelity", "effectiveness"):
        item = scores.get(module) or {}
        if item.get("status") != STATUS_SCORED:
            return None
        values[module] = finite_number(item.get("score"))
    hashes = {(scores[module].get("source") or {}).get("paper_sha256") for module in MODULES}
    if len(hashes) != 1 or not next(iter(hashes)) or None in values.values():
        return None
    value = _weighted_harmonic(values, weights)
    return {
        "score": value, "display": round1(value), "formal": False,
        "method": "harmonic_mean_with_novelty_pm_proxy",
        "missing_dimensions": ["R"],
    }


def validate_weights(raw=None) -> dict:
    values = dict(DEFAULT_WEIGHTS)
    if raw is not None:
        if not isinstance(raw, dict) or set(raw) != set(MODULES):
            raise ValueError("Outer weights must contain exactly fidelity, effectiveness, and novelty")
        for module in MODULES:
            value = raw[module]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{module} weight must be finite")
            if value <= 0:
                raise ValueError(f"{module} weight must be positive; zero weights cannot bypass a missing module")
            values[module] = float(value)
    if abs(sum(values.values()) - 1.0) > WEIGHT_TOLERANCE:
        raise ValueError("The three outer weights must sum to 1; automatic normalization is disabled")
    return values


def score_total(scores: dict[str, dict], weights: dict) -> dict:
    result = {
        "status": "unscorable",
        "aggregation": "fidelity_gated_weighted_harmonic_mean",
        "score": None,
        "display": None,
        "candidate_score": None,
        "candidate_display": None,
        "weights": weights,
        "components": {},
        "formal_module_count": sum(1 for m in MODULES if (scores.get(m) or {}).get("status") == STATUS_SCORED),
        "module_statuses": {m: (scores.get(m) or {}).get("status") for m in MODULES},
        "reasons": [],
        "blockers": [],
        "shortfalls": {},
        "prompt": "Composite score unavailable",
    }
    numeric = {}
    for module in MODULES:
        item = scores.get(module) or {}
        status = item.get("status")
        formal = item.get("score") if status == STATUS_SCORED else None
        candidate = item.get("candidate_score")
        numeric[module] = formal if formal is not None else candidate
        result["components"][module] = {
            "status": status,
            "score": formal,
            "display": item.get("display") if status == STATUS_SCORED else None,
            "candidate_score": candidate,
            "candidate_display": item.get("candidate_display"),
            "weight": weights[module],
            "weighted_score": None,
            "weighted_candidate": None,
            "harmonic_term": None if formal in (None, 0) else weights[module] / formal,
            "candidate_harmonic_term": None if candidate in (None, 0) else weights[module] / candidate,
        }
        if status != STATUS_SCORED:
            result["shortfalls"][module] = {"status": status, "reasons": item.get("reasons") or []}
            result["blockers"].append(f"{module} has not reached scored status: {status}")
    component = result["components"]["novelty"]
    fidelity = result["components"]["fidelity"]["score"]
    effective = _effective_novelty(fidelity, component["score"])
    candidate = _effective_novelty(numeric["fidelity"], numeric["novelty"])
    component.update({
        "raw_score": component["score"],
        "fidelity_realization_factor": None if numeric["fidelity"] is None else _realization_factor(numeric["fidelity"]),
        "effective_score": effective, "effective_display": None if effective is None else round1(effective),
        "candidate_effective_score": candidate, "candidate_effective_display": None if candidate is None else round1(candidate),
        "harmonic_term": weights["novelty"] / effective if effective else None,
        "candidate_harmonic_term": weights["novelty"] / candidate if candidate else None,
    })
    explanation = "Novelty is discounted by the fidelity realization factor sqrt(F/100), then aggregated with fidelity and effectiveness using a weighted harmonic mean."
    if result["blockers"]:
        result["reasons"] = result["blockers"] + [explanation, "A formal total requires all three modules to be scored; completed component scores remain available"]
        if all(value is not None for value in numeric.values()):
            candidate = _weighted_harmonic(numeric, weights)
            result["candidate_score"] = candidate
            result["candidate_display"] = round1(candidate)
            result["prompt"] = "Composite score unavailable"
        proxy = _total_proxy(scores, weights)
        if proxy is not None:
            result["proxy"] = proxy
        return result
    total = _weighted_harmonic({module: scores[module]["score"] for module in MODULES}, weights)
    result["status"] = STATUS_SCORED
    result["prompt"] = "Formal total score available"
    result["score"] = total
    result["display"] = round1(total)
    result["candidate_score"] = total
    result["candidate_display"] = round1(total)
    result["reasons"].append(explanation)
    return result
