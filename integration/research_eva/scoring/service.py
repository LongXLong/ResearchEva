"""Orchestration for one composite score record."""
from __future__ import annotations
import json
import time
from datetime import datetime, timezone

from .. import model_config, runs as r
from . import store
from .aggregate import score_total, validate_weights
from .constants import (DEFAULT_WEIGHTS, FIDELITY_ADAPTER_VERSION, EFFECTIVENESS_ADAPTER_VERSION,
                        NOVELTY_ADAPTER_VERSION, PROMPT_VERSION, RULE_VERSION, SCALE_VERSION,
                        STATUS_PROVISIONAL, STATUS_SCORED, STATUS_UNSCORABLE)
from .effectiveness import score_effectiveness
from .fidelity import score_fidelity
from .llm import ModelConfigChanged, OpenAICompatJudge, safe_model_label
from .novelty import score_novelty
from .sources import bind
from .util import digest, public_error


class MissingModelConfig(ModelConfigChanged):
    pass


BINDING_KEYS = ("model", "base_url", "credential_id", "source", "role")


def _binding_from_role(role: dict) -> dict:
    return {
        "model": str(role.get("model") or ""),
        "base_url": model_config.safe_url(str(role.get("base_url") or "")),
        "credential_id": str(role.get("credential_id") or ""),
        "source": str(role.get("source") or ""),
        "role": str(role.get("role") or "novelty_reasoning"),
    }


def _binding_from_override(override: dict) -> dict:
    return {
        "model": str(override.get("model") or "").strip(),
        "base_url": model_config.safe_url(str(override.get("base_url") or "").strip()),
        "credential_id": "",
        "source": "cli_override",
        "role": "novelty_reasoning",
    }


def _binding_summary(binding: dict) -> str:
    return (f"model={binding.get('model') or 'Not recorded'}, endpoint={binding.get('base_url') or 'Not recorded'}, "
            f"credential={binding.get('credential_id') or 'None'}, source={binding.get('source') or 'Not recorded'}")


class LazyNoveltyJudge:
    """Resolve credentials only when the scale needs the model, then enforce the
    non-sensitive binding frozen when the score record was created."""

    def __init__(self, selection: dict | None, override: dict | None = None,
                 record: dict | None = None, frozen_binding: dict | None = None):
        self.selection = selection or {}
        self.override = override or {}
        self.record = record or {}
        self.frozen_binding = frozen_binding
        self._judge = None
        self.model_record = dict(self.record)

    def _check_binding(self, current: dict) -> None:
        if self.frozen_binding is None:
            return
        frozen = {key: self.frozen_binding.get(key) for key in BINDING_KEYS}
        if any(frozen[key] is None for key in BINDING_KEYS):
            raise ModelConfigChanged(
                "Scoring record lacks a complete frozen model binding; create a new record using current settings.")
        if frozen != current:
            raise ModelConfigChanged(
                "Model settings changed after this scoring record was created; create a new record. "
                f"Frozen settings: {_binding_summary(frozen)}; current settings: {_binding_summary(current)}. "
                "No model request was sent.")

    def _make(self):
        if self._judge is not None:
            return self._judge
        override = self.override
        if override.get("base_url") or override.get("model"):
            base_url = str(override.get("base_url") or "").strip()
            model = str(override.get("model") or "").strip()
            api_key = str(override.get("api_key") or "").strip()
            if not base_url or not model:
                raise MissingModelConfig("Command-line model override requires both endpoint and model name")
            current = _binding_from_override(override)
            self._check_binding(current)
            self.model_record = {"used": True, "role": "novelty_reasoning", "label": "Novelty scoring model",
                                 "model": model, "base_url": current["base_url"], "source": "cli_override",
                                 "credential_id": "", "credential_name": "",
                                 "prompt_version": PROMPT_VERSION, "binding": current,
                                 "frozen_binding_matched": True}
            self._judge = OpenAICompatJudge(base_url=base_url, model=model, api_key=api_key)
            return self._judge
        settings = {"mode": "reuse", "input": "paper", "reasoning": self.selection}
        resolved = model_config.resolve("novelty", settings)
        if not resolved["configured"]:
            raise MissingModelConfig("Novelty scoring configuration unavailable: " + "; ".join(resolved["missing"]) +
                                     ". No model request was sent; create a new record with current settings.")
        role = model_config.role_by_name(resolved, "novelty_reasoning")
        if not role:
            raise MissingModelConfig("Could not resolve novelty scoring model")
        current = _binding_from_role(role)
        self._check_binding(current)
        public = safe_model_label(role)
        public["base_url"] = current["base_url"]
        public["input_sha256"] = None
        public["binding"] = current
        public["frozen_binding_matched"] = True
        self.model_record = public
        self._judge = OpenAICompatJudge(base_url=role["base_url"], model=role["model"],
                                        api_key=role.get("api_key", ""))
        return self._judge

    def judge(self, payload: dict) -> dict:
        return self._make().judge(payload)

    def repair(self, payload: dict, previous: dict, error: str) -> dict:
        # Same cached client that passed the binding check; never re-resolve.
        return self._make().repair(payload, previous, error)


def _apply_identity(scores: dict, binding: dict) -> None:
    """Never publish a per-module formal score for the wrong paper."""
    if binding["identity_consistent"]:
        return
    for module, item in scores.items():
        own = [error for error in binding["identity_errors"] if error.startswith(module + " ")]
        if not own:
            continue
        item["reasons"] = list(item.get("reasons") or []) + own
        item["warnings"] = list(item.get("warnings") or []) + ["Paper identity or cross-module provenance failed validation"]
        if item.get("status") == STATUS_SCORED:
            item["status"] = STATUS_PROVISIONAL
            item["candidate_score"] = item.get("candidate_score", item.get("score"))
            item["candidate_display"] = item.get("candidate_display", item.get("display"))
            item["score"] = None
            item["display"] = None


def effective_novelty_selection(task_id: str, config: dict) -> dict:
    """An empty selection reuses the model/credential recorded by the novelty run."""
    selection = config.get("novelty") if isinstance(config.get("novelty"), dict) else {}
    try:
        run = r.get(str((config.get("source_runs") or {}).get("novelty") or ""), task_id)
        settings = (json.loads(run.get("config") or "{}") or {}).get("settings") or {}
        reasoning = settings.get("reasoning") or {}
    except (ValueError, json.JSONDecodeError):
        reasoning = {}
    selected = {"credential_id": str(selection.get("credential_id") or ""),
                "model": str(selection.get("model") or "")}
    if selected["credential_id"] or selected["model"]:
        # A model override keeps the credential that actually produced the run
        # unless the caller names another credential explicitly.
        if not selected["credential_id"]:
            selected["credential_id"] = str(reasoning.get("credential_id") or "")
        return selected
    return {"credential_id": str(reasoning.get("credential_id") or ""),
            "model": str(reasoning.get("model") or "")}


def applicability_snapshot(task_id: str, source_run_id: str) -> dict:
    """Freeze the latest manual review per requirement at score creation time."""
    latest = {}
    for record in store.list_applicability(task_id, source_run_id):
        latest[record["requirement_id"]] = {
            "record_id": record["id"], "requirement_id": record["requirement_id"],
            "decision": record["decision"], "reason": record["reason"],
            "evidence": record["evidence"], "reviewer": record["reviewer"],
            "created": record["created"],
        }
    return {"source_run_id": source_run_id,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "records": [latest[key] for key in sorted(latest)]}


def novelty_model_binding(task_id: str, config: dict,
                          override: dict | None = None) -> dict:
    """Non-secret identity of the model endpoint frozen for this score."""
    if override and (override.get("base_url") or override.get("model")):
        return _binding_from_override(override)
    selection = effective_novelty_selection(task_id, config)
    try:
        resolved = model_config.resolve(
            "novelty", {"mode": "reuse", "input": "paper", "reasoning": selection}, include_secret=False)
        role = model_config.role_by_name(resolved, "novelty_reasoning") or {}
        return _binding_from_role(role) if role else {
            "model": selection.get("model") or "", "base_url": "",
            "credential_id": selection.get("credential_id") or "",
            "source": "unresolved", "role": "novelty_reasoning"}
    except Exception:
        return {"model": selection.get("model") or "", "base_url": "",
                "credential_id": selection.get("credential_id") or "",
                "source": "unresolved", "role": "novelty_reasoning"}


def effective_config(task_id: str, config: dict) -> dict:
    """Normalize one score input without overwriting an already frozen snapshot."""
    value = {**config, "novelty": effective_novelty_selection(task_id, config)}
    if "applicability_snapshot" not in value:
        run_id = str((config.get("source_runs") or {}).get("effectiveness") or "")
        value["applicability_snapshot"] = applicability_snapshot(task_id, run_id)
    if "model_binding" not in value:
        value["model_binding"] = novelty_model_binding(task_id, value)
    return value


def _snapshot_identity(snapshot: dict | None) -> dict:
    """Audit content used for reuse; capture time is not part of the input."""
    snapshot = snapshot or {"records": []}
    return {"source_run_id": snapshot.get("source_run_id") or "",
            "records": snapshot.get("records") or []}


def config_signature(config: dict) -> str:
    return digest({
        "weights": validate_weights(config.get("weights")),
        "novelty_selection": config.get("novelty") or {},
        "model_binding": config.get("model_binding") or {},
        "applicability_snapshot": _snapshot_identity(config.get("applicability_snapshot")),
        "rule_version": RULE_VERSION,
        "scale_version": SCALE_VERSION,
        "prompt_version": PROMPT_VERSION,
        "adapter_versions": {"fidelity": FIDELITY_ADAPTER_VERSION,
                             "effectiveness": EFFECTIVENESS_ADAPTER_VERSION,
                             "novelty": NOVELTY_ADAPTER_VERSION},
    })


def compute(task_id: str, config: dict, *, judge=None) -> dict:
    config = effective_config(task_id, config)
    weights = validate_weights(config.get("weights"))
    if judge is None:
        judge = LazyNoveltyJudge(config.get("novelty") or {},
                                 frozen_binding=config.get("model_binding"))
    source_runs = config.get("source_runs") or {}
    binding = bind(task_id, source_runs)
    started = time.time()

    fidelity = score_fidelity(binding["modules"]["fidelity"])
    snapshot = config.get("applicability_snapshot") or {"records": []}
    applicability = {record["requirement_id"]: record for record in snapshot.get("records", [])}
    effectiveness = score_effectiveness(binding["modules"]["effectiveness"], applicability)
    novelty = score_novelty(binding["modules"]["novelty"], judge, model_record=getattr(judge, "model_record", None))
    if judge is not None and getattr(judge, "model_record", None):
        novelty["model"] = judge.model_record

    scores = {"fidelity": fidelity, "effectiveness": effectiveness, "novelty": novelty}
    _apply_identity(scores, binding)
    total = score_total(scores, weights)
    if not binding["identity_consistent"]:
        total["blockers"].extend(binding["identity_errors"])
        total["reasons"] = ["Paper identity or cross-module provenance failed validation; formal total withheld"] + binding["identity_errors"]
        total["status"] = STATUS_UNSCORABLE
        total["score"] = None
        total["display"] = None
        total["prompt"] = "Composite score unavailable"

    signature = config_signature(config)
    input_sha = digest({
        "source_fingerprint": binding["source_fingerprint"],
        "weights": weights,
        "novelty_selection": config.get("novelty") or {},
        "model_binding": config.get("model_binding") or {},
        "applicability_snapshot": _snapshot_identity(config.get("applicability_snapshot")),
        "rule_version": RULE_VERSION,
        "scale_version": SCALE_VERSION,
        "prompt_version": PROMPT_VERSION,
    })
    return {
        "schema_version": 1,
        "task_id": task_id,
        "rule_version": RULE_VERSION,
        "scale_version": SCALE_VERSION,
        "prompt_version": PROMPT_VERSION,
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - started, 3),
        "config_signature": signature,
        "input_sha256": input_sha,
        "source_fingerprint": binding["source_fingerprint"],
        "weights": weights,
        "applicability_snapshot": config.get("applicability_snapshot") or {"records": []},
        "model_binding": config.get("model_binding") or {},
        "paper": {
            "path": binding["task_paper"],
            "sha256": binding["task_paper_sha256"],
            "consistent": binding["identity_consistent"],
            "identities": {module: {"run_id": item["run_id"], "sha256": item.get("paper_sha256"),
                                    "kind": item.get("paper_sha256_kind")}
                           for module, item in binding["modules"].items()},
            "errors": binding["identity_errors"],
        },
        "source_runs": {module: {"run_id": item["run_id"], "mode": item["mode"],
                                 "status": item["run_status"], "files": item["files"]}
                        for module, item in binding["modules"].items()},
        "novelty_model": novelty.get("model"),
        "reference_space": novelty.get("reference_space"),
        "fidelity": fidelity,
        "effectiveness": effectiveness,
        "novelty": novelty,
        "total": total,
    }


def error_result(task_id: str, config: dict, exc: Exception) -> dict:
    return {
        "schema_version": 1,
        "task_id": task_id,
        "rule_version": RULE_VERSION,
        "scale_version": SCALE_VERSION,
        "prompt_version": PROMPT_VERSION,
        "weights": config.get("weights") or dict(DEFAULT_WEIGHTS),
        "source_runs": config.get("source_runs") or {},
        "error": public_error(exc),
        "total": {"status": "failed", "score": None, "display": None, "candidate_score": None,
                  "candidate_display": None, "reasons": ["Error reading, validating, or scoring artifacts"],
                  "blockers": [], "shortfalls": {}},
        "paper": {"consistent": False, "errors": ["Scoring incomplete"]},
    }
