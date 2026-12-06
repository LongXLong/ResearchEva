"""Independent claim extraction and scope adjudication for corpus screening."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

from novelty_eva.llm.client import LLMClient
from novelty_eva.llm.parser import LLMJsonParser
from novelty_eva.schemas.research import CorpusPaperRecord, ScopeCard


class TaxonomyClaimScopeScreener:
    """Run independent model tasks before materializing an evidence-backed screening decision."""

    batch_size = 4
    abstract_chars = 1800
    contract_version = "3.1"

    def __init__(
        self,
        claim_client: LLMClient,
        scope_adjudication_client: LLMClient,
        *,
        trace_dir: Path | None = None,
    ):
        self.claim_client = claim_client
        self.scope_adjudication_client = scope_adjudication_client
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.parser = LLMJsonParser()
        self.diagnostics: list[dict[str, object]] = []

    def screen(
        self,
        records: list[CorpusPaperRecord],
        scope: ScopeCard,
        coverage_topics: list[str] | None = None,
        *,
        checkpoint_dir: Path | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
        progress_every_batches: int = 10,
    ) -> list[CorpusPaperRecord]:
        """Return final records after claim extraction and independent scope adjudication."""
        coverage_topics = coverage_topics or scope.coverage_topics
        evidence_by_id = {record.record_id: _evidence_units(record, self.abstract_chars) for record in records}
        claims = self._load_checkpoint(checkpoint_dir, "claim_extraction", _claims_fingerprint(records))
        self._complete_claims(records, claims, checkpoint_dir, progress_callback, progress_every_batches)

        adjudication_fingerprint = _adjudication_fingerprint(records, scope)
        adjudications = self._load_checkpoint(checkpoint_dir, "scope_adjudication", adjudication_fingerprint)
        self._complete_adjudications(
            records,
            claims,
            evidence_by_id,
            scope,
            coverage_topics,
            adjudications,
            checkpoint_dir,
            progress_callback,
            progress_every_batches,
        )
        return [self._materialize(record, claims.get(record.record_id), adjudications.get(record.record_id), evidence_by_id[record.record_id], scope, coverage_topics) for record in records]

    def _complete_claims(
        self,
        records: list[CorpusPaperRecord],
        claims: dict[str, dict[str, object]],
        checkpoint_dir: Path | None,
        progress_callback: Callable[[str, int, int], None] | None,
        progress_every_batches: int,
    ) -> None:
        fingerprint = _claims_fingerprint(records)
        for offset in range(0, len(records), self.batch_size):
            original_batch = records[offset : offset + self.batch_size]
            batch = [record for record in original_batch if record.record_id not in claims]
            batch_number = offset // self.batch_size + 1
            if batch:
                claims.update(self._extract_claims(batch, batch_number))
                self._recover_claims(claims, batch, batch_number)
                self._write_checkpoint(checkpoint_dir, "claim_extraction", fingerprint, claims)
            completed = min(offset + len(original_batch), len(records))
            if progress_callback and (batch_number % max(1, progress_every_batches) == 0 or completed == len(records)):
                progress_callback("claim_extraction", completed, len(records))

    def _complete_adjudications(
        self,
        records: list[CorpusPaperRecord],
        claims: dict[str, dict[str, object]],
        evidence_by_id: dict[str, list[dict[str, str]]],
        scope: ScopeCard,
        coverage_topics: list[str],
        adjudications: dict[str, dict[str, object]],
        checkpoint_dir: Path | None,
        progress_callback: Callable[[str, int, int], None] | None,
        progress_every_batches: int,
    ) -> None:
        fingerprint = _adjudication_fingerprint(records, scope)
        for offset in range(0, len(records), self.batch_size):
            original_batch = records[offset : offset + self.batch_size]
            batch = [record for record in original_batch if record.record_id in claims and record.record_id not in adjudications]
            batch_number = offset // self.batch_size + 1
            if batch:
                adjudications.update(self._adjudicate(batch, claims, evidence_by_id, scope, coverage_topics, batch_number))
                self._recover_adjudications(adjudications, batch, claims, evidence_by_id, scope, coverage_topics, batch_number)
                self._write_checkpoint(checkpoint_dir, "scope_adjudication", fingerprint, adjudications)
            completed = min(offset + len(original_batch), len(records))
            if progress_callback and (batch_number % max(1, progress_every_batches) == 0 or completed == len(records)):
                progress_callback("scope_adjudication", completed, len(records))

    def _extract_claims(
        self,
        records: list[CorpusPaperRecord],
        batch_number: int | str,
        *,
        compact: bool = False,
    ) -> dict[str, dict[str, object]]:
        prompt = """Extract evidence-grounded primary claims from academic papers.
This task has no research-space scope and makes no admission decision. Read each paper independently. Identify what it studies, its primary contribution, the target that contribution changes or evaluates, and the stated breadth of transferability.

Return only JSON in this exact form, with one claim per supplied record_id:
{"claims":[{"record_id":"...","primary_task":"...","primary_contribution":"...","claim_form":"method|resource|evaluation|system|model_or_training|application_workflow|theory_or_analysis|other|unclear","intervention_target":"model_inference_or_learning|model_training_or_architecture|external_task_or_workflow|evaluation_or_measurement|system_operation|other|unclear","operating_context":"inference_or_runtime|test_time_adaptation|training_or_model_design|analysis_or_measurement|external_workflow|other|unclear","generality_claim":"reusable|setting_bounded|unclear","contribution_role":"method|empirical_study|benchmark_or_dataset|measurement_or_analysis|survey_or_review|system_or_tool|other","claim_basis":"paper_goal|paper_contribution|paper_evaluation|background_only|unclear","publication_evidence":"peer_reviewed|preprint_or_report|unknown","task_evidence_ids":["id"],"contribution_evidence_ids":["id"],"evaluation_evidence_ids":["id"]}]}

The title only identifies a paper. Each semantic field needs one or two abstract evidence ids. primary_contribution describes the paper's central claimed artifact, mechanism, resource, analysis, or system. operating_context records where the contribution primarily operates; use training_or_model_design for pretraining, fine-tuning, architecture, parameter, or optimization changes, and external_workflow for domain pipelines, deployment, or task orchestration. Set generality_claim to reusable when the claimed mechanism, resource, evaluation protocol, or system is intended to transfer across instances, platforms, environments, or tasks within its research area. A bounded evaluation setting alone does not make the claim setting_bounded. Use setting_bounded when the paper's primary claimed advance depends on a specific application workflow, deployment environment, dataset, or fixed configuration and supplies no stated transferable contribution. Use unclear when evidence is insufficient. Text fields contain at most 160 characters."""
        if compact:
            prompt += "\nThis is a single-record recovery request. Return exactly one claim. Keep primary_task and primary_contribution within 80 characters each; add no prose outside the JSON object."
        payload = {"papers": [_claim_payload(record, 900 if compact else self.abstract_chars) for record in records]}
        try:
            raw = self.claim_client.complete(
                prompt,
                json.dumps(payload, ensure_ascii=False),
                timeout_seconds=180,
                max_tokens=1000 if compact else 2600,
                retries=1,
            )
            self._trace("claim_extraction", batch_number, raw)
            data = self.parser.load_json(raw)
        except Exception as exc:
            self.diagnostics.append({
                "stage": "claim_extraction",
                "batch": batch_number,
                "error_type": type(exc).__name__,
                "error": f"{type(exc).__name__}: {exc}",
            })
            return {}
        known_ids = {record.record_id for record in records}
        output: dict[str, dict[str, object]] = {}
        for item in data.get("claims", []) if isinstance(data, dict) else []:
            if isinstance(item, dict) and str(item.get("record_id", "")) in known_ids:
                output[str(item["record_id"])] = _normalise_claim(item)
        return output

    def _adjudicate(
        self,
        records: list[CorpusPaperRecord],
        claims: dict[str, dict[str, object]],
        evidence_by_id: dict[str, list[dict[str, str]]],
        scope: ScopeCard,
        coverage_topics: list[str],
        batch_number: int | str,
        *,
        compact: bool = False,
    ) -> dict[str, dict[str, object]]:
        prompt = """Adjudicate paper claims for a reusable scientific reference space.
Read the ScopeCard, the independently extracted ClaimFrame, and the original evidence. The ClaimFrame is a proposition, so correct it when original evidence conflicts. Judge the paper's primary contribution, not a capability merely used in an external task.

Return only JSON in this exact form, with one adjudication per supplied record_id:
{"adjudications":[{"record_id":"...","object_relation":"central|supporting|external|unclear","contribution_relation":"advances_scope|supports_scope|uses_scope|outside_scope|unclear","admission_class":"core_method|out_of_scope|needs_evidence","coverage_topics":["topic from allowed list"],"reference_value":"high|standard|limited","scope_evidence_ids":["id"],"connection_evidence_ids":["id"],"confidence":0.0,"reason":"..."}]}

The paper-level space contains research contributions that can supply both a problem node and a solution node. The ScopeCard admission_profile is mandatory: core_method requires an allowed claim_form, an allowed operating_context, the required generality_claim when requested, a central research object, and a primary contribution that advances ScopeCard.contribution_boundary. A method evaluated in one setting remains reusable when its claimed mechanism transfers within the declared research area.

Apply the scope-width test to the primary contribution, not to surface vocabulary. A paper whose primary contribution directly advances the shared field problem belongs even when it uses a different approach from other work in the space, addresses only one branch of the problem, or does not reproduce any single stated mechanism. Conversely, sharing generic technical terms or an application scenario with the scope is not enough. Method families in the ScopeCard are alternatives or complements; never require a candidate to satisfy several of them at once. Resources, measurements, analyses, surveys, generic infrastructure, training work, deployment systems, and domain workflows remain in the corpus archive when they lack a primary contribution satisfying this complete contract. out_of_scope covers contextual use, deployment, workflow integration, an excluded operating context, or a neighbouring primary objective. needs_evidence applies when the abstract cannot establish the required relation. Each core_method decision needs a direct evidence chain to the relevant ScopeCard boundary. Title alone never establishes admission."""
        if compact:
            prompt += "\nThis is a single-record recovery request. Return exactly one adjudication. Keep reason within 90 characters; add no prose outside the JSON object."
        payload = {
            "scope_card": scope.prompt_context(),
            "allowed_coverage_topics": coverage_topics,
            "papers": [
                {"record_id": record.record_id, "claim_frame": claims[record.record_id], "evidence_units": evidence_by_id[record.record_id], "venue": record.venue, "year": record.year}
                for record in records
            ],
        }
        try:
            raw = self.scope_adjudication_client.complete(
                prompt,
                json.dumps(payload, ensure_ascii=False),
                timeout_seconds=180,
                max_tokens=1000 if compact else 2400,
                retries=1,
            )
            self._trace("scope_adjudication", batch_number, raw)
            data = self.parser.load_json(raw)
        except Exception as exc:
            self.diagnostics.append({
                "stage": "scope_adjudication",
                "batch": batch_number,
                "error_type": type(exc).__name__,
                "error": f"{type(exc).__name__}: {exc}",
            })
            return {}
        known_ids = {record.record_id for record in records}
        output: dict[str, dict[str, object]] = {}
        for item in data.get("adjudications", []) if isinstance(data, dict) else []:
            if isinstance(item, dict) and str(item.get("record_id", "")) in known_ids:
                output[str(item["record_id"])] = _normalise_adjudication(item)
        return output

    def _recover_claims(self, claims: dict[str, dict[str, object]], records: list[CorpusPaperRecord], batch_number: int) -> None:
        for retry_number, record in enumerate([item for item in records if item.record_id not in claims], start=1):
            self.diagnostics.append({"stage": "claim_extraction_response_coverage", "batch": batch_number, "record_id": record.record_id})
            claims.update(self._extract_claims([record], f"{batch_number:04d}_retry_{retry_number:02d}", compact=True))

    def _recover_adjudications(self, adjudications: dict[str, dict[str, object]], records: list[CorpusPaperRecord], claims: dict[str, dict[str, object]], evidence_by_id: dict[str, list[dict[str, str]]], scope: ScopeCard, coverage_topics: list[str], batch_number: int) -> None:
        for retry_number, record in enumerate([item for item in records if item.record_id not in adjudications], start=1):
            self.diagnostics.append({"stage": "scope_adjudication_response_coverage", "batch": batch_number, "record_id": record.record_id})
            adjudications.update(self._adjudicate(
                [record],
                claims,
                evidence_by_id,
                scope,
                coverage_topics,
                f"{batch_number:04d}_retry_{retry_number:02d}",
                compact=True,
            ))

    def _materialize(self, record: CorpusPaperRecord, claim: dict[str, object] | None, adjudication: dict[str, object] | None, evidence_units: list[dict[str, str]], scope: ScopeCard, coverage_topics: list[str]) -> CorpusPaperRecord:
        if claim is None or adjudication is None:
            return record.model_copy(update=_needs_evidence("claim extraction or scope adjudication did not contain this record"))
        task_evidence = _evidence_text(claim["task_evidence_ids"], evidence_units)
        claim_evidence = _evidence_text(claim["contribution_evidence_ids"], evidence_units)
        scope_evidence = _evidence_text(adjudication["scope_evidence_ids"], evidence_units)
        connection_evidence = _evidence_text(adjudication["connection_evidence_ids"], evidence_units)
        outcome = _derive_outcome(
            claim,
            adjudication,
            scope,
            task_evidence,
            claim_evidence,
            scope_evidence,
            connection_evidence,
            _has_abstract_evidence(claim["task_evidence_ids"]),
            _has_abstract_evidence(claim["contribution_evidence_ids"]),
            _has_abstract_evidence(adjudication["scope_evidence_ids"]),
            _has_abstract_evidence(adjudication["connection_evidence_ids"]),
        )
        return record.model_copy(update={
            **outcome,
            "screening_reason": str(adjudication["reason"]),
            "screening_evidence": connection_evidence,
            "screening_task_evidence": task_evidence,
            "screening_primary_task": str(claim["primary_task"]),
            "screening_primary_contribution": str(claim["primary_contribution"]),
            "screening_claim_form": str(claim["claim_form"]),
            "screening_intervention_target": str(claim["intervention_target"]),
            "screening_operating_context": str(claim["operating_context"]),
            "screening_generality_claim": str(claim["generality_claim"]),
            "screening_scope_claim_basis": str(claim["claim_basis"]),
            "screening_scope_claim_evidence": scope_evidence or claim_evidence,
            "screening_confidence": float(adjudication["confidence"]),
            "screening_reviewed": True,
            "screening_contribution_role": str(claim["contribution_role"]),
            "screening_coverage_topics": _coverage_topics(adjudication["coverage_topics"], coverage_topics),
            "screening_publication_evidence": str(claim["publication_evidence"]),
            "screening_reference_value": str(adjudication["reference_value"]),
        })

    def _load_checkpoint(self, checkpoint_dir: Path | None, stage: str, fingerprint: str) -> dict[str, dict[str, object]]:
        if checkpoint_dir is None:
            return {}
        path = Path(checkpoint_dir) / f"{stage}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        entries = payload.get("entries")
        if payload.get("contract_version") != self.contract_version or payload.get("fingerprint") != fingerprint or not isinstance(entries, dict):
            return {}
        return entries

    def _write_checkpoint(self, checkpoint_dir: Path | None, stage: str, fingerprint: str, entries: dict[str, dict[str, object]]) -> None:
        if checkpoint_dir is None:
            return
        directory = Path(checkpoint_dir)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{stage}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"contract_version": self.contract_version, "fingerprint": fingerprint, "entries": entries}, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)

    def _trace(self, stage: str, number: int | str, text: str) -> None:
        if self.trace_dir is None:
            return
        target = self.trace_dir / stage
        target.mkdir(parents=True, exist_ok=True)
        suffix = f"{number:04d}" if isinstance(number, int) else str(number)
        (target / f"batch_{suffix}.txt").write_text(text, encoding="utf-8")


def _claim_payload(record: CorpusPaperRecord, abstract_chars: int) -> dict[str, object]:
    return {"record_id": record.record_id, "title": record.title, "abstract": record.abstract[:abstract_chars], "evidence_units": _evidence_units(record, abstract_chars), "venue": record.venue, "year": record.year, "doi": record.doi, "url": record.url, "source": record.source or record.source_db}


def _normalise_claim(item: dict[str, object]) -> dict[str, object]:
    return {
        "primary_task": _short_text(item.get("primary_task")),
        "primary_contribution": _short_text(item.get("primary_contribution")),
        "claim_form": _choice(item.get("claim_form"), {"method", "resource", "evaluation", "system", "model_or_training", "application_workflow", "theory_or_analysis", "other", "unclear"}, "unclear"),
        "intervention_target": _choice(item.get("intervention_target"), {"model_inference_or_learning", "model_training_or_architecture", "external_task_or_workflow", "evaluation_or_measurement", "system_operation", "other", "unclear"}, "unclear"),
        "operating_context": _choice(item.get("operating_context"), {"inference_or_runtime", "test_time_adaptation", "training_or_model_design", "analysis_or_measurement", "external_workflow", "other", "unclear"}, "unclear"),
        "generality_claim": _choice(item.get("generality_claim"), {"reusable", "setting_bounded", "unclear"}, "unclear"),
        "contribution_role": _choice(item.get("contribution_role"), {"method", "empirical_study", "benchmark_or_dataset", "measurement_or_analysis", "survey_or_review", "system_or_tool", "other"}, "other"),
        "claim_basis": _choice(item.get("claim_basis"), {"paper_goal", "paper_contribution", "paper_evaluation", "background_only", "unclear"}, "unclear"),
        "publication_evidence": _choice(item.get("publication_evidence"), {"peer_reviewed", "preprint_or_report", "unknown"}, "unknown"),
        "task_evidence_ids": _evidence_ids(item.get("task_evidence_ids")),
        "contribution_evidence_ids": _evidence_ids(item.get("contribution_evidence_ids")),
        "evaluation_evidence_ids": _evidence_ids(item.get("evaluation_evidence_ids")),
    }


def _normalise_adjudication(item: dict[str, object]) -> dict[str, object]:
    return {
        "object_relation": _choice(item.get("object_relation"), {"central", "supporting", "external", "unclear"}, "unclear"),
        "contribution_relation": _choice(item.get("contribution_relation"), {"advances_scope", "supports_scope", "uses_scope", "outside_scope", "unclear"}, "unclear"),
        "admission_class": _choice(item.get("admission_class"), {"core_method", "out_of_scope", "needs_evidence"}, "needs_evidence"),
        "coverage_topics": item.get("coverage_topics") if isinstance(item.get("coverage_topics"), list) else [],
        "reference_value": _choice(item.get("reference_value"), {"high", "standard", "limited"}, "standard"),
        "scope_evidence_ids": _evidence_ids(item.get("scope_evidence_ids")),
        "connection_evidence_ids": _evidence_ids(item.get("connection_evidence_ids")),
        "confidence": _bounded_float(item.get("confidence"), 0.5),
        "reason": _short_text(item.get("reason")),
    }


def _derive_outcome(claim: dict[str, object], adjudication: dict[str, object], scope: ScopeCard, task_evidence: str, claim_evidence: str, scope_evidence: str, connection_evidence: str, task_has_abstract: bool, contribution_has_abstract: bool, scope_has_abstract: bool, connection_has_abstract: bool) -> dict[str, object]:
    has_claim = bool(claim["primary_task"] and claim["primary_contribution"] and task_evidence and claim_evidence and task_has_abstract and contribution_has_abstract and claim["claim_basis"] in {"paper_goal", "paper_contribution", "paper_evaluation"})
    has_scope_chain = bool(scope_evidence and connection_evidence and scope_has_abstract and connection_has_abstract)
    admission = adjudication["admission_class"]
    object_relation = adjudication["object_relation"]
    contribution_relation = adjudication["contribution_relation"]
    if admission == "out_of_scope" and (object_relation == "external" or contribution_relation in {"uses_scope", "outside_scope"}):
        return {"screening_status": "out_of_scope", "screening_relevance_tier": "irrelevant", "screening_scope_relation": "adjacent_only"}
    if not has_claim or not has_scope_chain:
        return _needs_evidence("claim extraction or scope adjudication lacked a verifiable evidence chain")
    if (
        admission == "core_method"
        and object_relation == "central"
        and contribution_relation == "advances_scope"
        and _meets_admission_profile(claim, scope)
    ):
        return {"screening_status": "eligible", "screening_relevance_tier": "direct", "screening_scope_relation": "primary_target"}
    if admission == "out_of_scope" or contribution_relation in {"supports_scope", "uses_scope", "outside_scope"} or not _meets_admission_profile(claim, scope):
        return {"screening_status": "out_of_scope", "screening_relevance_tier": "irrelevant", "screening_scope_relation": "adjacent_only"}
    return _needs_evidence("claim frame and scope adjudication were structurally inconsistent")


def _meets_admission_profile(claim: dict[str, object], scope: ScopeCard) -> bool:
    """Apply the scope's durable admission contract to a model claim frame."""
    profile = scope.admission_profile
    if profile is None:
        return True
    if str(claim.get("claim_form", "")) not in profile.allowed_claim_forms:
        return False
    if str(claim.get("operating_context", "")) not in profile.allowed_operating_contexts:
        return False
    return not profile.requires_reusable_claim or str(claim.get("generality_claim", "")) == "reusable"


def _needs_evidence(reason: str) -> dict[str, object]:
    return {"screening_status": "needs_evidence", "screening_reason": reason, "screening_evidence": "", "screening_task_evidence": "", "screening_primary_task": "", "screening_primary_contribution": "", "screening_scope_relation": "none", "screening_scope_claim_basis": "unclear", "screening_scope_claim_evidence": "", "screening_confidence": 0.0, "screening_reviewed": False, "screening_relevance_tier": "unclear", "screening_contribution_role": "other", "screening_coverage_topics": "", "screening_publication_evidence": "unknown", "screening_reference_value": "limited"}


def _evidence_units(record: CorpusPaperRecord, abstract_chars: int) -> list[dict[str, str]]:
    units = [{"evidence_id": "title", "text": " ".join(record.title.split())}] if record.title.strip() else []
    abstract = " ".join(record.abstract[:abstract_chars].split())
    counter = 0
    for sentence in re.split(r"(?<=[.!?])\\s+(?=[A-Z0-9])", abstract):
        words = sentence.split()
        while words:
            fragment, words = " ".join(words[:72]).strip(), words[72:]
            if len(fragment) >= 12:
                counter += 1
                units.append({"evidence_id": f"abstract_{counter:02d}", "text": fragment})
    return units


def _evidence_ids(value: object) -> list[str]:
    return [str(item) for item in value[:2]] if isinstance(value, list) else []


def _evidence_text(ids: list[str], units: list[dict[str, str]]) -> str:
    by_id = {item["evidence_id"]: item["text"] for item in units}
    return " ".join(dict.fromkeys(by_id[item] for item in ids if item in by_id))


def _has_abstract_evidence(ids: list[str]) -> bool:
    return any(item.startswith("abstract_") for item in ids)


def _claims_fingerprint(records: list[CorpusPaperRecord]) -> str:
    return _fingerprint([{"record_id": record.record_id, "title": record.title, "abstract": record.abstract[:1800]} for record in records])


def _adjudication_fingerprint(records: list[CorpusPaperRecord], scope: ScopeCard) -> str:
    return _fingerprint({"claims": _claims_fingerprint(records), "scope": scope.model_dump(mode="json")})


def _fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _choice(value: object, allowed: set[str], fallback: str) -> str:
    candidate = str(value or "").strip()
    return candidate if candidate in allowed else fallback


def _short_text(value: object) -> str:
    return " ".join(str(value or "").split())[:160]


def _bounded_float(value: object, fallback: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return fallback


def _coverage_topics(value: object, allowed: list[str]) -> str:
    available = {topic.casefold(): topic for topic in allowed}
    values = value if isinstance(value, list) else []
    selected = [available[str(item).strip().casefold()] for item in values if str(item).strip().casefold() in available]
    return ";".join(dict.fromkeys(selected))
