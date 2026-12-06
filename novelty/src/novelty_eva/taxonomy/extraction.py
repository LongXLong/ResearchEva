"""Qwen-driven screening and evidence-grounded paper contribution extraction."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from novelty_eva.llm.client import LLMClient
from novelty_eva.llm.parser import LLMJsonParser
from novelty_eva.schemas.common import Evidence, EvidenceInstance
from novelty_eva.schemas.research import CorpusPaperRecord, PaperEvidencePack, ParsedPaper, ScopeCard
from novelty_eva.schemas.taxonomy import PaperTaxonomyExtraction


class TaxonomyRelevanceScreener:
    """Screen one merged candidate pool with a local construction model."""

    batch_size = 4
    abstract_chars = 1800

    def __init__(self, client: LLMClient, *, trace_dir: Path | None = None):
        self.client = client
        self.parser = LLMJsonParser()
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.diagnostics: list[dict[str, object]] = []

    def screen(
        self,
        records: list[CorpusPaperRecord],
        scope: ScopeCard,
        coverage_topics: list[str] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        progress_every_batches: int = 10,
    ) -> list[CorpusPaperRecord]:
        decisions: dict[str, dict[str, object]] = {}
        for offset in range(0, len(records), self.batch_size):
            batch = records[offset : offset + self.batch_size]
            batch_number = offset // self.batch_size + 1
            decisions.update(self._screen_batch(batch, scope, coverage_topics or scope.coverage_topics, batch_number))
            self._recover_missing_screening_decisions(
                decisions, batch, scope, coverage_topics or scope.coverage_topics, batch_number
            )
            completed = min(offset + len(batch), len(records))
            if progress_callback and (
                (offset // self.batch_size + 1) % max(1, progress_every_batches) == 0
                or completed == len(records)
            ):
                progress_callback(completed, len(records))
        output: list[CorpusPaperRecord] = []
        for record in records:
            decision = decisions.get(record.record_id)
            if decision is None:
                output.append(record.model_copy(update={
                    "screening_status": "needs_evidence",
                    "screening_reason": "screening response did not contain this record",
                    "screening_evidence": "",
                    "screening_task_evidence": "",
                    "screening_primary_task": "",
                    "screening_primary_contribution": "",
                    "screening_scope_relation": "",
                    "screening_confidence": 0.0,
                    "screening_reviewed": False,
                    "screening_relevance_tier": "unclear",
                }))
                continue
            status = str(decision.get("status", "needs_evidence"))
            output.append(record.model_copy(update={
                "screening_status": status,
                "screening_reason": str(decision.get("reason", "screening needs evidence")),
                "screening_evidence": str(decision.get("connection_evidence", "")),
                "screening_task_evidence": str(decision.get("task_evidence", "")),
                "screening_primary_task": str(decision.get("primary_task", "")),
                "screening_primary_contribution": str(decision.get("primary_contribution", "")),
                "screening_scope_relation": str(decision.get("scope_relation", "none")),
                "screening_scope_claim_basis": str(decision.get("scope_claim_basis", "unclear")),
                "screening_scope_claim_evidence": str(decision.get("scope_claim_evidence", "")),
                "screening_confidence": float(decision.get("confidence", 0.0)),
                "screening_reviewed": True,
                "screening_relevance_tier": str(decision.get("relevance_tier", "unclear")),
                "screening_contribution_role": str(decision.get("contribution_role", "other")),
                "screening_coverage_topics": str(decision.get("coverage_topics", "")),
                "screening_publication_evidence": str(decision.get("publication_evidence", "unknown")),
                "screening_reference_value": str(decision.get("reference_value", "limited")),
            }))
        return output

    def _screen_batch(
        self,
        records: list[CorpusPaperRecord],
        scope: ScopeCard,
        coverage_topics: list[str],
        batch_number: int | str,
    ) -> dict[str, dict[str, object]]:
        prompt = """You screen academic papers for a reusable scientific reference space.
Read every paper against the supplied ScopeCard. Determine its primary task and primary claimed contribution before making any scope judgement. The same semantic standard applies to automatically retrieved and manually supplied records.

Return only JSON in this exact form, with exactly one decision for every supplied record_id and no prose outside JSON:
{"decisions":[{"record_id":"...","primary_task":"concise statement of the paper's primary research object or task","primary_contribution":"concise statement of the paper's primary claimed contribution","object_match":"matches|does_not_match|unclear","contribution_match":"matches|does_not_match|unclear","contribution_locus":"general_advance|scope_resource|qualified_application|contextual_use|adjacent|unclear","application_fit":"not_applicable|qualified|unqualified|unclear","exclusion_match":"yes|no|unclear","contribution_role":"method|empirical_study|benchmark_or_dataset|measurement_or_analysis|survey_or_review|system_or_tool|other","coverage_topics":["topic from allowed list"],"publication_evidence":"peer_reviewed|preprint_or_report|unknown","reference_value":"high|standard|limited","scope_claim_basis":"paper_goal|paper_contribution|paper_evaluation|background_only|unclear","confidence":0.0,"task_evidence_ids":["evidence-unit id"],"scope_claim_evidence_ids":["evidence-unit id"],"connection_evidence_ids":["evidence-unit id"],"reason":"brief evidence-grounded reason"}]}

object_match tests whether the paper's primary task concerns ScopeCard.research_object. contribution_match tests whether its primary claimed contribution satisfies ScopeCard.contribution_boundary. Treat ScopeCard.contribution_boundary as the final admission constraint: topical similarity, a prerequisite capability, a generic optimization, or an infrastructure improvement never establishes contribution_match by itself. exclusion_match tests whether the contribution belongs to ScopeCard.exclusion_boundary.

contribution_locus states the semantic role of the paper itself. general_advance is a method, theory, benchmark, or evaluation that advances the research object across relevant settings. scope_resource is a scope-specific dataset, benchmark, measurement, survey, or tool whose stated purpose supports study of the research object. A research method never belongs to scope_resource: it is general_advance when it is reusable and scope-central, qualified_application when it supplies controlled domain evidence about a reusable scope mechanism, or adjacent when its primary claim remains task-specific. qualified_application is an external-domain paper whose primary claim introduces a reusable scope mechanism or reports a controlled evaluation that yields evidence about that mechanism. contextual_use describes task adaptation, workflow integration, deployment, or use of an established capability where the principal claim remains in the external domain. adjacent describes a neighbouring research objective or generic technique. application_fit is qualified only for qualified_application, unqualified for contextual_use, and not_applicable for the other loci.

Use needs evidence values when the supplied text cannot support the semantic decision. A scope-admitted paper needs nonempty primary_task, primary_contribution, task_evidence_ids, scope_claim_evidence_ids, connection_evidence_ids, and a scope_claim_basis of paper_goal, paper_contribution, or paper_evaluation. Every evidence-id field cites one or two IDs from the same paper's supplied evidence_units. Cite IDs only; never copy, paraphrase, combine, or invent excerpts. Assign zero to three coverage topics chosen only from the supplied allowed list. primary_task, primary_contribution, and reason each contain at most 160 characters. Classify publication_evidence only from explicit bibliographic metadata. reference_value evaluates evidence-supported scientific contribution rather than reputation or source channel."""
        payload = {
            "scope_card": scope.prompt_context(),
            "allowed_coverage_topics": coverage_topics,
            "papers": [
                {
                    "record_id": record.record_id,
                    "title": record.title,
                    "abstract": record.abstract[: self.abstract_chars],
                    "evidence_units": _screen_evidence_units(record, self.abstract_chars),
                    "venue": record.venue,
                    "year": record.year,
                    "doi": record.doi,
                    "url": record.url,
                    "source": record.source or record.source_db,
                }
                for record in records
            ],
        }
        try:
            raw = self.client.complete(prompt, json.dumps(payload, ensure_ascii=False), timeout_seconds=180, max_tokens=2800, retries=1)
            self._trace("screening", batch_number, raw)
            data = json.loads(self.parser._extract_json(raw))
        except Exception as exc:
            self.diagnostics.append({"stage": "metadata_screening", "batch": batch_number, "error": f"{type(exc).__name__}: {exc}"})
            return {}
        records_by_id = {record.record_id: record for record in records}
        evidence_units_by_record = {
            record.record_id: _screen_evidence_units(record, self.abstract_chars)
            for record in records
        }
        out: dict[str, dict[str, object]] = {}
        for item in data.get("decisions", []) if isinstance(data, dict) else []:
            if not isinstance(item, dict):
                continue
            record_id = str(item.get("record_id", ""))
            if record_id not in records_by_id:
                continue
            record = records_by_id[record_id]
            evidence_units = evidence_units_by_record[record_id]
            task_evidence = _evidence_from_ids(item.get("task_evidence_ids"), evidence_units)
            scope_claim_evidence = _evidence_from_ids(item.get("scope_claim_evidence_ids"), evidence_units)
            connection_evidence = _evidence_from_ids(item.get("connection_evidence_ids"), evidence_units)
            scope_claim_basis = _choice(
                item.get("scope_claim_basis"),
                {"paper_goal", "paper_contribution", "paper_evaluation", "background_only", "unclear"},
                "unclear",
            )
            contribution_role = _choice(
                item.get("contribution_role"),
                {"method", "empirical_study", "benchmark_or_dataset", "measurement_or_analysis", "survey_or_review", "system_or_tool", "other"},
                "other",
            )
            primary_task = str(item.get("primary_task", "")).strip()
            primary_contribution = str(item.get("primary_contribution", "")).strip()
            outcome = _derive_screening_outcome(
                item,
                primary_task=primary_task,
                primary_contribution=primary_contribution,
                task_evidence=task_evidence,
                scope_claim_evidence=scope_claim_evidence,
                connection_evidence=connection_evidence,
                scope_claim_basis=scope_claim_basis,
                contribution_role=contribution_role,
            )
            out[record_id] = {
                **outcome,
                "scope_claim_basis": scope_claim_basis,
                "primary_task": primary_task,
                "primary_contribution": primary_contribution,
                "task_evidence": task_evidence,
                "scope_claim_evidence": scope_claim_evidence,
                "connection_evidence": connection_evidence,
                "contribution_role": contribution_role,
                "coverage_topics": _coverage_topics(item.get("coverage_topics"), coverage_topics),
                "publication_evidence": _choice(item.get("publication_evidence"), {"peer_reviewed", "preprint_or_report", "unknown"}, "unknown"),
                "reference_value": _choice(item.get("reference_value"), {"high", "standard", "limited"}, "standard"),
                "confidence": _bounded_float(item.get("confidence"), 0.5),
                "reason": str(item.get("reason", "local-model screening")),
            }
        return out

    def _recover_missing_screening_decisions(
        self,
        decisions: dict[str, dict[str, object]],
        records: list[CorpusPaperRecord],
        scope: ScopeCard,
        coverage_topics: list[str],
        batch_number: int,
    ) -> None:
        """Recover response omissions before any record is marked evidence-incomplete."""
        missing = [record for record in records if record.record_id not in decisions]
        if not missing:
            return
        self.diagnostics.append({
            "stage": "metadata_screening_response_coverage",
            "batch": batch_number,
            "missing_record_ids": [record.record_id for record in missing],
        })
        for retry_number, record in enumerate(missing, start=1):
            recovered = self._screen_batch(
                [record], scope, coverage_topics, f"{batch_number:04d}_retry_{retry_number:02d}"
            )
            decisions.update(recovered)
            if record.record_id not in recovered:
                self.diagnostics.append({
                    "stage": "metadata_screening_single_record_recovery",
                    "record_id": record.record_id,
                    "error": "model response did not contain the requested record",
                })

    def _trace(self, stage: str, number: int | str, text: str) -> None:
        if self.trace_dir is None:
            return
        target = self.trace_dir / stage
        target.mkdir(parents=True, exist_ok=True)
        suffix = f"{number:04d}" if isinstance(number, int) else str(number)
        (target / f"batch_{suffix}.txt").write_text(text, encoding="utf-8")


class TaxonomyPaperExtractor:
    """Extract one or more complete problem-solution contribution pairs per paper."""

    def __init__(self, client: LLMClient, *, trace_dir: Path | None = None):
        self.client = client
        self.parser = LLMJsonParser()
        self.trace_dir = Path(trace_dir) if trace_dir else None

    def extract_many(
        self,
        papers: list[ParsedPaper],
        packs: dict[str, PaperEvidencePack],
        *,
        scope_card: ScopeCard | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[PaperTaxonomyExtraction]:
        extractions: list[PaperTaxonomyExtraction] = []
        for index, paper in enumerate(papers, start=1):
            pack = packs.get(paper.paper_id)
            if pack is None:
                continue
            extraction = self.extract_one(paper, pack, scope_card=scope_card)
            extractions.append(extraction)
            if progress:
                progress(index, len(papers))
        return extractions

    def extract_one(
        self,
        paper: ParsedPaper,
        pack: PaperEvidencePack,
        *,
        scope_card: ScopeCard | None = None,
    ) -> PaperTaxonomyExtraction:
        prompt = """You extract historical scientific contributions for a reusable novelty reference space.
Each retained paper yields exactly one primary contribution pair. The problem tree and solution tree use one paper as their minimum leaf unit, so every paper must map to one research problem, one technical solution, and one evidence-backed relation. A method component, implementation detail, tool integration, evaluation setting, outcome, business value, limitation, or future-work statement must be absorbed into the primary pair when relevant; it must never create a second pair.

Return only JSON matching this shape:
{"paper_id":"...","extraction_contract_version":"3.2","title":"...","year":2024,"venue":"...","needs_more_evidence":false,"evidence_request":"","contributions":[{"contribution_id":"primary","contribution_scope":"primary","centrality_rationale":"brief evidence-grounded explanation","problem":{"label":"...","definition":"...","summary":"...","evidence":[{"paper_id":"...","source_location":"section/page","quote":"short supporting quotation"}]},"solution":{"label":"...","definition":"...","summary":"...","evidence":[{"paper_id":"...","source_location":"section/page","quote":"short supporting quotation"}]},"relation_type":"solves|mitigates|enables|extends|evaluates","validation_level":"claim_only|experimental|benchmark|real_world","relation_evidence":[{"paper_id":"...","contribution_id":"primary","source_location":"section/page","quote":"quotation explicitly connecting the solution to the problem"}]}]}

The primary pair must describe the paper's principal research claim. The problem field states the research object, task, and unmet need; the solution field states the principal technical mechanism. The supplied ScopeCard defines the reference-space boundary only; use it to express an admitted paper's contribution at the appropriate scientific level, never to invent a contribution absent from the paper. Every evidence item must derive from the supplied paper evidence. Set needs_more_evidence to true only when the supplied text cannot establish a defensible pair, then keep contributions empty and state the requested section in evidence_request."""
        payload = {
            "paper": {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "year": paper.year,
                "venue": paper.venue,
                "parse_status": paper.parse_status,
            },
            "scope_card": scope_card.prompt_context() if scope_card else None,
            "evidence_pack": pack.text,
            "selected_sections": [item.model_dump(mode="json") for item in pack.selected_sections],
        }
        request_prompt = prompt
        last_error: Exception | None = None
        for attempt in range(2):
            raw = self.client.complete(request_prompt, json.dumps(payload, ensure_ascii=False), timeout_seconds=240, max_tokens=5000, retries=1)
            self._trace(f"{paper.paper_id}_{attempt}", raw)
            try:
                extraction = self.parser.parse_model(raw, PaperTaxonomyExtraction)
                return self._bind_trusted_metadata(extraction, paper)
            except Exception as exc:
                last_error = exc
                request_prompt = (
                    f"{prompt}\n\nThe previous response violated the contribution contract. "
                    "Return one complete JSON document with exactly one primary contribution pair."
                )
        raise last_error or ValueError("contribution extraction did not produce a valid document")

    @staticmethod
    def _bind_trusted_metadata(extraction: PaperTaxonomyExtraction, paper: ParsedPaper) -> PaperTaxonomyExtraction:
        payload = extraction.model_dump(mode="json")
        payload.update({
            "paper_id": paper.paper_id,
            "title": paper.title,
            "year": paper.year,
            "venue": paper.venue,
            "extraction_contract_version": "3.2",
        })
        for contribution in payload.get("contributions", []):
            contribution_id = contribution["contribution_id"]
            for side in (contribution.get("problem", {}), contribution.get("solution", {})):
                for evidence in side.get("evidence", []):
                    evidence.update({
                        "paper_id": paper.paper_id,
                        "title": evidence.get("title") or paper.title,
                        "year": evidence.get("year") or paper.year,
                        "venue": evidence.get("venue") or paper.venue,
                    })
            for evidence in contribution.get("relation_evidence", []):
                evidence.update({
                    "paper_id": paper.paper_id,
                    "contribution_id": contribution_id,
                    "title": evidence.get("title") or paper.title,
                    "year": evidence.get("year") or paper.year,
                    "venue": evidence.get("venue") or paper.venue,
                })
        return PaperTaxonomyExtraction.model_validate(payload)

    def _trace(self, paper_id: str, text: str) -> None:
        if self.trace_dir is None:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        (self.trace_dir / f"{paper_id}.txt").write_text(text, encoding="utf-8")


def _bounded_float(value: object, fallback: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    return max(0.0, min(1.0, parsed))


def _choice(value: object, allowed: set[str], fallback: str) -> str:
    candidate = str(value or "").strip()
    return candidate if candidate in allowed else fallback


def _derive_screening_outcome(
    item: dict[str, object],
    *,
    primary_task: str,
    primary_contribution: str,
    task_evidence: str,
    scope_claim_evidence: str,
    connection_evidence: str,
    scope_claim_basis: str,
    contribution_role: str,
) -> dict[str, str]:
    """Map one evidence-grounded semantic judgement to stable space admission fields."""
    object_match = _choice(item.get("object_match"), {"matches", "does_not_match", "unclear"}, "unclear")
    contribution_match = _choice(item.get("contribution_match"), {"matches", "does_not_match", "unclear"}, "unclear")
    contribution_locus = _choice(
        item.get("contribution_locus"),
        {"general_advance", "scope_resource", "qualified_application", "contextual_use", "adjacent", "unclear"},
        "unclear",
    )
    application_fit = _choice(item.get("application_fit"), {"not_applicable", "qualified", "unqualified", "unclear"}, "unclear")
    exclusion_match = _choice(item.get("exclusion_match"), {"yes", "no", "unclear"}, "unclear")
    has_task = bool(primary_task and task_evidence)
    has_claim_chain = bool(
        primary_task
        and primary_contribution
        and task_evidence
        and scope_claim_evidence
        and connection_evidence
        and scope_claim_basis in {"paper_goal", "paper_contribution", "paper_evaluation"}
    )

    if not has_task:
        return _screening_needs_evidence("screening lacked a verifiable primary-task excerpt")
    if exclusion_match == "yes" or object_match == "does_not_match" or contribution_match == "does_not_match":
        return {"status": "out_of_scope", "relevance_tier": "irrelevant", "scope_relation": "adjacent_only"}
    if object_match != "matches" or contribution_match != "matches" or exclusion_match != "no":
        return _screening_needs_evidence("screening could not establish the paper's scope boundary")
    if contribution_locus in {"contextual_use", "adjacent"}:
        return {"status": "out_of_scope", "relevance_tier": "irrelevant", "scope_relation": "adjacent_only"}
    if not has_claim_chain:
        return _screening_needs_evidence("screening lacked a verifiable paper-claim evidence chain")
    if contribution_locus == "general_advance":
        return {"status": "eligible", "relevance_tier": "direct", "scope_relation": "primary_target"}
    if contribution_locus == "scope_resource" and contribution_role in {
        "benchmark_or_dataset",
        "measurement_or_analysis",
        "survey_or_review",
        "system_or_tool",
    }:
        return {"status": "eligible", "relevance_tier": "supporting", "scope_relation": "targeted_enabler"}
    if contribution_locus == "scope_resource":
        return _screening_needs_evidence("screening assigned a research method to a resource-only contribution role")
    if contribution_locus == "qualified_application" and application_fit == "qualified":
        return {"status": "eligible", "relevance_tier": "supporting", "scope_relation": "targeted_evaluation"}
    return _screening_needs_evidence("screening produced an inconsistent semantic contribution role")


def _coverage_topics(value: object, allowed: list[str]) -> str:
    by_key = {topic.casefold(): topic for topic in allowed}
    values = value if isinstance(value, list) else []
    selected: list[str] = []
    for item in values:
        topic = by_key.get(str(item).strip().casefold())
        if topic and topic not in selected:
            selected.append(topic)
    return ";".join(selected[:3])


def _screen_evidence_units(record: CorpusPaperRecord, abstract_chars: int) -> list[dict[str, str]]:
    """Expose stable, source-derived citation units to the screening model."""
    units: list[dict[str, str]] = []
    title = " ".join(record.title.split())
    if title:
        units.append({"evidence_id": "title", "text": title})
    abstract = " ".join(record.abstract[:abstract_chars].split())
    sentences = re.split(r"(?<=[.!?])\\s+(?=[A-Z0-9])", abstract)
    counter = 0
    for sentence in sentences:
        words = sentence.split()
        while words:
            fragment = " ".join(words[:72]).strip()
            words = words[72:]
            if len(fragment) < 12:
                continue
            counter += 1
            units.append({"evidence_id": f"abstract_{counter:02d}", "text": fragment})
    return units


def _evidence_from_ids(value: object, units: list[dict[str, str]]) -> str:
    by_id = {unit["evidence_id"]: unit["text"] for unit in units}
    requested = value if isinstance(value, list) else []
    selected: list[str] = []
    for evidence_id in requested[:2]:
        text = by_id.get(str(evidence_id))
        if text and text not in selected:
            selected.append(text)
    return " ".join(selected)


def _screening_needs_evidence(reason: str) -> dict[str, object]:
    return {
        "status": "needs_evidence",
        "relevance_tier": "unclear",
        "scope_relation": "none",
        "scope_claim_basis": "unclear",
        "scope_claim_evidence": "",
        "primary_task": "",
        "task_evidence": "",
        "connection_evidence": "",
        "confidence": 0.0,
        "reason": reason,
    }
