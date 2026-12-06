"""Prepare a paper PDF as an evidence-backed novelty-evaluation input."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from novelty_eva.llm.client import LLMClient
from novelty_eva.llm.parser import LLMJsonParser
from novelty_eva.research.evidence_pack import PaperEvidencePackBuilder
from novelty_eva.research.pdf_parser import ResearchPdfParser
from novelty_eva.schemas.evaluation import IdeaInput
from novelty_eva.schemas.research import PaperEvidencePack
from novelty_eva.schemas.taxonomy import PaperTaxonomyExtraction, TaxonomyIdeaCard
from novelty_eva.taxonomy.extraction import TaxonomyPaperExtractor


@dataclass(frozen=True)
class PaperEvaluationInput:
    """One parsed paper, extracted contribution pair, and match-ready card."""

    idea: IdeaInput
    idea_card: TaxonomyIdeaCard
    extraction: PaperTaxonomyExtraction
    evidence_pack: PaperEvidencePack
    source: dict[str, object]
    identity_masked_for_matching: bool


class PaperInputPreparer:
    """Turn a PDF into the same primary contribution contract used by the space."""

    def __init__(
        self,
        client: LLMClient,
        *,
        parser: ResearchPdfParser | None = None,
        evidence_builder: PaperEvidencePackBuilder | None = None,
        extractor: TaxonomyPaperExtractor | None = None,
        trace_dir: Path | None = None,
    ):
        self.parser = parser or ResearchPdfParser()
        self.evidence_builder = evidence_builder or PaperEvidencePackBuilder()
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.extractor = extractor or TaxonomyPaperExtractor(
            client,
            trace_dir=self.trace_dir / "contribution_extraction" if self.trace_dir else None,
        )
        self.client = client
        self.json_parser = LLMJsonParser()

    def prepare(
        self,
        pdf_path: Path,
        *,
        max_chars: int = 12000,
        mask_identity_for_matching: bool = False,
    ) -> PaperEvaluationInput:
        """Parse and extract one paper's primary contribution pair."""
        pdf_path = Path(pdf_path).expanduser().resolve()
        if not pdf_path.is_file():
            raise FileNotFoundError(f"paper input does not exist: {pdf_path}")
        if pdf_path.suffix.casefold() != ".pdf":
            raise ValueError(f"paper input must be a PDF: {pdf_path}")
        paper_id = _content_id(pdf_path)
        parsed = self.parser.parse(pdf_path, paper_id=paper_id)
        focus_text = " ".join(part for part in [parsed.title, parsed.abstract] if part).strip()
        evidence_pack = self.evidence_builder.build(parsed, focus_text=focus_text, max_chars=max_chars)
        extraction = self.extractor.extract_one(parsed, evidence_pack)
        if extraction.needs_more_evidence and len(parsed.paper_text) > evidence_pack.char_count:
            recovery_budget = min(18000, max(14000, max_chars))
            if recovery_budget > evidence_pack.max_chars:
                evidence_pack = self.evidence_builder.build(parsed, focus_text=focus_text, max_chars=recovery_budget)
                extraction = self.extractor.extract_one(parsed, evidence_pack)
        if extraction.needs_more_evidence or len(extraction.contributions) != 1:
            request = extraction.evidence_request or "Insufficient paper evidence to extract a single main contribution pair"
            raise ValueError(request)
        contribution = extraction.contributions[0]
        raw_card = TaxonomyIdeaCard(problem=contribution.problem, solution=contribution.solution)
        matching_card = self._matching_card(extraction, raw_card, mask_identity_for_matching)
        idea = IdeaInput(
            idea_id=paper_id,
            title=parsed.title,
            problem_text="\n".join([matching_card.problem.definition, matching_card.problem.summary]),
            solution_text="\n".join([matching_card.solution.definition, matching_card.solution.summary]),
        )
        return PaperEvaluationInput(
            idea=idea,
            idea_card=matching_card,
            extraction=extraction,
            evidence_pack=evidence_pack,
            source={
                "input_type": "paper_pdf",
                "paper_id": paper_id,
                "source_path": str(pdf_path),
                "title": parsed.title,
                "year": parsed.year,
                "venue": parsed.venue,
                "parse_engine": parsed.parse_engine,
                "parse_status": parsed.parse_status,
                "source_char_count": len(parsed.paper_text),
            },
            identity_masked_for_matching=mask_identity_for_matching,
        )

    def _matching_card(
        self,
        extraction: PaperTaxonomyExtraction,
        raw_card: TaxonomyIdeaCard,
        mask_identity: bool,
    ) -> TaxonomyIdeaCard:
        if not mask_identity:
            return raw_card
        prompt = """Create a source-neutral matching card from an already extracted paper contribution.
Preserve the research object, task, unmet need, technical mechanism, key components, and constraints. The result will be matched against a historical paper space.
Return only JSON in this exact form:
{"problem":{"label":"...","definition":"...","summary":"...","evidence":[]},"solution":{"label":"...","definition":"...","summary":"...","evidence":[]}}
Exclude paper title, author names, DOI, URL, file name, named system or model names, citation labels, and other source-specific identifiers. The source contribution and its evidence are retained outside this matching card."""
        payload = {
            "source_identity": {
                "paper_id": extraction.paper_id,
                "title": extraction.title,
                "year": extraction.year,
                "venue": extraction.venue,
            },
            "contribution": extraction.contributions[0].model_dump(mode="json"),
        }
        request_prompt = prompt
        last_error: Exception | None = None
        for attempt in range(2):
            raw = self.client.complete(
                request_prompt,
                json.dumps(payload, ensure_ascii=False),
                timeout_seconds=240,
                max_tokens=3600,
                retries=1,
            )
            self._trace(f"matching_card_{extraction.paper_id}_{attempt}", raw)
            try:
                return self._parse_matching_card(raw)
            except Exception as exc:
                last_error = exc
                request_prompt = (
                    f"{prompt}\n\nThe previous response was not a valid matching card. "
                    "Return one complete JSON object in the required form, with no prose before or after it."
                )
        raise last_error or ValueError("matching card did not produce a valid document")

    def _parse_matching_card(self, raw: str) -> TaxonomyIdeaCard:
        """Keep matching cards limited to their semantic fields.

        The source extraction retains evidence.  The matching contract excludes
        it, so model echoes of source evidence cannot enter the comparison path.
        """
        payload = self.json_parser.load_json(raw)
        if not isinstance(payload, dict):
            raise ValueError("matching card must be a JSON object")
        for side in ("problem", "solution"):
            draft = payload.get(side)
            if isinstance(draft, dict):
                draft["evidence"] = []
        return TaxonomyIdeaCard.model_validate(payload)

    def _trace(self, name: str, text: str) -> None:
        if self.trace_dir is None:
            return
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        (self.trace_dir / f"{name}.txt").write_text(text, encoding="utf-8")


def _content_id(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return f"input_pdf_{digest}"
