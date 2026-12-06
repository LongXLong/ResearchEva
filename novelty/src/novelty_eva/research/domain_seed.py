"""Derive the field-level construction seed from one paper's primary contribution.

A space is built from a *research field* boundary, not from the triggering
paper's own solution.  The paper's primary contribution remains the evaluation
input; this builder produces the separate field-level description that is fed
to ``auto-research --idea`` and to every downstream scope/query/screening model.

The paper is only grounding: the generated problem must be the problem the field
shares, and the generated solution text must list alternative method families,
not the triggering paper's required recipe.  Generation failure is fatal for the
build path — callers must never silently fall back to the paper contribution.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from novelty_eva.llm.client import LLMClient
from novelty_eva.llm.parser import LLMJsonParser
from novelty_eva.schemas.evaluation import IdeaInput
from novelty_eva.schemas.research import DomainScopeSeed
from novelty_eva.schemas.taxonomy import PaperTaxonomyExtraction

SCOPE_TITLE_SUFFIX = " research scope"


class DomainSeedBuilder:
    """Turn one paper contribution into a field-level space-construction seed."""

    def __init__(self, client: LLMClient, *, trace_path: Path | None = None):
        self.client = client
        self.parser = LLMJsonParser()
        self.trace_path = Path(trace_path) if trace_path else None

    def build(
        self,
        paper_idea: IdeaInput,
        extraction: PaperTaxonomyExtraction | None = None,
        *,
        user_domain: str | None = None,
    ) -> DomainScopeSeed:
        declared_domain = " ".join(str(user_domain or "").split())
        payload = {
            "declared_domain": declared_domain,
            "paper_primary_contribution": {
                "title": paper_idea.title or "",
                "problem_text": paper_idea.problem_text,
                "solution_text": paper_idea.solution_text,
            },
        }
        if extraction is not None and extraction.contributions:
            payload["contribution_card"] = extraction.contributions[0].model_dump(
                mode="json", exclude={"relation_evidence"}
            )
        request_text = json.dumps(payload, ensure_ascii=False)
        self._trace_request(request_text)
        raw = self.client.complete(
            self._prompt(),
            request_text,
            timeout_seconds=180,
            max_tokens=1800,
            retries=1,
        )
        self._trace(raw)
        try:
            parsed = self.parser.load_json(raw)
            if not isinstance(parsed, dict):
                raise ValueError("domain scope seed must be a JSON object")
            inferred_domain = " ".join(str(parsed.get("domain") or "").split())
            # An explicit user domain fixes the construction boundary; model output cannot replace it.
            domain = declared_domain or inferred_domain
            title = " ".join(str(parsed.get("title") or "").split())
            problem = str(parsed.get("problem_text") or "").strip()
            solution = str(parsed.get("solution_text") or "").strip()
            if not domain or not problem or not solution:
                raise ValueError("domain scope seed requires domain, problem_text and solution_text")
            if declared_domain and (not title or declared_domain.casefold() not in title.casefold()):
                # The title must also stay within the specified domain, not merely change --domain.
                title = f"{declared_domain}{SCOPE_TITLE_SUFFIX}"
        except Exception as exc:
            raise ValueError(f"Domain-level construction description failed (unparseable output): {exc}") from exc
        if SCOPE_TITLE_SUFFIX not in title:
            title = f"{domain}{SCOPE_TITLE_SUFFIX}" if not title else f"{title}{SCOPE_TITLE_SUFFIX}"
        idea = IdeaInput(
            idea_id=f"domain_{paper_idea.idea_id}",
            title=title,
            problem_text=problem,
            solution_text=solution,
        )
        return DomainScopeSeed(
            domain=domain,
            idea=idea,
            declared_domain=declared_domain or None,
            domain_source="user" if declared_domain else "inferred_from_paper",
            source_paper_id=paper_idea.idea_id,
            generated_at=datetime.now().isoformat(),
            generator_contract="domain_scope_seed.v2",
        )

    @staticmethod
    def _prompt() -> str:
        return """You define the research-field scope for a reusable literature reference space.
You are given one paper's primary contribution only as grounding evidence. Do not turn that paper's solution into the admission condition for other papers, and do not name the paper, its authors, its system names, or its venue.

If declared_domain is non-empty, it is the user's explicit field boundary. Use it exactly as the field: domain must equal declared_domain, title must describe that same field, and problem_text and solution_text must be about that field as evidenced by the paper. Do not replace, broaden, narrow, or rename the declared field. If declared_domain is empty, infer the field from the paper.

Derive the scientific or technical field that this paper belongs to and state it at field level:
- domain: a concise name of the research field, not the paper title and not a single method.
- title: "<field name> research scope", exactly this shape.
- problem_text: the shared scientific or technical problem the field addresses. It must be broader than the supplied paper's specific task while still naming the concrete phenomenon, decision, or capability at stake. Do not describe the supplied paper's particular method here.
- solution_text: the representative families of methods in the field. Each family is an alternative or complementary research route, not a requirement that every candidate paper must satisfy. Do not list the supplied paper's system as a required component.

Scope-width test to apply when writing the field boundary:
- A prior work qualifies when its primary contribution directly advances the shared field problem, even if it uses a different approach or targets only one part of the problem.
- A work does not qualify merely because it shares generic technical words or a common application scenario with the supplied paper.
- Do not require candidates to reproduce or cite the supplied paper's specific mechanism.

Return only JSON in this exact form, with no prose before or after it:
{"domain":"...","title":"... research scope","problem_text":"...","solution_text":"..."}

Write problem_text and solution_text as self-contained scientific prose. Keep solution_text as a list of method families in running prose; do not enumerate mandatory conjunctive conditions."""

    def _trace(self, raw: str) -> None:
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_path.write_text(raw, encoding="utf-8")

    def _trace_request(self, payload: str) -> None:
        """Archive the exact grounding payload sent to the model for audit."""
        if self.trace_path is None:
            return
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_path.with_name("domain_seed_request.json").write_text(payload, encoding="utf-8")
