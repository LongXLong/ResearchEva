"""Plan literature-search queries from a research idea."""

from __future__ import annotations

import json
import re
from collections import Counter

from novelty_eva.llm.client import LLMClient
from novelty_eva.llm.parser import LLMJsonParser
from novelty_eva.schemas.evaluation import IdeaInput
from novelty_eva.schemas.research import CorpusPaperRecord, PlannedSearchQuery, ResearchQueryPlan, ScopeCard
from novelty_eva.utils.exceptions import LLMConfigurationError, LLMOutputParseError


STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "using", "based",
    "research", "problem", "solution", "method", "approach", "system", "paper",
    "novel", "new", "improve", "improved", "automatic", "evaluation", "evaluate",
    "detect", "study", "studies", "towards", "toward", "via", "can", "will",
    "through",
}

OPERATIONAL_QUERY_TERMS = {
    "python", "library", "libraries", "script", "scripts", "json", "yaml", "csv",
    "filepath", "filepaths", "directory", "directories", "runtime", "environment",
}

class ResearchQueryGenerator:
    """Create compact academic search strings from idea text."""

    def generate(self, idea: IdeaInput, domain: str | None = None, max_terms: int = 12) -> str:
        """Return the primary query from a structured query plan."""
        return ResearchQueryPlanner().plan(idea, domain, max_terms=max_terms).primary_query


class ResearchQueryPlanner:
    """Create a balanced multi-query search plan for reference-space construction."""

    def __init__(self, client: LLMClient | None = None, parser: LLMJsonParser | None = None):
        self.client = client
        self.parser = parser or LLMJsonParser()

    def plan(
        self,
        idea: IdeaInput,
        domain: str | None = None,
        max_terms: int = 12,
        max_queries: int = 8,
        seed_papers: list[CorpusPaperRecord] | None = None,
        scope_card: ScopeCard | None = None,
        require_model: bool = False,
    ) -> ResearchQueryPlan:
        """Return an LLM-planned query set, with offline fallback when permitted."""
        max_queries = max(1, max_queries)
        fallback = self._heuristic_plan(idea, domain, max_terms=max_terms)
        if self.client is None:
            if require_model:
                raise LLMConfigurationError("LLM query planning is required for corpus collection")
            return fallback.model_copy(update={"queries": fallback.queries[:max_queries]})
        try:
            planning_input = {
                "domain": domain or "",
                "idea": idea.model_dump(mode="json"),
                "scope_card": scope_card.prompt_context() if scope_card else None,
                "fallback_plan": fallback.model_dump(mode="json"),
                "representative_seed_evidence": _seed_paper_context(seed_papers or []),
            }
            raw = self.client.complete(
                self._planner_prompt(max_queries),
                json.dumps(planning_input, ensure_ascii=False),
                timeout_seconds=180,
                max_tokens=1600,
                retries=1,
            )
            planned = self.parser.parse_model(raw, ResearchQueryPlan)
            self._validate_model_plan(planned, max_queries=max_queries, require_complete_coverage=False)
            normalized = self._normalize_plan(
                planned,
                None if require_model else fallback,
                max_queries=max_queries,
            )
            report = query_coverage_report(normalized)
            if report["missing_topics"]:
                raw = self.client.complete(
                    self._coverage_repair_prompt(max_queries),
                    json.dumps({"planning_input": planning_input, "draft_plan": normalized.model_dump(mode="json"), "coverage_report": report}, ensure_ascii=False),
                    timeout_seconds=180,
                    max_tokens=1600,
                    retries=1,
                )
                repaired = self.parser.parse_model(raw, ResearchQueryPlan)
                self._validate_model_plan(repaired, max_queries=max_queries, require_complete_coverage=True)
                normalized = self._normalize_plan(
                    repaired,
                    None if require_model else fallback,
                    max_queries=max_queries,
                )
            self._validate_model_plan(normalized, max_queries=max_queries, require_complete_coverage=True)
            return normalized
        except Exception as exc:
            if require_model:
                raise LLMOutputParseError(
                    "LLM query planning failed; corpus collection stopped before retrieval: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            return fallback.model_copy(update={"queries": fallback.queries[:max_queries]})

    def _heuristic_plan(
        self,
        idea: IdeaInput,
        domain: str | None,
        max_terms: int,
    ) -> ResearchQueryPlan:
        domain_text = " ".join((domain or "").split())
        title_text = idea.title or ""
        problem_terms = self._keywords(" ".join([title_text, idea.problem_text]), max_terms=max_terms)
        solution_terms = self._keywords(" ".join([title_text, idea.solution_text]), max_terms=max_terms)
        all_terms = self._keywords(
            " ".join([domain_text, title_text, idea.problem_text, idea.solution_text]),
            max_terms=max_terms,
        )
        phrase_terms = self._phrases(" ".join([domain_text, title_text, idea.problem_text, idea.solution_text]))
        primary_terms = self._compact_query([*phrase_terms, *all_terms], max_terms=max_terms)
        primary = " ".join(part for part in [domain_text, primary_terms] if part).strip()
        query_specs = [
            ("domain_scope", [domain_text, *phrase_terms, *all_terms[:8]], "broad field and central terminology"),
            ("problem_space", [domain_text, *problem_terms[:10]], "papers defining comparable research tasks and gaps"),
            ("solution_space", [domain_text, *solution_terms[:10]], "papers proposing comparable method mechanisms"),
            ("baseline_methods", [*phrase_terms, *all_terms[:10]], "canonical baselines and related methods"),
        ]
        queries: list[PlannedSearchQuery] = []
        for intent, parts, rationale in query_specs:
            query = self._compact_query(parts, max_terms=max_terms)
            if query and query not in {item.query for item in queries}:
                queries.append(PlannedSearchQuery(
                    query=query,
                    intent=intent,
                    source="heuristic",
                    rationale=rationale,
                    coverage_topics=[intent],
                ))
        return ResearchQueryPlan(
            primary_query=primary or domain_text or title_text or idea.idea_id,
            queries=queries,
            positive_terms=all_terms[:16],
            negative_terms=[],
            coverage_topics=[item.intent for item in queries],
            rationale="Heuristic plan built from domain, problem text, solution text, and title.",
        )

    def _validate_model_plan(
        self,
        plan: ResearchQueryPlan,
        *,
        max_queries: int,
        require_complete_coverage: bool,
    ) -> None:
        """Fail closed when a model response cannot support a reproducible search."""
        minimum_queries = min(4, max_queries)
        informative_queries = [
            item for item in plan.queries
            if len(scholarly_query_from_text(item.query).split()) >= 3
        ]
        if len(informative_queries) < minimum_queries:
            raise ValueError(
                f"expected at least {minimum_queries} informative planned queries; "
                f"received {len(informative_queries)}"
            )
        source_queries = {
            " ".join(scholarly_query_from_text(item.query).split())
            for item in informative_queries
        }
        if len(source_queries) < minimum_queries:
            raise ValueError("planned queries collapse to fewer than four distinct source queries")
        coverage = query_coverage_report(plan)
        if not coverage["declared_topics"]:
            raise ValueError("planned query coverage_topics is empty")
        if require_complete_coverage and coverage["missing_topics"]:
            raise ValueError(
                "planned queries leave declared coverage topics unmapped: "
                + ", ".join(coverage["missing_topics"])
            )

    def _normalize_plan(
        self,
        planned: ResearchQueryPlan,
        fallback: ResearchQueryPlan | None,
        *,
        max_queries: int,
    ) -> ResearchQueryPlan:
        queries: list[PlannedSearchQuery] = []
        seen: set[str] = set()
        fallback_queries = fallback.queries if fallback else []
        for item in [*planned.queries, *fallback_queries]:
            query = self._clean_query(item.query)
            if not query or query.casefold() in seen:
                continue
            seen.add(query.casefold())
            queries.append(item.model_copy(update={
                "query": query,
                "intent": item.intent.strip() or "planned_search",
                "source": item.source.strip() or "llm",
                "coverage_topics": _dedupe_terms(item.coverage_topics),
            }))
        primary = self._clean_query(planned.primary_query) or (fallback.primary_query if fallback else "")
        if not queries and fallback:
            queries = fallback.queries
        coverage_topics = _dedupe_terms(planned.coverage_topics)
        if not coverage_topics:
            coverage_topics = _dedupe_terms(topic for item in queries for topic in item.coverage_topics)
        return planned.model_copy(update={
            "primary_query": primary,
            "queries": queries[:max_queries],
            "positive_terms": _dedupe_terms(planned.positive_terms or (fallback.positive_terms if fallback else []))[:24],
            "negative_terms": _dedupe_terms(planned.negative_terms)[:16],
            "coverage_topics": coverage_topics,
        })

    def _planner_prompt(self, max_queries: int) -> str:
        return """
You plan academic literature searches for building a reference space for novelty assessment.
Return ONLY JSON matching ResearchQueryPlan.

Goal:
- Cover the field, comparable problem space, comparable solution mechanisms, canonical baselines, and recent adjacent work.
- Keep queries concise enough for arXiv, Semantic Scholar, IEEE, and similar scholarly databases.
- Avoid overfitting to the exact idea wording; use stable field and method terminology.
- Write every query in English academic terminology. Translate non-English input before planning queries.

Output requirements:
{
  "primary_query": "single broad query",
  "coverage_topics": ["distinct research branch 1", "distinct research branch 2"],
  "queries": [
    {"query": "...", "intent": "domain_scope|problem_space|solution_space|baseline_methods|recent_work|exclusion_probe", "source": "llm", "rationale": "...", "weight": 1.0, "coverage_topics": ["branch labels covered by this query"]}
  ],
  "positive_terms": ["important terms"],
  "negative_terms": ["terms that indicate off-scope papers"],
  "rationale": "short explanation"
}

Rules:
- Provide 4 to QUERY_LIMIT queries.
- Each query should contain 5 to 14 meaningful terms.
- Derive coverage_topics from scope_card when supplied, then use the declared idea and representative seed evidence to resolve its details. Cover every distinct task, research object, and solution mechanism represented by the evidence or central to the scope.
- Every coverage topic must appear in coverage_topics for at least one query. Combine compatible topics only when the query limit requires it.
- Express queries with general task and mechanism terminology. Do not introduce paper titles, named methods, acronyms from individual papers, dataset-only searches, or one-off implementation details unless they define the field.
- Keep the scientific research scope separate from the reference-space workflow. Instructions about retrieving, screening, organizing, classifying, matching, evaluating, or storing papers describe the workflow only and must not become scholarly query terms.
- Keep programming runtimes, library names, artifact formats, file paths, and execution environment details out of academic search strings unless the research claim directly studies software artifacts.
- Use negative_terms only for scope diagnostics; do not put boolean NOT syntax into queries.
""".replace("QUERY_LIMIT", str(max_queries))

    def _coverage_repair_prompt(self, max_queries: int) -> str:
        return """Repair an academic literature-search plan for a reusable reference space.
Return ONLY JSON matching ResearchQueryPlan. Preserve useful queries, then add or revise queries so every coverage topic is mapped to at least one query's coverage_topics field. Use English academic terminology, include 4 to QUERY_LIMIT distinct queries, retain coverage of the declared scope and representative seed evidence, use general task and mechanism terminology rather than paper titles or named methods, and keep reference-space workflow language out of scholarly queries.""".replace("QUERY_LIMIT", str(max_queries))

    def _phrases(self, text: str) -> list[str]:
        candidates = re.findall(r"\b[A-Z][A-Za-z0-9+-]*(?:\s+[A-Z][A-Za-z0-9+-]*){0,3}\b", text)
        out: list[str] = []
        for item in candidates:
            cleaned = " ".join(item.split())
            if len(cleaned) >= 4 and cleaned.casefold() not in {value.casefold() for value in out}:
                out.append(cleaned)
        return out[:4]

    def _keywords(self, text: str, max_terms: int) -> list[str]:
        tokens = [
            token.lower()
            for token in re.findall(r"[A-Za-z][A-Za-z0-9+-]{2,}", text)
            if token.lower() not in STOPWORDS
        ]
        counts = Counter(tokens)
        return [term for term, _ in counts.most_common(max_terms)]

    def _compact_query(self, parts: list[str], max_terms: int) -> str:
        terms: list[str] = []
        seen: set[str] = set()
        for part in parts:
            for token in str(part or "").split():
                cleaned = self._clean_token(token)
                if not cleaned:
                    continue
                key = cleaned.casefold()
                if key in OPERATIONAL_QUERY_TERMS:
                    continue
                if key in seen:
                    continue
                seen.add(key)
                terms.append(cleaned)
                if len(terms) >= max_terms:
                    return " ".join(terms)
        return " ".join(terms)

    def _clean_query(self, value: str) -> str:
        tokens = [self._clean_token(token) for token in str(value or "").split()]
        academic_tokens = [token for token in tokens if token and token.casefold() not in OPERATIONAL_QUERY_TERMS]
        return " ".join(academic_tokens or [token for token in tokens if token])

    def _clean_token(self, value: str) -> str:
        cleaned = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9+-]+$", "", value.strip())
        if not cleaned or cleaned.casefold() in STOPWORDS:
            return ""
        return cleaned


def _dedupe_terms(terms: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for term in terms:
        cleaned = " ".join(str(term or "").split())
        if not cleaned or cleaned.casefold() in seen:
            continue
        seen.add(cleaned.casefold())
        out.append(cleaned)
    return out


def _seed_paper_context(seeds: list[CorpusPaperRecord]) -> list[dict[str, object]]:
    return [
        {
            "abstract": record.abstract[:900],
            "year": record.year,
            "venue": record.venue,
        }
        for record in seeds[:8]
    ]


def query_coverage_report(plan: ResearchQueryPlan) -> dict[str, list[str]]:
    """Return declared coverage topics that are and are not mapped to queries."""
    declared = _dedupe_terms(plan.coverage_topics)
    mapped = _dedupe_terms(topic for query in plan.queries for topic in query.coverage_topics)
    mapped_keys = {topic.casefold() for topic in mapped}
    missing = [topic for topic in declared if topic.casefold() not in mapped_keys]
    return {"declared_topics": declared, "mapped_topics": mapped, "missing_topics": missing}


def scholarly_query_from_text(text: str, max_terms: int = 8) -> str:
    """Build a source-agnostic query from the topic-bearing terms in planned text.

    The query planner performs semantic selection. This formatter preserves its
    content terms, then applies only deterministic cleanup shared by every source.
    A single residual term is too broad for reproducible retrieval.
    """
    terms = []
    for token in re.findall(r"[A-Za-z][A-Za-z0-9+-]{2,}", text):
        cleaned = token.lower()
        if cleaned in STOPWORDS or cleaned in OPERATIONAL_QUERY_TERMS:
            continue
        terms.append(cleaned)
    unique = _dedupe_terms(terms)
    if len(unique) < 2:
        return ""
    return " ".join(unique[:max_terms])


def query_term_groups_from_text(text: str, max_terms: int = 8) -> tuple[tuple[str, ...], ...]:
    """Partition planned topic terms into required conceptual evidence groups.

    The query planner selects scholarly terms independently of any database.
    Retrieval backends may rank or parse these terms differently, so the same
    groups are retained for result-level alignment checks across every source.
    """
    terms = scholarly_query_from_text(text, max_terms=max_terms).split()
    if len(terms) <= 4:
        return tuple((term,) for term in terms)
    group_count = 3
    base_size, remainder = divmod(len(terms), group_count)
    groups: list[tuple[str, ...]] = []
    offset = 0
    for index in range(group_count):
        size = base_size + int(index < remainder)
        group = tuple(terms[offset : offset + size])
        if group:
            groups.append(group)
        offset += size
    return tuple(groups)


def arxiv_expression_from_text(text: str, max_terms: int = 8) -> str:
    """Render a shared scholarly query with arXiv-compatible term groups.

    arXiv treats every ``AND`` term as a mandatory lexical match. Long
    conjunctions therefore collapse recall even when each term is a valid topic
    anchor. Two balanced disjunction groups retain every selected anchor while
    requiring evidence from both conceptual parts of the query.
    """
    groups = query_term_groups_from_text(text, max_terms=max_terms)
    if all(len(group) == 1 for group in groups):
        return " AND ".join(f"abs:{group[0]}" for group in groups)
    return " AND ".join(
        "(" + " OR ".join(f"abs:{term}" for term in group) + ")"
        for group in groups
        if group
    )
