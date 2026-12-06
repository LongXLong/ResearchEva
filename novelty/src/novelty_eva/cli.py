"""Command-line entry points for reusable taxonomy novelty spaces."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime
from pathlib import Path

from novelty_eva.llm.router import LLMTask, NoveltyModelRouter
from novelty_eva.research.corpus import RecordNormalizer
from novelty_eva.research.domain_seed import DomainSeedBuilder
from novelty_eva.research.evaluation_corpus import EvaluationCorpusPreparer
from novelty_eva.research.metadata import LandingPageAbstractEnricher, OpenAlexMetadataEnricher, PdfAbstractEnricher, SemanticScholarMetadataEnricher
from novelty_eva.schemas.evaluation import IdeaInput
from novelty_eva.schemas.research import PaperEvidencePack, ResearchRequest, SeedPaperIdentity
from novelty_eva.reporting import write_report as write_novelty_report
from novelty_eva.services.taxonomy_research_service import TaxonomyResearchService
from novelty_eva.storage.taxonomy_repository import TaxonomyIntegrityChecker, TaxonomySpaceRepository
from novelty_eva.schemas.taxonomy import PaperTaxonomyExtraction, TaxonomyIdeaCard
from novelty_eva.taxonomy.matcher import TaxonomyNoveltyMatcher
from novelty_eva.taxonomy.novelty_assessment import assess_novelty_from_payload
from novelty_eva.taxonomy.paper_input import PaperEvaluationInput, PaperInputPreparer


def _print_progress(message: str, phase: str = "") -> None:
    label = {"extract": "Retrieval and screening", "space": "Landscape construction", "verdict": "Novelty assessment"}.get(phase, "Run")
    print(f"[{label}] {message}", flush=True)


def _clear_evaluation_errors(output_dir: Path, input_kind: str, input_path: Path) -> None:
    """Remove stale error records after a resumed case finishes successfully."""
    errors_dir = output_dir / "errors"
    if not errors_dir.is_dir():
        return
    for error_path in errors_dir.glob("*.json"):
        try:
            record = json.loads(error_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("input_type") == input_kind and record.get("input_file") == str(input_path):
            error_path.unlink()


def _research_options(parser: argparse.ArgumentParser, *, include_supplements: bool) -> None:
    parser.add_argument("--idea", required=True, help="IdeaInput JSON file")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--domain")
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--db", nargs="+", default=["openalex", "semantic_scholar", "arxiv"])
    parser.add_argument("--max-candidates", type=int, default=2000,
                        help="Review budget per round, not a candidate-pool limit; remaining candidates persist for screen-space --continue")
    parser.add_argument("--max-search-queries", type=int, default=8)
    parser.add_argument("--openalex-max-results-per-query", type=int, default=120)
    parser.add_argument("--arxiv-max-results-per-query", type=int, default=300)
    parser.add_argument("--min-space-papers", type=int, default=300, help="Minimum corpus size; report insufficient screening rather than relax inclusion criteria")
    parser.add_argument("--max-space-papers", type=int, default=400,
                        help="Scope-review threshold; retain the full eligible list for review without truncation")
    parser.add_argument("--max-paper-chars", type=int, default=12000)
    parser.add_argument("--seed-corpus-csv")
    parser.add_argument("--unpaywall-email")
    parser.add_argument("--taxonomy-min-split-items", type=int, default=12)
    parser.add_argument("--taxonomy-max-depth", type=int, default=4)
    parser.add_argument(
        "--exclude-seed-paper",
        help="Seed-paper identity JSON (title/paper_id/doi/sha256); exclude this paper by explicit identity and archive the exclusion",
    )

    if include_supplements:
        parser.add_argument("--corpus-csv")
        parser.add_argument("--manual-corpus-csv")


def _auto_research_parser(subparsers) -> None:
    parser = subparsers.add_parser("auto-research", help="Run retrieval, screening, and dual-tree landscape construction")
    _research_options(parser, include_supplements=True)
    parser.add_argument("--no-evaluate", action="store_true")


def _prepare_paper_input_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "prepare-paper-input",
        help="Parse a paper PDF, extract its single main contribution pair, and archive the seed idea, contribution card, and evidence",
    )
    parser.add_argument("--paper", required=True, help="Seed-paper PDF path")
    parser.add_argument("--output-dir", required=True, help="Seed-input archive directory")
    parser.add_argument("--domain", help="Explicit user-specified research area, used as a fixed domain boundary")
    parser.add_argument("--max-paper-chars", type=int, default=12000)
    parser.add_argument("--mask-identity", action="store_true", help="Mask paper identity clues in the matching card")


def _collect_corpus_parser(subparsers) -> None:
    parser = subparsers.add_parser("collect-corpus", help="Retrieve and archive automatic candidates for manual supplementation")
    _research_options(parser, include_supplements=False)


def _build_space_parser(subparsers) -> None:
    parser = subparsers.add_parser("build-space", help="Construct the dual-tree landscape from screened papers")
    parser.add_argument("--collection-dir", required=True)
    parser.add_argument("--evaluate", action="store_true", help="Assess manifest IdeaInput entries after construction")
    parser.add_argument("--rebuild-taxonomy", action="store_true", help="Reuse archived paper processing to rebuild taxonomies and contribution edges")
    parser.add_argument("--resume", action="store_true", help="Clear the pause request and resume from the latest checkpoint")
    parser.add_argument("--retry-review-tree", choices=("problem", "solution", "both"), help="Return papers awaiting review in the specified tree to the construction queue")
    parser.add_argument(
        "--scope-card-file",
        help="Supply a verified scope_card.json with matching scope for a legacy collection without an archived scope card",
    )
    parser.add_argument(
        "--scope-membership-mode",
        choices=("revalidate", "inherit_frozen"),
        help="Membership policy: review scope for regular construction; inherit frozen membership for hold-out experiments",
    )
    parser.add_argument("--accept-over-limit", action="store_true",
                        help="Build from the complete eligible list even when it exceeds the suggested maximum")
    parser.add_argument("--taxonomy-min-split-items", type=int, help="Minimum papers required to split a taxonomy level")
    parser.add_argument("--taxonomy-max-depth", type=int, help="Maximum internal taxonomy depth")


def _prepare_space_parser(subparsers) -> None:
    parser = subparsers.add_parser("prepare-space", help="Merge automatic and manual retrieval and save a deduplicated candidate pool")
    parser.add_argument("--collection-dir", required=True)
    parser.add_argument("--manual-corpus-csv")
    parser.add_argument("--supplemental-corpus-csv")


def _screen_space_parser(subparsers) -> None:
    parser = subparsers.add_parser("screen-space", help="Screen the merged candidate pool with the construction model and save the paper manifest")
    parser.add_argument("--collection-dir", required=True)
    parser.add_argument("--max-space-papers", type=int,
                        help="Override the archived scope-review threshold; otherwise retain the collection setting")
    parser.add_argument("--rescreen", action="store_true", help="Replace existing screening artifacts using the merged candidate pool")
    parser.add_argument("--continue", dest="continue_screening", action="store_true",
                        help="Continue screening only unreviewed candidates without repeating completed model calls")
    parser.add_argument("--accept-over-limit", action="store_true",
                        help="Accept the full eligible list at or above the threshold and proceed to construction without truncation or automatic narrowing")


def _pause_space_parser(subparsers) -> None:
    parser = subparsers.add_parser("pause-space", help="Pause dual-tree construction at the next safe checkpoint")
    parser.add_argument("--collection-dir", required=True)


def _prepare_holdout_space_parser(subparsers) -> None:
    parser = subparsers.add_parser("prepare-holdout-space", help="Create an independent paper hold-out construction pool from a frozen landscape")
    parser.add_argument("--collection-dir", required=True, help="Run directory containing the frozen landscape")
    parser.add_argument("--holdout-manifest", required=True, help="Contribution manifest to hold out; must include paper_id")
    parser.add_argument("--output-dir", required=True, help="New derived construction directory")


def _prepare_cutoff_space_parser(subparsers) -> None:
    parser = subparsers.add_parser("prepare-cutoff-space", help="Create a historical construction pool by applying a date cutoff to a frozen landscape")
    parser.add_argument("--collection-dir", required=True, help="Run directory containing the frozen landscape")
    parser.add_argument("--cutoff-date", required=True, help="Historical reference cutoff in YYYY-MM-DD format")
    parser.add_argument("--output-dir", required=True, help="New derived construction directory")
    parser.add_argument(
        "--date-audit-tsv",
        help="Verified first-publication dates for cutoff-year papers, with record_id, first_public_date, and cutoff_partition columns",
    )


def _evaluate_space_parser(subparsers) -> None:
    parser = subparsers.add_parser("evaluate-space", help="Assess IdeaInput or paper PDF inputs against a frozen landscape")
    parser.add_argument("--space-dir", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--idea", nargs="+", help="One or more IdeaInput JSON files")
    inputs.add_argument("--paper", nargs="+", help="One or more paper PDFs to assess")
    inputs.add_argument("--prepared-input", help="prepare-paper-input archive; reuse the original seed extraction without repeating main-contribution extraction")
    parser.add_argument("--output-dir", required=True, help="Archive directory for assessment results and model responses")
    parser.add_argument("--candidate-limit", type=int, default=16)
    parser.add_argument("--max-paper-chars", type=int, default=12000, help="Evidence-package character limit for contribution extraction from the candidate PDF")
    parser.add_argument("--mask-paper-identity", action="store_true", help="Experimental mode: mask candidate-paper identity clues in matching-model input")
    parser.add_argument("--resume", action="store_true", help="Reuse completed cases; retry only failed or unprocessed inputs")


def _refresh_evaluation_reports_parser(subparsers) -> None:
    parser = subparsers.add_parser("refresh-evaluation-reports", help="Rebuild user reports from archived assessment JSON")
    parser.add_argument("--space-dir", required=True)
    parser.add_argument("--output-dir", required=True, help="Batch directory containing assessment JSON and reports")


def _prepare_evaluation_corpus_parser(subparsers) -> None:
    parser = subparsers.add_parser("prepare-evaluation-corpus", help="Convert a paper manifest into a reproducible local PDF corpus")
    parser.add_argument("--manifest", required=True, help="CSV or TSV paper manifest with unique IDs, titles, and public-source URLs")
    parser.add_argument("--output-dir", required=True, help="Archive directory for PDFs, download mappings, and status records")
    parser.add_argument("--resume", action="store_true", help="Reuse validated PDFs and retry failed downloads")


def _metadata_enrich_parser(subparsers) -> None:
    parser = subparsers.add_parser("enrich-corpus-metadata", help="Complete candidate abstracts using DOI metadata")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)


def _evidence_enrich_parser(subparsers) -> None:
    parser = subparsers.add_parser("enrich-corpus-evidence", help="Download public full text and complete candidate abstracts")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--unpaywall-email")


def _semantic_metadata_enrich_parser(subparsers) -> None:
    parser = subparsers.add_parser("enrich-corpus-semantic-metadata", help="Complete abstracts through exact DOI lookup in Semantic Scholar")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)


def _landing_metadata_enrich_parser(subparsers) -> None:
    parser = subparsers.add_parser("enrich-corpus-landing-metadata", help="Complete abstracts using paper landing pages")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)


def _apply_corpus_updates_parser(subparsers) -> None:
    parser = subparsers.add_parser("apply-corpus-updates", help="Apply verified metadata updates to the canonical corpus")
    parser.add_argument("--base-csv", required=True)
    parser.add_argument("--updates-csv", required=True)
    parser.add_argument("--output-csv", required=True)


def _archived_idea(result: dict[str, object], result_path: Path) -> IdeaInput:
    """Recover a reportable idea card from an archived evaluation without model calls."""
    card = result.get("idea_card") if isinstance(result.get("idea_card"), dict) else {}
    problem = card.get("problem") if isinstance(card.get("problem"), dict) else {}
    solution = card.get("solution") if isinstance(card.get("solution"), dict) else {}

    def draft_text(draft: dict[str, object]) -> str:
        return "\n".join(
            str(draft.get(key) or "").strip()
            for key in ("label", "definition", "summary")
            if str(draft.get(key) or "").strip()
        )

    source = result.get("input_source") if isinstance(result.get("input_source"), dict) else {}
    return IdeaInput(
        idea_id=str(result.get("idea_id") or result_path.stem),
        title=str(source.get("title") or result.get("idea_id") or result_path.stem),
        problem_text=draft_text(problem),
        solution_text=draft_text(solution),
    )


def _refresh_evaluation_reports(space_dir: Path, output_dir: Path) -> dict[str, object]:
    """Re-render all durable reports in one completed batch from saved result evidence."""
    repository = TaxonomySpaceRepository(space_dir)
    integrity = TaxonomyIntegrityChecker().check(repository)
    if not integrity["valid"]:
        raise ValueError("refresh-evaluation-reports requires a valid frozen taxonomy space")
    summary_path = output_dir / "summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        summary = {}
    cases = summary.get("cases") if isinstance(summary, dict) else None
    result_paths = {
        path for path in output_dir.glob("*.json")
        if path.name != "summary.json"
    }
    if isinstance(cases, list):
        for case in cases:
            if not isinstance(case, dict) or not case.get("result_file"):
                continue
            declared_path = Path(str(case["result_file"]))
            candidate_paths = [declared_path] if declared_path.is_absolute() else [Path.cwd() / declared_path, output_dir / declared_path]
            result_path = next((path for path in candidate_paths if path.is_file()), None)
            if result_path is not None:
                result_paths.add(result_path)
    refreshed: list[str] = []
    skipped: list[str] = []
    assessments_by_idea_id: dict[str, dict[str, str]] = {}
    for result_path in sorted(result_paths):
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            skipped.append(str(result_path))
            continue
        if not isinstance(result, dict) or not isinstance(result.get("decision"), dict):
            skipped.append(str(result_path))
            continue
        assessment = assess_novelty_from_payload(result["decision"])
        result["decision"]["novelty_assessment"] = assessment.model_dump(mode="json")
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        idea = _archived_idea(result, result_path)
        write_novelty_report(
            idea,
            result,
            repository,
            result_path.parent / "reports",
            filename_stem=f"{idea.idea_id}_novelty_evaluation_report",
        )
        refreshed.append(str(result_path))
        assessments_by_idea_id[idea.idea_id] = assessment.model_dump(mode="json")
    summary_updated = False
    if isinstance(cases, list):
        for case in cases:
            if not isinstance(case, dict):
                continue
            assessment = assessments_by_idea_id.get(str(case.get("idea_id") or ""))
            if assessment is None:
                continue
            case.update({
                "novelty_type": assessment["novelty_type"],
                "novelty_status": assessment["novelty_status"],
                "novelty_location": assessment["novelty_location"],
                "evidence_completeness": assessment["evidence_completeness"],
            })
        summary["novelty_assessment_schema_version"] = "1.0"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        summary_updated = True
    return {
        "ok": not skipped,
        "space_dir": str(space_dir),
        "output_dir": str(output_dir),
        "refreshed_count": len(refreshed),
        "skipped_count": len(skipped),
        "skipped_files": skipped,
        "summary_updated": summary_updated,
    }


def _research_request(args: argparse.Namespace) -> ResearchRequest:
    idea_data = json.loads(Path(args.idea).read_text(encoding="utf-8"))
    return ResearchRequest(
        idea=idea_data,
        domain=args.domain,
        start_year=args.start_year,
        end_year=args.end_year,
        databases=args.db,
        max_candidates=args.max_candidates,
        max_search_queries=args.max_search_queries,
        openalex_max_results_per_query=args.openalex_max_results_per_query,
        arxiv_max_results_per_query=args.arxiv_max_results_per_query,
        min_space_papers=args.min_space_papers,
        max_space_papers=args.max_space_papers,
        max_paper_chars=args.max_paper_chars,
        corpus_csv=getattr(args, "corpus_csv", None),
        manual_corpus_csv=getattr(args, "manual_corpus_csv", None),
        seed_corpus_csv=args.seed_corpus_csv,
        taxonomy_min_split_items=args.taxonomy_min_split_items,
        taxonomy_max_depth=args.taxonomy_max_depth,
        unpaywall_email=args.unpaywall_email,
        seed_paper_identity=_seed_paper_identity(args),
    )


def _seed_paper_identity(args: argparse.Namespace) -> SeedPaperIdentity | None:
    """Load the explicit seed-paper identity used to exclude it from the space."""
    path = getattr(args, "exclude_seed_paper", None)
    if not path:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not str(payload.get("title") or "").strip():
        raise ValueError("The --exclude-seed-paper file must contain a nonempty title field")
    return SeedPaperIdentity.model_validate(payload)


def _load_prepared_paper_input(prepared_dir: Path) -> PaperEvaluationInput:
    """Reload a prepare-paper-input archive instead of re-extracting the paper.

    Keeps the seed and evaluation phases on one identical primary contribution
    pair, together with its archived source identity, contribution card and
    evidence pack.
    """
    prepared_dir = Path(prepared_dir)
    required = ("idea.json", "paper_source.json", "contribution_extraction.json", "matching_card.json", "evidence_pack.json")
    missing = [name for name in required if not (prepared_dir / name).is_file()]
    if missing:
        raise ValueError(f"prepared input archive is missing files: {', '.join(missing)}")
    source = json.loads((prepared_dir / "paper_source.json").read_text(encoding="utf-8"))
    return PaperEvaluationInput(
        idea=IdeaInput.model_validate_json((prepared_dir / "idea.json").read_text(encoding="utf-8")),
        idea_card=TaxonomyIdeaCard.model_validate_json((prepared_dir / "matching_card.json").read_text(encoding="utf-8")),
        extraction=PaperTaxonomyExtraction.model_validate_json((prepared_dir / "contribution_extraction.json").read_text(encoding="utf-8")),
        evidence_pack=PaperEvidencePack.model_validate_json((prepared_dir / "evidence_pack.json").read_text(encoding="utf-8")),
        source=source,
        identity_masked_for_matching=bool(source.get("identity_masked_for_matching")),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="novelty-eva")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _auto_research_parser(subparsers)
    _collect_corpus_parser(subparsers)
    _prepare_space_parser(subparsers)
    _screen_space_parser(subparsers)
    _pause_space_parser(subparsers)
    _prepare_holdout_space_parser(subparsers)
    _prepare_cutoff_space_parser(subparsers)
    _build_space_parser(subparsers)
    _evaluate_space_parser(subparsers)
    _prepare_paper_input_parser(subparsers)
    _refresh_evaluation_reports_parser(subparsers)
    _prepare_evaluation_corpus_parser(subparsers)
    _metadata_enrich_parser(subparsers)
    _evidence_enrich_parser(subparsers)
    _semantic_metadata_enrich_parser(subparsers)
    _landing_metadata_enrich_parser(subparsers)
    _apply_corpus_updates_parser(subparsers)
    validate = subparsers.add_parser("validate-space", help="Validate tree and contribution-edge integrity")
    validate.add_argument("--space-dir", required=True)
    args = parser.parse_args(argv)

    if args.command == "validate-space":
        result = TaxonomyIntegrityChecker().check(TaxonomySpaceRepository(Path(args.space_dir)))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["valid"] else 1

    if args.command == "refresh-evaluation-reports":
        report = _refresh_evaluation_reports(Path(args.space_dir), Path(args.output_dir))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1

    if args.command == "prepare-evaluation-corpus":
        preparer = EvaluationCorpusPreparer()
        summary = preparer.prepare(
            Path(args.manifest),
            Path(args.output_dir),
            resume=args.resume,
            progress_callback=lambda completed, total, item: _print_progress(
                f"Evaluation PDFs: processed {completed}/{total}; latest status: {item['download_status']}.",
                "extract",
            ),
        )
        print(json.dumps({"ok": summary["failed"] == 0, **summary}, ensure_ascii=False, indent=2))
        return 0 if summary["failed"] == 0 else 2

    if args.command == "prepare-holdout-space":
        run_dir = TaxonomyResearchService.prepare_holdout_collection(
            Path(args.collection_dir),
            Path(args.holdout_manifest),
            Path(args.output_dir),
            progress_callback=_print_progress,
        )
        manifest_path = Path(run_dir) / "space_manifest.json"
        status = json.loads(manifest_path.read_text(encoding="utf-8")).get("status")
        print(json.dumps({"ok": True, "run_dir": str(run_dir), "status": status}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "prepare-cutoff-space":
        try:
            cutoff_date = date.fromisoformat(args.cutoff_date)
        except ValueError as exc:
            raise ValueError("--cutoff-date must use YYYY-MM-DD format") from exc
        run_dir = TaxonomyResearchService.prepare_cutoff_collection(
            Path(args.collection_dir),
            cutoff_date,
            Path(args.output_dir),
            date_audit_path=Path(args.date_audit_tsv) if args.date_audit_tsv else None,
            progress_callback=_print_progress,
        )
        manifest = json.loads((Path(run_dir) / "space_manifest.json").read_text(encoding="utf-8"))
        print(json.dumps({
            "ok": True,
            "run_dir": str(run_dir),
            "status": manifest.get("status"),
            "selected_paper_count": manifest.get("selected_paper_count"),
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "prepare-paper-input":
        pdf_path = Path(args.paper).expanduser().resolve()
        if not pdf_path.is_file():
            raise ValueError(f"Seed paper not found: {pdf_path}")
        if pdf_path.suffix.casefold() != ".pdf":
            raise ValueError(f"Seed paper must be a PDF: {pdf_path}")
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        router = NoveltyModelRouter.from_environment()
        preparer = PaperInputPreparer(
            router.for_task(LLMTask.IDEA_EXTRACTION),
            trace_dir=output_dir / "llm_raw" / "paper_input",
        )
        _print_progress(f"Parsing {pdf_path.name} and constructing its evidence package.", "verdict")
        try:
            prepared = preparer.prepare(
                pdf_path,
                max_chars=max(1000, args.max_paper_chars),
                mask_identity_for_matching=args.mask_identity,
            )
        except ValueError as exc:
            # Extraction failure must stop the downstream space construction
            # instead of falling back to a default or user-typed idea.
            print(json.dumps({
                "ok": False,
                "stage": "seed_idea_extraction",
                "paper": str(pdf_path),
                "error": str(exc),
            }, ensure_ascii=False, indent=2))
            return 2
        source = dict(prepared.source)
        source["sha256"] = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        source["identity_masked_for_matching"] = bool(args.mask_identity)
        _print_progress(f"Extracted the main contribution pair; archiving seed idea and evidence: {prepared.idea.idea_id}.", "verdict")
        (output_dir / "idea.json").write_text(prepared.idea.model_dump_json(indent=2), encoding="utf-8")
        (output_dir / "paper_source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "contribution_extraction.json").write_text(prepared.extraction.model_dump_json(indent=2), encoding="utf-8")
        (output_dir / "matching_card.json").write_text(prepared.idea_card.model_dump_json(indent=2), encoding="utf-8")
        (output_dir / "evidence_pack.json").write_text(prepared.evidence_pack.model_dump_json(indent=2), encoding="utf-8")
        (output_dir / "evidence_pack.txt").write_text(prepared.evidence_pack.text, encoding="utf-8")
        identity = SeedPaperIdentity(
            title=prepared.idea.title or str(source.get("title") or ""),
            paper_id=source.get("paper_id"),
            doi=None,
            sha256=source.get("sha256"),
        ).model_dump(mode="json")
        (output_dir / "seed_identity.json").write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8")
        # Second independent artifact: a domain-level construction description. Construction uses only this;
        # the paper contribution (idea.json) is reserved for evaluation. Stop on failure; never fall back to the contribution.
        _print_progress("Generating a domain-level construction description from the paper.", "verdict")
        try:
            domain_seed = DomainSeedBuilder(
                router.for_task(LLMTask.DOMAIN_SCOPE_SEED),
                trace_path=output_dir / "llm_raw" / "domain_seed.txt",
            ).build(prepared.idea, prepared.extraction, user_domain=getattr(args, "domain", None))
        except Exception as exc:
            failure = {
                "ok": False,
                "stage": "domain_scope_description",
                "paper": str(pdf_path),
                "paper_idea_file": str(output_dir / "idea.json"),
                "error": f"{type(exc).__name__}: {exc}",
                "advice": "Domain-level description generation failed; landscape construction stopped without falling back to the paper contribution. Check the construction model connection and output, then retry.",
            }
            # Stage marker remains identifiable when the integration captures only the log tail.
            (output_dir / "domain_seed_failure.json").write_text(
                json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(json.dumps(failure, ensure_ascii=False, indent=2))
            return 3
        seed_archive = {
            **domain_seed.model_dump(mode="json"),
            "source": {
                "paper": str(pdf_path),
                "paper_id": source.get("paper_id"),
                "sha256": source.get("sha256"),
                "paper_contribution_file": "idea.json",
                "archive_file": "domain_seed.json",
                "requested_domain": " ".join(str(getattr(args, "domain", None) or "").split()) or None,
            },
        }
        (output_dir / "domain_idea.json").write_text(
            domain_seed.idea.model_dump_json(indent=2), encoding="utf-8"
        )
        (output_dir / "domain_seed.json").write_text(
            json.dumps(seed_archive, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _print_progress(f"Domain-level construction description archived: {domain_seed.domain}.", "verdict")
        print(json.dumps({
            "ok": True,
            "idea_id": prepared.idea.idea_id,
            "title": prepared.idea.title,
            "output_dir": str(output_dir),
            "idea_file": str(output_dir / "idea.json"),
            "domain_idea_file": str(output_dir / "domain_idea.json"),
            "domain_seed_file": str(output_dir / "domain_seed.json"),
            "domain": domain_seed.domain,
            "seed_identity": str(output_dir / "seed_identity.json"),
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "evaluate-space":
        repository = TaxonomySpaceRepository(Path(args.space_dir))
        integrity = TaxonomyIntegrityChecker().check(repository)
        if not integrity["valid"]:
            raise ValueError("evaluate-space requires a valid frozen taxonomy space")
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        router = NoveltyModelRouter.from_environment()
        matching = router.for_task(LLMTask.SEMANTIC_MATCHING)
        relation_verifier = router.for_task(LLMTask.SEMANTIC_RELATION_VERIFICATION)
        summaries: list[dict[str, object]] = []
        previous_cases: dict[tuple[str, str], dict[str, object]] = {}
        summary_path = output_dir / "summary.json"
        if args.resume and summary_path.is_file():
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
            previous_space = Path(str(previous.get("space_dir", ""))).resolve()
            if previous_space != Path(args.space_dir).resolve():
                raise ValueError("evaluate-space resume requires the same frozen taxonomy space")
            for item in previous.get("cases", []):
                if isinstance(item, dict) and item.get("input_file") and item.get("input_type"):
                    previous_cases[(str(item["input_type"]), str(item["input_file"]))] = item
        paper_inputs = [Path(item) for item in (args.paper or [])]
        idea_inputs = [Path(item) for item in (args.idea or [])]
        inputs = [("paper", item) for item in paper_inputs] + [("idea", item) for item in idea_inputs]
        if getattr(args, "prepared_input", None):
            inputs = [("paper", Path(args.prepared_input))]
        interrupted = False
        requested_keys = {(input_kind, str(input_path)) for input_kind, input_path in inputs}
        for key, prior in previous_cases.items():
            if key not in requested_keys:
                summaries.append(prior)
        for input_kind, input_path in inputs:
            prior = previous_cases.get((input_kind, str(input_path)))
            if prior and "error" not in prior and Path(str(prior.get("result_file", ""))).is_file():
                summaries.append(prior)
                _print_progress(f"Reusing completed case {prior.get('idea_id', input_path.stem)}.", "verdict")
                continue
            paper_input = None
            idea_id = input_path.stem
            try:
                if input_kind == "paper":
                    if input_path.is_dir():
                        paper_input = _load_prepared_paper_input(input_path)
                        _print_progress(f"Reusing archived seed extraction {input_path.name}; the contribution pair and evidence match the construction input.", "verdict")
                    else:
                        _print_progress(f"Parsing and extracting the main contribution pair from {input_path.name}.", "verdict")
                        preparer = PaperInputPreparer(
                            router.for_task(LLMTask.IDEA_EXTRACTION),
                            trace_dir=output_dir / "llm_raw" / input_path.stem / "paper_input",
                        )
                        paper_input = preparer.prepare(
                            input_path,
                            max_chars=max(1000, args.max_paper_chars),
                            mask_identity_for_matching=args.mask_paper_identity,
                        )
                        # Provenance parity with the build path: the evaluation
                        # report must record the paper content hash so later
                        # cross-module identity checks can bind this paper.
                        paper_input.source["sha256"] = hashlib.sha256(input_path.read_bytes()).hexdigest()
                    idea = paper_input.idea
                else:
                    idea = IdeaInput.model_validate_json(input_path.read_text(encoding="utf-8"))
                idea_id = idea.idea_id
                _print_progress(f"Starting assessment: {idea.idea_id}.", "verdict")
                result = TaxonomyNoveltyMatcher(
                    matching,
                    repository,
                    trace_dir=output_dir / "llm_raw" / idea.idea_id,
                    relation_client=relation_verifier,
                ).evaluate(
                    idea,
                    candidate_limit=max(1, args.candidate_limit),
                    idea_card=paper_input.idea_card if paper_input else None,
                    mask_input_identity=bool(paper_input and (args.mask_paper_identity or paper_input.identity_masked_for_matching)),
                )
                if paper_input:
                    result["input_source"] = paper_input.source
                    result["input_extraction"] = paper_input.extraction.model_dump(mode="json")
                result_path = output_dir / f"{idea.idea_id}.json"
                result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                _clear_evaluation_errors(output_dir, input_kind, input_path)
                if paper_input:
                    input_dir = output_dir / "paper_inputs" / idea.idea_id
                    input_dir.mkdir(parents=True, exist_ok=True)
                    (input_dir / "source_record.json").write_text(json.dumps(paper_input.source, ensure_ascii=False, indent=2), encoding="utf-8")
                    (input_dir / "contribution_extraction.json").write_text(json.dumps(paper_input.extraction.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
                    (input_dir / "matching_card.json").write_text(json.dumps(paper_input.idea_card.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
                    (input_dir / "evidence_pack.json").write_text(json.dumps(paper_input.evidence_pack.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
                    (input_dir / "evidence_pack.txt").write_text(paper_input.evidence_pack.text, encoding="utf-8")
                report_json, report_markdown = write_novelty_report(
                    idea,
                    result,
                    repository,
                    output_dir / "reports",
                    filename_stem=f"{idea.idea_id}_novelty_evaluation_report",
                )
                decision = result["decision"]
                novelty_assessment = decision["novelty_assessment"]
                summaries.append({
                    "idea_id": idea.idea_id,
                    "input_file": str(input_path),
                    "input_type": input_kind,
                    "identity_masked_for_matching": bool(paper_input and args.mask_paper_identity),
                    "result_file": str(result_path),
                    "report_json": str(report_json),
                    "report_markdown": str(report_markdown),
                    "verdict": decision["verdict"],
                    "novelty_type": novelty_assessment["novelty_type"],
                    "novelty_status": novelty_assessment["novelty_status"],
                    "novelty_location": novelty_assessment["novelty_location"],
                    "evidence_completeness": novelty_assessment["evidence_completeness"],
                    "confidence": decision["confidence"],
                    "edge_id": decision["relationship_match"].get("edge_id"),
                })
                _print_progress(f"Completed {idea.idea_id}; verdict: {decision['verdict']}; report archived.", "verdict")
            except KeyboardInterrupt:
                interrupted = True
                _print_progress("Stopped at the current case's safe checkpoint; use --resume to retain completed cases.", "verdict")
                break
            except Exception as exc:
                error_path = output_dir / "errors" / f"{input_path.stem}.json"
                error_path.parent.mkdir(parents=True, exist_ok=True)
                error_path.write_text(json.dumps({
                    "input_file": str(input_path),
                    "input_type": input_kind,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                summaries.append({
                    "idea_id": idea_id,
                    "input_file": str(input_path),
                    "input_type": input_kind,
                    "error": f"{type(exc).__name__}: {exc}",
                    "error_file": str(error_path),
                })
                _print_progress(f"Assessment error for {idea_id}: {type(exc).__name__}.", "verdict")
        failed = any("error" in item for item in summaries)
        summary_path.write_text(json.dumps({
            "evaluated_at": datetime.now().isoformat(),
            "space_dir": str(args.space_dir),
            "integrity": integrity,
            "matching_model": matching.model,
            "relation_verification_model": relation_verifier.model,
            "interrupted": interrupted,
            "cases": summaries,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({
            "ok": not failed and not interrupted,
            "output_dir": str(output_dir),
            "report_dir": str(output_dir / "reports"),
            "summary": str(summary_path),
            "case_count": len(summaries),
        }, ensure_ascii=False, indent=2))
        if interrupted:
            return 130
        return 1 if failed else 0

    if args.command == "enrich-corpus-metadata":
        normalizer = RecordNormalizer()
        records = normalizer.from_csv(Path(args.input_csv))
        enricher = OpenAlexMetadataEnricher()
        enriched = enricher.enrich(
            records,
            progress_callback=lambda completed, total, filled: _print_progress(
                f"DOI metadata enrichment: processed {completed}/{total}; abstracts completed: {filled}.",
                "extract",
            ),
        )
        if enricher.diagnostics["rate_limited"]:
            print(json.dumps({"ok": False, "reason": "OpenAlex rate limit", "diagnostics": enricher.diagnostics}, ensure_ascii=False, indent=2))
            return 2
        normalizer.write_csv(enriched, Path(args.output_csv))
        diagnostics_path = Path(args.output_csv).with_suffix(".diagnostics.json")
        diagnostics_path.write_text(json.dumps(enricher.diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"ok": True, "output_csv": args.output_csv, "diagnostics": str(diagnostics_path), **enricher.diagnostics}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "enrich-corpus-evidence":
        normalizer = RecordNormalizer()
        records = normalizer.from_csv(Path(args.input_csv))
        enricher = PdfAbstractEnricher()
        if args.unpaywall_email:
            enricher.downloader.unpaywall_email = args.unpaywall_email
        enriched = enricher.enrich(
            records,
            cache_dir=Path(args.cache_dir),
            progress_callback=lambda completed, total, downloaded, filled: _print_progress(
                f"Full-text enrichment: processed {completed}/{total}; downloads: {downloaded}; abstracts completed: {filled}.",
                "extract",
            ),
        )
        normalizer.write_csv(enriched, Path(args.output_csv))
        diagnostics_path = Path(args.output_csv).with_suffix(".diagnostics.json")
        diagnostics_path.write_text(json.dumps(enricher.diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"ok": True, "output_csv": args.output_csv, "diagnostics": str(diagnostics_path), **enricher.diagnostics}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "enrich-corpus-semantic-metadata":
        normalizer = RecordNormalizer()
        records = normalizer.from_csv(Path(args.input_csv))
        enricher = SemanticScholarMetadataEnricher()
        enriched = enricher.enrich(
            records,
            progress_callback=lambda completed, total, filled: _print_progress(
                f"Semantic Scholar enrichment: processed {completed}/{total}; abstracts completed: {filled}.",
                "extract",
            ),
            status_callback=lambda message: _print_progress(message, "extract"),
        )
        normalizer.write_csv(enriched, Path(args.output_csv))
        diagnostics_path = Path(args.output_csv).with_suffix(".diagnostics.json")
        diagnostics_path.write_text(json.dumps(enricher.diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"ok": True, "output_csv": args.output_csv, "diagnostics": str(diagnostics_path), **enricher.diagnostics}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "enrich-corpus-landing-metadata":
        normalizer = RecordNormalizer()
        records = normalizer.from_csv(Path(args.input_csv))
        enricher = LandingPageAbstractEnricher()
        enriched = enricher.enrich(
            records,
            progress_callback=lambda completed, total, filled: _print_progress(
                f"Landing-page enrichment: processed {completed}/{total}; abstracts completed: {filled}.",
                "extract",
            ),
        )
        normalizer.write_csv(enriched, Path(args.output_csv))
        diagnostics_path = Path(args.output_csv).with_suffix(".diagnostics.json")
        diagnostics_path.write_text(json.dumps(enricher.diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"ok": True, "output_csv": args.output_csv, "diagnostics": str(diagnostics_path), **enricher.diagnostics}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "apply-corpus-updates":
        normalizer = RecordNormalizer()
        base = normalizer.from_csv(Path(args.base_csv))
        updates = normalizer.from_csv(Path(args.updates_csv))
        revised = normalizer.apply_authoritative_updates(base, updates)
        normalizer.write_csv(revised, Path(args.output_csv))
        print(json.dumps({
            "ok": True,
            "base_records": len(base),
            "reviewed_updates": len(updates),
            "output_records": len(revised),
            "output_csv": args.output_csv,
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command in {"prepare-space", "screen-space", "build-space", "pause-space"}:
        service = TaxonomyResearchService.resume_collection(
            Path(args.collection_dir),
            manual_corpus_csv=Path(args.manual_corpus_csv) if getattr(args, "manual_corpus_csv", None) else None,
            supplemental_corpus_csv=Path(args.supplemental_corpus_csv) if getattr(args, "supplemental_corpus_csv", None) else None,
            max_space_papers=getattr(args, "max_space_papers", None),
            taxonomy_min_split_items=getattr(args, "taxonomy_min_split_items", None),
            taxonomy_max_depth=getattr(args, "taxonomy_max_depth", None),
            evaluate_idea=getattr(args, "evaluate", False),
            progress_callback=_print_progress,
        )
        if args.command == "pause-space":
            run_dir = service.request_taxonomy_pause()
        elif args.command == "prepare-space":
            run_dir = service.prepare_space(
                manual_corpus_csv=Path(args.manual_corpus_csv) if args.manual_corpus_csv else None,
                supplemental_corpus_csv=Path(args.supplemental_corpus_csv) if args.supplemental_corpus_csv else None,
            )
        elif args.command == "screen-space":
            run_dir = service.screen_space(
                max_space_papers=args.max_space_papers,
                rescreen=args.rescreen,
                continue_screening=args.continue_screening,
                accept_over_limit=args.accept_over_limit,
            )
        else:
            if args.scope_card_file:
                attached = service.attach_verified_scope_card(Path(args.scope_card_file))
                _print_progress(f"Attached verified scope card: {attached}", "space")
            run_dir = service.build_space(
                rebuild_taxonomy=args.rebuild_taxonomy,
                resume_taxonomy=args.resume,
                retry_review_tree=args.retry_review_tree,
                scope_membership_mode=args.scope_membership_mode,
                accept_over_limit=args.accept_over_limit,
            )
    else:
        request = _research_request(args)
        service = TaxonomyResearchService(
            request=request,
            runs_dir=Path(args.runs_dir),
            evaluate_idea=not getattr(args, "no_evaluate", True),
            progress_callback=_print_progress,
        )
        run_dir = service.collect_corpus() if args.command == "collect-corpus" else service.run()
    manifest_path = Path(run_dir) / "space_manifest.json"
    status = None
    if manifest_path.exists():
        try:
            status = json.loads(manifest_path.read_text(encoding="utf-8")).get("status")
        except json.JSONDecodeError:
            status = None
    print(json.dumps({"ok": True, "run_dir": str(run_dir), "status": status}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
