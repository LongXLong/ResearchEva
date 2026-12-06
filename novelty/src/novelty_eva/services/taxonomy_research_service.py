"""Automatic corpus-to-taxonomy workflow for reusable novelty spaces."""

from __future__ import annotations

import json
import hashlib
import re
import csv
from calendar import monthrange
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from typing import Callable

from novelty_eva.llm.router import LLMTask, NoveltyModelRouter
from novelty_eva.llm.parser import LLMJsonParser
from novelty_eva.research.corpus import CorpusSearchService, RecordNormalizer
from novelty_eva.research.downloader import PdfDownloader
from novelty_eva.research.evidence_pack import PaperEvidencePackBuilder
from novelty_eva.research.pdf_parser import ResearchPdfParser
from novelty_eva.research.query import (
    ResearchQueryPlanner,
    arxiv_expression_from_text,
    query_coverage_report,
    query_term_groups_from_text,
    scholarly_query_from_text,
)
from novelty_eva.research.scope_card import ScopeCardBuilder
from novelty_eva.schemas.research import CorpusPaperRecord, DownloadedPaper, ParsedPaper, ResearchQueryPlan, ResearchRequest, ScopeCard, SeedPaperIdentity
from novelty_eva.schemas.taxonomy import PaperTaxonomyExtraction, TaxonomyLayerAudit, TaxonomyReconciliationState, TaxonomyTreeKind
from novelty_eva.services.run_logger import RunLogger
from novelty_eva.storage.taxonomy_repository import TaxonomyIntegrityChecker, TaxonomySpaceRepository
from novelty_eva.reporting import write_report as write_novelty_report
from novelty_eva.taxonomy.builder import (
    TaxonomyAuditUnavailable,
    TaxonomyBuildPaused,
    TaxonomyBuilder,
    TaxonomyClassificationUnavailable,
)
from novelty_eva.taxonomy.extraction import TaxonomyPaperExtractor
from novelty_eva.taxonomy.screening import TaxonomyClaimScopeScreener
from novelty_eva.taxonomy.matcher import TaxonomyNoveltyMatcher
from novelty_eva.taxonomy.quality import taxonomy_quality_report
from novelty_eva.taxonomy.reconciliation import (
    TaxonomyReconciliationOutputInvalid,
    TaxonomyReconciliationUnavailable,
    TaxonomyReviewReconciler,
)
from novelty_eva.utils.exceptions import LLMConfigurationError, LLMOutputParseError


class TaxonomyResearchService:
    """Construct and optionally evaluate a paper contribution taxonomy space."""

    def __init__(
        self,
        request: ResearchRequest,
        runs_dir: Path,
        *,
        search_service: CorpusSearchService | None = None,
        downloader: PdfDownloader | None = None,
        parser: ResearchPdfParser | None = None,
        model_router: NoveltyModelRouter | None = None,
        evaluate_idea: bool = True,
        progress_callback: Callable[[str, str], None] | None = None,
        run_dir: Path | None = None,
    ):
        self.request = request
        self.runs_dir = Path(runs_dir)
        self.search_service = search_service or CorpusSearchService()
        set_progress_callback = getattr(self.search_service, "set_progress_callback", None)
        if callable(set_progress_callback):
            set_progress_callback(self._on_retrieval_progress)
        self.downloader = downloader or PdfDownloader(unpaywall_email=request.unpaywall_email)
        self.pdf_parser = parser or ResearchPdfParser()
        self.model_router = model_router
        self.evaluate_idea = evaluate_idea
        self.progress_callback = progress_callback
        self.normalizer = RecordNormalizer()
        self.run_dir = Path(run_dir) if run_dir else _fresh_run_dir(
            self.runs_dir,
            f"corpus_collection_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
        self.logger = RunLogger(self.run_dir)

    @classmethod
    def resume_collection(
        cls,
        collection_dir: Path,
        *,
        manual_corpus_csv: Path | None = None,
        supplemental_corpus_csv: Path | None = None,
        max_space_papers: int | None = None,
        taxonomy_min_split_items: int | None = None,
        taxonomy_max_depth: int | None = None,
        evaluate_idea: bool = False,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> "TaxonomyResearchService":
        """Restore a finished collection using its recorded request and scope."""
        collection_dir = Path(collection_dir)
        manifest_path = collection_dir / "collection_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError("build-space requires collection_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        request_updates = {
            "manual_corpus_csv": str(manual_corpus_csv) if manual_corpus_csv else None,
            "corpus_csv": str(supplemental_corpus_csv) if supplemental_corpus_csv else None,
        }
        if max_space_papers is not None:
            request_updates["max_space_papers"] = max_space_papers
        if taxonomy_min_split_items is not None:
            request_updates["taxonomy_min_split_items"] = taxonomy_min_split_items
        if taxonomy_max_depth is not None:
            request_updates["taxonomy_max_depth"] = taxonomy_max_depth
        request = ResearchRequest.model_validate(manifest["request"]).model_copy(update=request_updates)
        return cls(
            request,
            collection_dir.parent,
            evaluate_idea=evaluate_idea,
            progress_callback=progress_callback,
            run_dir=collection_dir,
        )

    def attach_verified_scope_card(self, scope_card_path: Path) -> Path:
        """Attach an archived, scope-matched card to a legacy collection.

        Early frozen runs may predate durable scope-card storage.  A validated
        card from the same declared research scope can be supplied explicitly,
        preserving the historical semantic boundary without a fresh model call.
        """
        scope_card_path = Path(scope_card_path)
        if not scope_card_path.is_file():
            raise FileNotFoundError(f"scope card file is missing: {scope_card_path}")
        scope_card = ScopeCard.model_validate(json.loads(scope_card_path.read_text(encoding="utf-8")))
        collection_manifest_path = self.run_dir / "collection_manifest.json"
        collection_manifest = json.loads(collection_manifest_path.read_text(encoding="utf-8"))
        declared_scope = str(collection_manifest.get("scope") or self.request.domain or "").strip()
        if declared_scope and scope_card.display_name.strip() != declared_scope:
            raise ValueError(
                "scope card display_name does not match the collection's declared scope: "
                f"{scope_card.display_name!r} vs {declared_scope!r}"
            )
        payload = scope_card.model_dump(mode="json")
        collection_manifest.update({
            "scope_card": payload,
            "scope_card_path": "scope_card.json",
            "scope_card_source": str(scope_card_path),
            "scope_card_attached_at": datetime.now().isoformat(),
        })
        self.logger.write_json("scope_card.json", payload)
        self.logger.write_json("collection_manifest.json", collection_manifest)
        return self.run_dir / "scope_card.json"

    @classmethod
    def prepare_holdout_collection(
        cls,
        collection_dir: Path,
        holdout_manifest: Path,
        output_dir: Path,
        *,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> Path:
        """Create an immutable-derived training collection for a paper holdout.

        The frozen source space supplies the authoritative contribution set.  The
        derived collection retains only contribution papers that survived source
        construction, then excludes the manifest entries.  Download, parse, and
        extraction artifacts are reused by reference, so taxonomy construction is
        the only subsequent model-intensive stage.
        """
        collection_dir = Path(collection_dir)
        holdout_manifest = Path(holdout_manifest)
        output_dir = Path(output_dir)
        if output_dir.exists():
            raise FileExistsError(f"holdout output directory already exists: {output_dir}")
        source_manifest_path = collection_dir / "space_manifest.json"
        source_collection_path = collection_dir / "collection_manifest.json"
        source_records_path = collection_dir / "candidate_pool" / "space_records.csv"
        source_edges_path = collection_dir / "space" / "contribution_edges.json"
        required_paths = (source_manifest_path, source_collection_path, source_records_path, source_edges_path, holdout_manifest)
        missing_paths = [str(path) for path in required_paths if not path.exists()]
        if missing_paths:
            raise FileNotFoundError(f"holdout preparation requires: {', '.join(missing_paths)}")

        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_manifest.get("status") != "space_built":
            raise ValueError("holdout preparation requires a frozen source space with status space_built")
        source_repository = TaxonomySpaceRepository(collection_dir / "space")
        integrity = TaxonomyIntegrityChecker().check(source_repository)
        if not integrity["valid"]:
            raise ValueError("holdout preparation requires a valid frozen source taxonomy space")

        holdout = _read_holdout_manifest(holdout_manifest)
        holdout_pairs = {(entry["paper_id"], entry["contribution_id"]) for entry in holdout}
        if len(holdout_pairs) != len(holdout):
            raise ValueError("holdout manifest contains duplicate paper_id/contribution_id pairs")
        source_edges = source_repository.edges().edges
        edge_pairs = {(edge.paper_id, edge.contribution_id) for edge in source_edges}
        unknown_pairs = sorted(holdout_pairs - edge_pairs)
        if unknown_pairs:
            rendered = ", ".join(f"{paper_id}/{contribution_id}" for paper_id, contribution_id in unknown_pairs[:5])
            raise ValueError(f"holdout manifest references contributions absent from frozen space: {rendered}")

        normalizer = RecordNormalizer()
        source_records = normalizer.from_csv(source_records_path)
        record_by_identity: dict[str, CorpusPaperRecord] = {}
        duplicate_identities: set[str] = set()
        for record in source_records:
            # Manual curation may legitimately lack a DOI or repository paper
            # identifier.  Its stable record_id then remains the authoritative
            # identity used by the construction pipeline and contribution edge.
            identities = {
                _canonical_paper_identity(value)
                for value in (record.paper_id, record.record_id)
                if _canonical_paper_identity(value)
            }
            for identity in identities:
                existing = record_by_identity.get(identity)
                if existing and existing.record_id != record.record_id:
                    duplicate_identities.add(identity)
                record_by_identity[identity] = record
        frozen_records: list[CorpusPaperRecord] = []
        record_for_edge: dict[tuple[str, str], CorpusPaperRecord] = {}
        for edge in source_edges:
            identity = _canonical_paper_identity(edge.paper_id)
            if identity in duplicate_identities or identity not in record_by_identity:
                raise ValueError(f"frozen contribution {edge.paper_id}/{edge.contribution_id} has no unique screened-paper record")
            record = record_by_identity[identity]
            record_for_edge[(edge.paper_id, edge.contribution_id)] = record
            frozen_records.append(record)
        if len({record.record_id for record in frozen_records}) != len(frozen_records):
            raise ValueError("frozen contribution set maps multiple edges to one screened-paper record")

        train_edges = [edge for edge in source_edges if (edge.paper_id, edge.contribution_id) not in holdout_pairs]
        train_records = [record_for_edge[(edge.paper_id, edge.contribution_id)] for edge in train_edges]
        if not train_records:
            raise ValueError("holdout manifest removes every frozen contribution")

        source_collection = json.loads(source_collection_path.read_text(encoding="utf-8"))
        logger = RunLogger(output_dir)
        source_automatic_path = collection_dir / "candidate_pool" / "automatic_candidates.csv"
        if source_automatic_path.exists():
            normalizer.write_csv(normalizer.from_csv(source_automatic_path), output_dir / "candidate_pool" / "automatic_candidates.csv")
        normalizer.write_csv(train_records, output_dir / "candidate_pool" / "space_records.csv")
        source_merged_path = collection_dir / "candidate_pool" / "merged_candidates.csv"
        if source_merged_path.exists():
            normalizer.write_csv(normalizer.from_csv(source_merged_path), output_dir / "candidate_pool" / "merged_candidates.csv")

        train_record_ids = {record.record_id for record in train_records}
        source_downloads = _read_json_list(collection_dir / "corpus" / "download_results.json")
        train_downloads = [item for item in source_downloads if str(item.get("record_id", "")) in train_record_ids]
        download_paper_ids = {str(item.get("paper_id", "")) for item in train_downloads if item.get("success")}
        source_parsed = _read_json_list(collection_dir / "corpus" / "parsed_papers.json")
        train_parsed = [item for item in source_parsed if str(item.get("paper_id", "")) in download_paper_ids]
        parsed_paper_ids = {str(item.get("paper_id", "")) for item in train_parsed}
        source_extractions = _read_json_list(collection_dir / "paper_cards" / "extractions.json")
        train_extractions = [item for item in source_extractions if str(item.get("paper_id", "")) in parsed_paper_ids]
        _validate_reusable_construction_artifacts(train_records, train_downloads, train_parsed, train_extractions)
        logger.write_json("corpus/download_results.json", train_downloads)
        logger.write_json("corpus/parsed_papers.json", train_parsed)
        logger.write_json("paper_cards/extractions.json", train_extractions)
        logger.write_json("paper_cards/extraction_failures.json", [])
        logger.write_text("holdout/manifest.tsv", holdout_manifest.read_text(encoding="utf-8"))

        audit_rows = []
        problem_nodes = {node.node_id: node for node in source_repository.tree(TaxonomyTreeKind.PROBLEM).nodes}
        solution_nodes = {node.node_id: node for node in source_repository.tree(TaxonomyTreeKind.SOLUTION).nodes}
        for entry in holdout:
            edge = next(edge for edge in source_edges if (edge.paper_id, edge.contribution_id) == (entry["paper_id"], entry["contribution_id"]))
            audit_rows.append({
                **entry,
                "record_id": record_for_edge[(edge.paper_id, edge.contribution_id)].record_id,
                "title": edge.evidence[0].title if edge.evidence else record_for_edge[(edge.paper_id, edge.contribution_id)].title,
                "problem_leaf_id": edge.problem_leaf_id,
                "solution_leaf_id": edge.solution_leaf_id,
                "problem_parent_id": problem_nodes[edge.problem_leaf_id].parent_id,
                "solution_parent_id": solution_nodes[edge.solution_leaf_id].parent_id,
            })
        derived_at = datetime.now().isoformat()
        derived_collection_manifest = {
            **source_collection,
            "status": "corpus_collected",
            "derived_at": derived_at,
            "derived_from": str(collection_dir),
            "holdout_manifest": str(holdout_manifest),
            "frozen_contribution_count": len(source_edges),
            "holdout_contribution_count": len(holdout),
            "derived_candidate_count": len(train_records),
            "scope_membership_mode": "inherit_frozen",
        }
        derived_space_manifest = {
            **source_collection,
            "status": "screening_completed",
            "derived_at": derived_at,
            "derived_from": str(collection_dir),
            "holdout_manifest": "holdout/manifest.tsv",
            "holdout_audit": "holdout/selection_audit.json",
            "frozen_contribution_count": len(source_edges),
            "holdout_contribution_count": len(holdout),
            "screened_candidate_count": len(train_records),
            "selected_paper_count": len(train_records),
            "scope_membership_mode": "inherit_frozen",
            "scope_membership_source": "frozen_source_space",
            "selection_config": deepcopy(source_manifest.get("selection_config") or {}),
            "reused_artifacts": {
                "source_collection_dir": str(collection_dir),
                "download_count": len(train_downloads),
                "parsed_paper_count": len(train_parsed),
                "extraction_count": len(train_extractions),
            },
        }
        logger.write_json("collection_manifest.json", derived_collection_manifest)
        logger.write_json("space_manifest.json", derived_space_manifest)
        logger.write_json("holdout/selection_audit.json", {
            "source_collection_dir": str(collection_dir),
            "source_space_status": source_manifest.get("status"),
            "frozen_contribution_count": len(source_edges),
            "holdout_contribution_count": len(holdout),
            "derived_contribution_count": len(train_records),
            "entries": audit_rows,
        })
        if progress_callback:
            progress_callback(
                f"Hold-out construction pool ready: frozen contributions={len(source_edges)}, held out={len(holdout)}, retained={len(train_records)}.",
                "space",
            )
        return output_dir

    @classmethod
    def prepare_cutoff_collection(
        cls,
        collection_dir: Path,
        cutoff_date: date,
        output_dir: Path,
        *,
        date_audit_path: Path | None = None,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> Path:
        """Derive an immutable historical corpus from a frozen taxonomy space.

        The source space, rather than a mutable screening CSV, defines the
        contribution papers eligible for partitioning.  This preserves the
        provenance of a completed construction run when its candidate pool has
        later been re-screened.  Download, parse, and extraction artifacts are
        retained by reference so the follow-up build only constructs new trees.
        """
        collection_dir = Path(collection_dir)
        output_dir = Path(output_dir)
        date_audit_path = Path(date_audit_path) if date_audit_path else None
        if output_dir.exists():
            raise FileExistsError(f"cutoff output directory already exists: {output_dir}")
        source_manifest_path = collection_dir / "space_manifest.json"
        source_collection_path = collection_dir / "collection_manifest.json"
        source_records_path = collection_dir / "candidate_pool" / "space_records.csv"
        required_paths = (source_manifest_path, source_collection_path, source_records_path)
        missing_paths = [str(path) for path in required_paths if not path.exists()]
        if date_audit_path and not date_audit_path.exists():
            missing_paths.append(str(date_audit_path))
        if missing_paths:
            raise FileNotFoundError(f"cutoff preparation requires: {', '.join(missing_paths)}")

        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_manifest.get("status") != "space_built":
            raise ValueError("cutoff preparation requires a frozen source space with status space_built")
        source_repository = TaxonomySpaceRepository(collection_dir / "space")
        integrity = TaxonomyIntegrityChecker().check(source_repository)
        if not integrity["valid"]:
            raise ValueError("cutoff preparation requires a valid frozen source taxonomy space")

        source_collection = json.loads(source_collection_path.read_text(encoding="utf-8"))
        normalizer = RecordNormalizer()
        source_records = normalizer.from_csv(source_records_path)
        records_by_id = {record.record_id: record for record in source_records}
        if len(records_by_id) != len(source_records):
            raise ValueError("source screening records contain duplicate record_id values")
        source_downloads = _read_json_list(collection_dir / "corpus" / "download_results.json")
        successful_downloads_by_paper = {
            str(item.get("paper_id", "")): item
            for item in source_downloads
            if item.get("success") and item.get("paper_id")
        }
        source_parsed = _read_json_list(collection_dir / "corpus" / "parsed_papers.json")
        source_extractions = _read_json_list(collection_dir / "paper_cards" / "extractions.json")
        audit_by_record = _read_cutoff_date_audit(date_audit_path, cutoff_date) if date_audit_path else {}

        frozen_paper_ids = sorted({edge.paper_id for edge in source_repository.edges().edges})
        frozen_records: list[CorpusPaperRecord] = []
        temporal_rows: list[dict[str, object]] = []
        unresolved: list[dict[str, str]] = []
        for paper_id in frozen_paper_ids:
            download = successful_downloads_by_paper.get(paper_id)
            if download is None:
                raise ValueError(f"frozen contribution {paper_id} has no successful source download")
            record_id = str(download.get("record_id", ""))
            record = records_by_id.get(record_id)
            if record is None:
                raise ValueError(f"frozen contribution {paper_id} has no screened-paper record for {record_id}")
            partition = _resolve_cutoff_partition(
                record,
                paper_id,
                cutoff_date,
                audit_by_record.get(record.record_id),
            )
            temporal_rows.append({
                "record_id": record.record_id,
                "paper_id": paper_id,
                "title": record.title,
                "year": record.year,
                **partition,
            })
            if partition["partition"] == "unresolved":
                unresolved.append({"record_id": record.record_id, "paper_id": paper_id, "title": record.title})
            elif partition["partition"] == "historical":
                frozen_records.append(record)
        if unresolved:
            examples = "; ".join(f"{item['record_id']} ({item['title']})" for item in unresolved[:5])
            raise ValueError(
                "cutoff preparation needs an exact public-date audit for papers in the cutoff year; "
                f"unresolved: {examples}"
            )
        if not frozen_records:
            raise ValueError("cutoff preparation retained no historical contribution papers")

        selected_record_ids = {record.record_id for record in frozen_records}
        downloads = [item for item in source_downloads if str(item.get("record_id", "")) in selected_record_ids]
        paper_ids = {str(item.get("paper_id", "")) for item in downloads if item.get("success")}
        parsed = [item for item in source_parsed if str(item.get("paper_id", "")) in paper_ids]
        extractions = [item for item in source_extractions if str(item.get("paper_id", "")) in paper_ids]
        _validate_reusable_construction_artifacts(frozen_records, downloads, parsed, extractions)

        logger = RunLogger(output_dir)
        normalizer.write_csv(frozen_records, output_dir / "candidate_pool" / "automatic_candidates.csv")
        normalizer.write_csv(frozen_records, output_dir / "candidate_pool" / "merged_candidates.csv")
        normalizer.write_csv(frozen_records, output_dir / "candidate_pool" / "space_records.csv")
        logger.write_json("corpus/download_results.json", downloads)
        logger.write_json("corpus/parsed_papers.json", parsed)
        logger.write_json("paper_cards/extractions.json", extractions)
        logger.write_json("paper_cards/extraction_failures.json", [])

        derived_at = datetime.now().isoformat()
        cutoff_text = cutoff_date.isoformat()
        selection_config = deepcopy(source_manifest.get("selection_config") or {
            "min_space_papers": source_collection.get("request", {}).get("min_space_papers", 300),
            "max_space_papers": source_collection.get("request", {}).get("max_space_papers", 1000),
        })
        derived_collection_manifest = {
            **source_collection,
            "status": "corpus_collected",
            "derived_at": derived_at,
            "derived_from": str(collection_dir),
            "temporal_cutoff_manifest": "temporal_cutoff/selection_audit.json",
            "temporal_cutoff_date": cutoff_text,
            "frozen_contribution_count": len(frozen_paper_ids),
            "historical_contribution_count": len(frozen_records),
            "derived_candidate_count": len(frozen_records),
            "scope_membership_mode": "inherit_frozen",
        }
        derived_space_manifest = {
            **source_collection,
            "status": "screening_completed",
            "derived_at": derived_at,
            "derived_from": str(collection_dir),
            "temporal_cutoff_manifest": "temporal_cutoff/selection_audit.json",
            "temporal_cutoff_date": cutoff_text,
            "frozen_contribution_count": len(frozen_paper_ids),
            "historical_contribution_count": len(frozen_records),
            "screened_candidate_count": len(frozen_records),
            "selected_paper_count": len(frozen_records),
            "scope_membership_mode": "inherit_frozen",
            "scope_membership_source": "frozen_source_space_temporal_partition",
            "selection_config": selection_config,
            "reused_artifacts": {
                "source_collection_dir": str(collection_dir),
                "download_count": len(downloads),
                "parsed_paper_count": len(parsed),
                "extraction_count": len(extractions),
            },
        }
        logger.write_json("collection_manifest.json", derived_collection_manifest)
        logger.write_json("space_manifest.json", derived_space_manifest)
        logger.write_json("temporal_cutoff/selection_audit.json", {
            "source_collection_dir": str(collection_dir),
            "source_space_status": source_manifest.get("status"),
            "cutoff_date": cutoff_text,
            "frozen_contribution_count": len(frozen_paper_ids),
            "historical_contribution_count": len(frozen_records),
            "future_contribution_count": len(frozen_paper_ids) - len(frozen_records),
            "date_audit_path": str(date_audit_path) if date_audit_path else None,
            "entries": temporal_rows,
        })
        logger.write_text(
            "temporal_cutoff/selection_audit.tsv",
            _cutoff_audit_tsv(temporal_rows),
        )
        if progress_callback:
            progress_callback(
                f"Historical pool ready at {cutoff_text}: frozen contributions={len(frozen_paper_ids)}, retained={len(frozen_records)}.",
                "space",
            )
        return output_dir

    def run(self) -> Path:
        """Execute collection, merged pool preparation and one screening round.

        Construction starts only when screening actually completed.  A pending
        candidate pool, an insufficient selection, or a scope-review stop all
        preserve their artifacts and return without pretending a space exists;
        the caller reports the recorded status and the resume command.
        """
        self.collect_corpus()
        self.prepare_space()
        self.screen_space()
        manifest_path = self.run_dir / "space_manifest.json"
        status = ""
        if manifest_path.exists():
            try:
                status = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("status") or "")
            except (OSError, json.JSONDecodeError):
                status = ""
        if status != "screening_completed":
            self._progress(f"Screening incomplete (status: {status}); candidates, judgments, and progress saved; taxonomy construction has not started.", "extract")
            return self.run_dir
        return self.build_space()

    def collect_corpus(self) -> Path:
        """Retrieve, normalize, and archive the automatic candidate pool."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._progress("Construction model configuration validated; identifying the domain and planning retrieval.", "extract")
        seed_records = self._seed_records()
        try:
            router = self.model_router or NoveltyModelRouter.from_environment()
            query_planner = router.for_task(LLMTask.QUERY_PLANNING)
            scope_card = ScopeCardBuilder(
                router.for_task(LLMTask.SCOPE_DEFINITION),
                router.for_task(LLMTask.SCOPE_ADMISSION_PROFILE),
                trace_path=self.run_dir / "llm_raw" / "scope_card" / "scope_card.txt",
            ).build(self.request, seed_records)
            domain_source = "user" if (self.request.domain or "").strip() else "inferred"
            self.request = self.request.model_copy(update={"domain": scope_card.display_name})
            self.logger.write_json("domain_resolution.json", {
                "domain": self.request.domain, "source": domain_source,
                "idea_id": self.request.idea.idea_id,
            })
            self.logger.write_json("scope_card.json", scope_card.model_dump(mode="json"))
            self._progress(f"Research area identified: {self.request.domain} ({'user-specified' if domain_source == 'user' else 'automatically inferred'}).", "extract")
            query_plan = ResearchQueryPlanner(client=query_planner).plan(
                self.request.idea,
                self.request.domain,
                max_queries=self.request.max_search_queries,
                seed_papers=seed_records,
                scope_card=scope_card,
                require_model=True,
            )
        except (LLMConfigurationError, LLMOutputParseError) as exc:
            diagnostic = {"error_type": type(exc).__name__, "error": str(exc)}
            self.logger.write_json("diagnostics/query_planning_failure.json", diagnostic)
            self.logger.event("query_planning_failed", diagnostic)
            self._progress("Model query planning failed; stopped before retrieval. See diagnostics/query_planning_failure.json.", "extract")
            raise
        coverage_report = query_coverage_report(query_plan)
        manifest: dict[str, object] = {
            "schema_version": "2.2",
            "space_format": "two_taxonomies_with_contribution_edges",
            "status": "collecting_corpus",
            "started_at": datetime.now().isoformat(),
            "request": self.request.model_dump(mode="json"),
            "model_router": router.manifest(),
            "scope_card": scope_card.model_dump(mode="json"),
            "scope_card_path": "scope_card.json",
            "query_plan": query_plan.model_dump(mode="json"),
            "query_coverage": coverage_report,
            "seed_record_count": len(seed_records),
        }
        self.logger.write_json("scope_card.json", scope_card.model_dump(mode="json"))
        self.logger.write_json("collection_manifest.json", manifest)
        if coverage_report["missing_topics"]:
            self.logger.event("query_coverage_warning", coverage_report)

        raw_records = self._collect_automatic_records(query_plan, seed_records)
        self._progress(f"Retrieval completed: {len(raw_records)} records; normalizing and deduplicating.", "extract")
        normalized = self.normalizer.normalize(
            raw_records,
            progress_callback=lambda completed, total, retained: self._progress(
                f"Candidate normalization: processed {completed}/{total}; retained={retained}.", "extract"
            ),
        )
        normalized = self._exclude_seed_paper(normalized, pool="automatic")
        # Keep all deduplicated candidates; max_candidates is a per-round review budget.
        # screen_space reviews batches within budget and persists the remainder as pending.
        self.logger.event("candidate_pool_retained", {
            "normalized_count": len(normalized),
            "screening_budget_per_round": self.request.max_candidates,
        })
        self._progress("Normalization completed; writing candidate-pool files.", "extract")
        self.normalizer.write_csv(raw_records, self.run_dir / "candidate_pool" / "automatic_raw_records.csv")
        self.normalizer.write_csv(normalized, self.run_dir / "candidate_pool" / "automatic_candidates.csv")
        diagnostics = getattr(self.search_service, "diagnostics", [])
        manifest.update({
            "status": "corpus_collected",
            "finished_at": datetime.now().isoformat(),
            # Legacy: locally term-filtered records returned by all queries.
            "automatic_raw_record_count": len(raw_records),
            "automatic_returned_record_count": sum(int(item.get("returned_records") or 0) for item in diagnostics),
            "automatic_source_filtered_record_count": sum(int(item.get("source_filtered_records") or 0) for item in diagnostics),
            "automatic_local_retained_record_count": len(raw_records),
            "automatic_candidate_count": len(normalized),
            "retrieval_diagnostics": diagnostics,
            "source_distribution": _source_distribution(normalized),
        })
        dominant_source = max(manifest["source_distribution"].values(), default=0)
        if normalized and dominant_source / len(normalized) > 0.7:
            self.logger.event("source_diversity_warning", {
                "source_distribution": manifest["source_distribution"],
                "candidate_count": len(normalized),
            })
        self.logger.write_json("collection_manifest.json", manifest)
        self._progress(f"Normalized {len(normalized)} automatic candidates; awaiting manual supplementation before joint screening.", "extract")
        return self.run_dir

    def prepare_space(
        self,
        *,
        manual_corpus_csv: Path | None = None,
        supplemental_corpus_csv: Path | None = None,
    ) -> Path:
        """Merge automatic and reviewed records into a recoverable candidate pool."""
        collection_manifest, _query_plan, _scope_card = self._collection_context(require_scope_card=False)
        automatic_candidates_path = self.run_dir / "candidate_pool" / "automatic_candidates.csv"
        automatic = self.normalizer.from_csv(automatic_candidates_path)
        supplemental = self._supplemental_records(
            manual_corpus_csv or _optional_path(self.request.manual_corpus_csv),
            supplemental_corpus_csv or _optional_path(self.request.corpus_csv),
        )
        self._progress(f"Normalizing {len(automatic) + len(supplemental)} merged candidate records.", "extract")
        merged = self.normalizer.normalize(
            [*automatic, *supplemental],
            progress_callback=lambda completed, total, retained: self._progress(
                f"Merge and deduplication: processed {completed}/{total}; retained={retained}.", "extract"
            ),
        )
        merged = self._exclude_seed_paper(merged, pool="merged")
        space_manifest = {
            **collection_manifest,
            "status": "corpus_merged",
            "merge_finished_at": datetime.now().isoformat(),
            "manual_candidate_count": sum(record.source == "manual" for record in supplemental),
            "supplemental_candidate_count": sum(record.source == "local" for record in supplemental),
            "merged_candidate_count": len(merged),
            "manual_corpus_csv": str(manual_corpus_csv) if manual_corpus_csv else self.request.manual_corpus_csv,
            "supplemental_corpus_csv": str(supplemental_corpus_csv) if supplemental_corpus_csv else self.request.corpus_csv,
        }
        self.normalizer.write_csv(merged, self.run_dir / "candidate_pool" / "merged_candidates.csv")
        self.logger.write_json("space_manifest.json", space_manifest)
        self._progress(f"Merged and deduplicated {len(merged)} candidates; screening can now start independently.", "extract")
        return self.run_dir

    def screen_space(
        self,
        *,
        max_space_papers: int | None = None,
        rescreen: bool = False,
        continue_screening: bool = False,
        accept_over_limit: bool = False,
    ) -> Path:
        """Screen the merged candidate pool in budgeted, resumable rounds.

        ``max_candidates`` is the per-round screening budget.  Every deduplicated
        candidate stays in the merged pool; a round only screens the next
        unscreened slice and persists the rest as pending.  Previously completed
        decisions are loaded from ``screened_records.csv`` and never re-sent, so
        continuing cannot skip or repeat finished records.

        ``min_space_papers`` is a quality floor and ``max_space_papers`` is a
        scope-width review gate.  Neither silently truncates the retained
        eligible list: all eligible records are written to ``eligible_records.csv``
        (and to ``space_records.csv`` when construction may start).
        """
        collection_manifest, _query_plan, scope_card = self._collection_context(require_scope_card=False)
        merged_path = self.run_dir / "candidate_pool" / "merged_candidates.csv"
        manifest_path = self.run_dir / "space_manifest.json"
        if not merged_path.exists() or not manifest_path.exists():
            raise FileNotFoundError("screen-space requires a prepared merged candidate pool")
        selected_limit = max_space_papers or self.request.max_space_papers
        if selected_limit < self.request.min_space_papers:
            raise ValueError("max_space_papers must be at least min_space_papers")
        merged = self.normalizer.from_csv(merged_path)
        space_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous_status = str(space_manifest.get("status") or "")
        if previous_status == "screening_completed" and not (rescreen or continue_screening):
            raise ValueError(
                "screening is complete; use screen-space --continue for newly added candidates "
                "or screen-space --rescreen to replace derived screening artifacts"
            )
        if previous_status == "screening_scope_review_required" and not (rescreen or continue_screening or accept_over_limit):
            raise ValueError(
                "screening stopped for scope review; inspect reports/screening_report.json, then use "
                "screen-space --accept-over-limit to construct from the full eligible list, "
                "--continue to screen remaining candidates, or --rescreen to redo screening"
            )
        screened_path = self.run_dir / "candidate_pool" / "screened_records.csv"
        checkpoints = self.run_dir / "candidate_pool" / "screening_checkpoints"
        if rescreen:
            screened_path.unlink(missing_ok=True)
            for name in ("claim_extraction.json", "scope_adjudication.json"):
                (checkpoints / name).unlink(missing_ok=True)
            previous: list[CorpusPaperRecord] = []
        else:
            previous = self.normalizer.from_csv(screened_path) if screened_path.exists() else []
        previous_by_id = {record.record_id: record for record in previous}
        pending = [record for record in merged if record.record_id not in previous_by_id]
        budget = max(1, int(self.request.max_candidates))
        batch = pending[:budget]

        router = self.model_router or NoveltyModelRouter.from_environment()
        scope_card = self._screening_scope_card(collection_manifest, scope_card, router)
        round_number = int(space_manifest.get("screening_round_count", 0)) + 1
        space_manifest.update({
            "status": "screening_space",
            "screening_started_at": datetime.now().isoformat(),
            "screening_revision": int(space_manifest.get("screening_revision", 0)) + 1,
            "screening_round_count": round_number,
            "selection_config": {
                "min_space_papers": self.request.min_space_papers,
                "max_space_papers": selected_limit,
                "screening_budget_per_round": budget,
            },
            "screening_contract": {
                "version": "3.2",
                "stages": ["claim_extraction", "scope_adjudication"],
                "checkpoint_dir": "candidate_pool/screening_checkpoints",
                "decision_rule": "complete abstract evidence plus central scope advance satisfying the admission profile",
                "admission_profile_mode": "mandatory_admission_contract",
            },
        })
        self.logger.write_json("space_manifest.json", space_manifest)
        self._progress(
            f"Candidate pool={len(merged)}, screened={len(previous)}, pending={len(pending)}; "
            f"reviewing {len(batch)} within this round's budget; construction range={self.request.min_space_papers} to {selected_limit - 1} papers.",
            "extract",
        )

        screened_batch: list[CorpusPaperRecord] = []
        screener = TaxonomyClaimScopeScreener(
            router.for_task(LLMTask.SCREENING_CLAIM_EXTRACTION),
            router.for_task(LLMTask.SCREENING_SCOPE_ADJUDICATION),
            trace_dir=self.run_dir / "llm_raw" / "screening",
        )
        if batch:
            screened_batch = screener.screen(
                batch,
                scope_card,
                coverage_topics=scope_card.coverage_topics,
                checkpoint_dir=checkpoints,
                progress_callback=lambda stage, completed, total: self._progress(
                    f"Construction model {_screening_stage_display_name(stage)}: completed {completed}/{total} papers.", "extract"
                ),
            )
        self.logger.write_json(f"candidate_pool/screening_diagnostics_round_{round_number:02d}.json", screener.diagnostics)

        if _screening_model_unavailable(screened_batch, screener.diagnostics):
            space_manifest.update({
                "status": "screening_model_unavailable",
                "screening_finished_at": datetime.now().isoformat(),
                "screening_recovery": {"checkpoint": "candidate_pool/screening_checkpoints", "command": "screen-space --continue"},
            })
            self.logger.write_json("space_manifest.json", space_manifest)
            self._progress("Construction-model screening connection interrupted; current and previous checkpoints saved. Restore the connection and use screen-space --continue.", "extract")
            return self.run_dir
        if _screening_output_incomplete(screened_batch, screener.diagnostics):
            space_manifest.update({
                "status": "screening_output_incomplete",
                "screening_finished_at": datetime.now().isoformat(),
                "screening_recovery": {"checkpoint": "candidate_pool/screening_checkpoints", "command": "screen-space --continue"},
            })
            self.logger.write_json("space_manifest.json", space_manifest)
            self._progress("Some screening responses were incomplete JSON; both task checkpoints were retained. Use screen-space --continue.", "extract")
            return self.run_dir

        batch_by_id = {record.record_id: record for record in screened_batch}
        cumulative: list[CorpusPaperRecord] = []
        for record in merged:
            value = batch_by_id.get(record.record_id) or previous_by_id.get(record.record_id)
            if value is not None:
                cumulative.append(value)
        self.normalizer.write_csv(cumulative, screened_path)
        cumulative_ids = {record.record_id for record in cumulative}
        pending_records = [record for record in merged if record.record_id not in cumulative_ids]
        self.normalizer.write_csv(pending_records, self.run_dir / "candidate_pool" / "pending_candidates.csv")
        eligible = sorted(
            (
                record
                for record in cumulative
                if record.screening_status == "eligible"
                and record.screening_relevance_tier == "direct"
            ),
            key=lambda record: record.record_id,
        )
        self.normalizer.write_csv(eligible, self.run_dir / "candidate_pool" / "eligible_records.csv")
        pending_count = len(pending_records)
        pass_rate = round(len(eligible) / len(cumulative), 4) if cumulative else 0.0
        counts = {
            "merged_candidate_count": len(merged),
            "screened_before_round_count": len(previous),
            "screened_this_round_count": len(screened_batch),
            "screened_cumulative_count": len(cumulative),
            "pending_record_count": pending_count,
            "eligible_record_count": len(eligible),
            "needs_evidence_count": sum(record.screening_status == "needs_evidence" for record in cumulative),
            "out_of_scope_count": sum(record.screening_status == "out_of_scope" for record in cumulative),
            "eligible_pass_rate": pass_rate,
        }
        report = {
            "scope_card": "scope_card.json",
            "domain": self.request.domain,
            "round": round_number,
            "counts": counts,
            "selection_limits": {
                "min_space_papers": self.request.min_space_papers,
                "max_space_papers": selected_limit,
                "screening_budget_per_round": budget,
                "max_space_papers_effect": "scope-width review gate; never truncates eligible records",
            },
            "candidate_pool_exhausted": pending_count == 0,
            "representative_eligible": [
                {
                    "record_id": record.record_id,
                    "title": record.title,
                    "year": record.year,
                    "reason": record.screening_reason,
                    "coverage_topics": record.screening_coverage_topics,
                }
                for record in eligible[:10]
            ],
        }
        space_manifest.update({
            **counts,
            "screening_distribution": _screening_distribution(cumulative),
            "selected_distribution": _screening_distribution(eligible),
            "screening_report": report,
            "screening_rounds": [
                *list(space_manifest.get("screening_rounds", [])),
                {"round": round_number, **counts},
            ],
            "screening_rule": {
                "scope_card": "scope_card.json",
                "stages": ["claim_extraction", "scope_adjudication"],
                "eligible_tiers": ["direct"],
                "eligible_scope_relations": ["primary_target"],
                "coverage_topics": scope_card.coverage_topics,
                "selection_policy": "all evidence-qualified records; no ranking or cap-based truncation",
            },
        })
        self.logger.write_json("reports/screening_report.json", report)

        if pending_count > 0 and (len(eligible) < selected_limit or accept_over_limit):
            status = "screening_incomplete"
            message = (
                f"Reviewed {len(screened_batch)} papers this round (budget {budget}); "
                f"pending={pending_count}, eligible so far={len(eligible)}. "
                "Use screen-space --continue; completed judgments will not repeat model calls."
            )
        elif len(eligible) >= selected_limit and not accept_over_limit:
            status = "screening_scope_review_required"
            if pending_count:
                message = (
                    f"Eligible papers={len(eligible)}, at or above the suggested maximum {selected_limit}; "
                    f"pending={pending_count}. Inspect reports/screening_report.json for overly broad scope; "
                    "use screen-space --continue for remaining candidates, or adjust scope and use --rescreen."
                )
                status = "screening_incomplete"
            else:
                message = (
                    f"Eligible papers={len(eligible)}, at or above the suggested maximum {selected_limit}; "
                    "the full eligible list is preserved without truncation. Review the domain description, scope card, acceptance rate, and representative papers "
                    "to assess scope breadth; after confirmation, use screen-space --accept-over-limit to build from the full list."
                )
                status = "screening_scope_review_required"
        elif len(eligible) < self.request.min_space_papers:
            status = "screening_insufficient"
            message = (
                f"Insufficient references: all {len(cumulative)} candidates screened, eligible={len(eligible)}, "
                f"below the minimum {self.request.min_space_papers}. Candidates, judgments, and progress are saved; "
                "expand retrieval or add manual references, then use screen-space --rescreen."
            )
        else:
            status = "screening_completed"
            message = f"Construction-model screening completed; selected {len(eligible)} papers. Full-text construction can start independently."
            if accept_over_limit and len(eligible) >= selected_limit:
                space_manifest["screening_over_limit_accepted"] = True
        space_manifest.update({
            "status": status,
            "screening_finished_at": datetime.now().isoformat(),
            "screening_message": message,
            "selected_record_count": len(eligible),
        })
        space_records_path = self.run_dir / "candidate_pool" / "space_records.csv"
        if (
            status in {"screening_completed", "screening_scope_review_required"}
            and pending_count == 0
            and len(eligible) >= self.request.min_space_papers
        ):
            self.normalizer.write_csv(eligible, space_records_path)
            # Selection for full-text construction differs from eligibility; set only when the build collection is written.
            space_manifest["selected_for_build_count"] = len(eligible)
        else:
            space_records_path.unlink(missing_ok=True)
            space_manifest["selected_for_build_count"] = None
        self.logger.write_json("space_manifest.json", space_manifest)
        self._progress(message, "extract")
        return self.run_dir

    def request_taxonomy_pause(self) -> Path:
        """Request a safe pause at the next persisted taxonomy checkpoint."""
        self.logger.write_json("control/taxonomy_pause.json", {"requested_at": datetime.now().isoformat()})
        self._progress("Pause requested; stopping safely after the current node finishes and saves its checkpoint.", "space")
        return self.run_dir

    def build_space(
        self,
        *,
        rebuild_taxonomy: bool = False,
        resume_taxonomy: bool = False,
        retry_review_tree: str | None = None,
        scope_membership_mode: str | None = None,
        accept_over_limit: bool = False,
    ) -> Path:
        """Construct a taxonomy space from an already screened paper selection."""
        collection_manifest, _query_plan, scope_card = self._collection_context(require_scope_card=False)
        router = self.model_router or NoveltyModelRouter.from_environment()
        scope_card = scope_card or self._materialize_scope_card(
            collection_manifest,
            router.for_task(LLMTask.SCOPE_DEFINITION),
            router.for_task(LLMTask.SCOPE_ADMISSION_PROFILE),
        )
        extraction_client = router.for_task(LLMTask.PAPER_EXTRACTION)
        selected_path = self.run_dir / "candidate_pool" / "space_records.csv"
        manifest_path = self.run_dir / "space_manifest.json"
        if not selected_path.exists() or not manifest_path.exists():
            raise FileNotFoundError("build-space requires completed screening and space_records.csv")
        selected = self.normalizer.from_csv(selected_path)
        space_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        membership_mode = _resolve_scope_membership_mode(space_manifest, scope_membership_mode)
        selected_fingerprint = _selected_records_fingerprint(selected)
        existing_taxonomy_fingerprint = str(space_manifest.get("taxonomy_selection_fingerprint") or "")
        selection_changed = bool(existing_taxonomy_fingerprint) and existing_taxonomy_fingerprint != selected_fingerprint
        status = space_manifest.get("status")
        if rebuild_taxonomy and retry_review_tree:
            raise ValueError("choose either --rebuild-taxonomy or --retry-review-tree")
        retry_review_trees = _retry_review_trees(retry_review_tree)
        allowed_statuses = {
            "screening_completed",
            "building_space",
            "taxonomy_paused",
            "taxonomy_classification_unavailable",
            "taxonomy_audit_unavailable",
            "taxonomy_reconciliation_unavailable",
            "taxonomy_reconciliation_output_invalid",
        }
        if rebuild_taxonomy:
            allowed_statuses.update({"space_built", "taxonomy_review_required", "taxonomy_audit_unavailable"})
        if accept_over_limit:
            # Exceeding the suggested maximum triggers scope review without truncation; after confirmation,
            # build the full eligible list. The entire candidate pool must be screened first.
            if int(space_manifest.get("pending_record_count", 0)) > 0:
                raise ValueError(
                    "candidate pool still has unscreened records; continue with screen-space --continue "
                    "before accepting the over-limit selection"
                )
            allowed_statuses.add("screening_scope_review_required")
        if retry_review_trees:
            allowed_statuses.add("taxonomy_review_required")
        if resume_taxonomy:
            # A completed tree with review leaves has all durable construction
            # artifacts required for the bounded reconciliation pass.  Resume
            # therefore reuses those artifacts instead of rebuilding the tree.
            allowed_statuses.add("taxonomy_review_required")
        if status not in allowed_statuses:
            if status == "screening_scope_review_required":
                raise ValueError(
                    "screening stopped for scope review: the complete eligible list exceeds the suggested upper bound. "
                    "Inspect reports/screening_report.json and scope_card.json, then rerun build-space with "
                    "--accept-over-limit to construct from the full eligible list; no eligible record is truncated."
                )
            if status == "screening_incomplete":
                raise ValueError(
                    "screening has pending candidates; continue with screen-space --continue before building"
                )
            if status == "screening_insufficient":
                raise ValueError(
                    "screening retained fewer eligible papers than min_space_papers; see reports/screening_report.json"
                )
            raise ValueError("build-space requires screening_completed, an interrupted building_space status, or --rebuild-taxonomy after a completed build")
        pause_path = self.run_dir / "control" / "taxonomy_pause.json"
        if status in {"taxonomy_paused", "taxonomy_classification_unavailable", "taxonomy_audit_unavailable", "taxonomy_reconciliation_unavailable", "taxonomy_reconciliation_output_invalid"} and not resume_taxonomy:
            raise ValueError("taxonomy construction is paused or a model service was unavailable; resume with build-space --resume")
        if resume_taxonomy:
            pause_path.unlink(missing_ok=True)
            self._progress("Pause request cleared; resuming from the latest checkpoint.", "space")
        previous_fingerprint = str(space_manifest.get("build_selection_fingerprint") or "")
        if status == "building_space" and previous_fingerprint and previous_fingerprint != selected_fingerprint:
            raise ValueError("interrupted build artifacts belong to a different screened paper selection")
        if status in {"building_space", "taxonomy_paused", "taxonomy_classification_unavailable", "taxonomy_audit_unavailable"} and space_manifest.get("taxonomy_checkpoint"):
            checkpoint = space_manifest["taxonomy_checkpoint"]
            self._progress(
                f"Checkpoint found: tree={checkpoint.get('tree', 'unknown')}, stage={checkpoint.get('stage', 'unknown')}; reusing saved nodes.",
                "space",
            )
        selection_config = space_manifest.get("selection_config") or {}
        min_space_papers = int(selection_config.get("min_space_papers", self.request.min_space_papers))
        if len(selected) < min_space_papers:
            raise ValueError(f"build-space requires at least {min_space_papers} selected papers")
        space_manifest.update({
            "status": "building_space",
            "space_started_at": datetime.now().isoformat(),
            "build_selection_fingerprint": selected_fingerprint,
            "scope_membership_mode": membership_mode,
            "scope_membership_source": (
                "frozen_source_space"
                if membership_mode == "inherit_frozen"
                else "taxonomy_scope_revalidation"
            ),
            "model_routes": router.manifest(),
        })
        self.logger.write_json("space_manifest.json", space_manifest)

        downloads, downloads_reused = self._downloads_for_selection(selected)
        missing_downloads = [record for record in selected if record.record_id not in {item.record_id for item in downloads}]
        if missing_downloads:
            self._progress(f"Reusing {downloads_reused} archived full-text records; downloading {len(missing_downloads)} new papers.", "extract")
            resolved = self.downloader.resolve_many(
                missing_downloads,
                self.run_dir / "corpus" / "pdf",
                len(missing_downloads),
                progress_callback=lambda completed, total, item: self._progress(
                    f"Full-text download: processed {completed}/{total}; latest status: {'Succeeded' if item.success else 'Needs supplementation'}.", "extract"
                ),
            )
            downloads.extend(resolved)
            downloads = self._ordered_downloads(selected, downloads)
            self.logger.write_json("corpus/download_results.json", [item.model_dump(mode="json") for item in downloads])
        else:
            self._progress(f"Existing full-text downloads found; reusing {downloads_reused} records.", "extract")

        parsed, parsed_reused = self._parsed_for_downloads(downloads)
        parsed_ids = {paper.paper_id for paper in parsed}
        missing_parses = [item for item in downloads if item.success and item.paper_id not in parsed_ids]
        if missing_parses:
            self._progress(f"Reusing {parsed_reused} parsed papers; parsing {len(missing_parses)} new full texts.", "extract")
            newly_parsed = self._enrich_parsed(self.pdf_parser.parse_many(
                missing_parses,
                progress_callback=lambda completed, total, parsed_count: self._progress(
                    f"Full-text parsing: processed {completed}/{total}; successful={parsed_count}.", "extract"
                ),
            ), selected, downloads)
            parsed.extend(newly_parsed)
            parsed = self._ordered_parsed(downloads, parsed)
            self.logger.write_json("corpus/parsed_papers.json", [item.model_dump(mode="json") for item in parsed])
        else:
            self._progress(f"Existing parsed text found; reusing {parsed_reused} papers.", "extract")
        space_manifest.update({"downloaded_pdf_count": sum(item.success for item in downloads), "parsed_paper_count": len(parsed)})
        if len(parsed) < min_space_papers:
            self.logger.write_json("space_manifest.json", space_manifest)
            raise ValueError(
                f"taxonomy space needs {min_space_papers} parsed full texts; "
                f"only {len(parsed)} were available. Resolve the recorded PDF failures before freezing the space."
            )

        extractions, extraction_reused = self._extractions_for_papers(parsed)
        extracted_ids = {item.paper_id for item in extractions}
        missing_extractions = [paper for paper in parsed if paper.paper_id not in extracted_ids]
        if missing_extractions:
            self._progress(f"Reusing {extraction_reused} contribution pairs; extracting {len(missing_extractions)} new papers.", "space")
            packs = self._evidence_packs(
                missing_extractions,
                f"{scope_card.research_object} {scope_card.contribution_boundary}",
            )
            extractor = TaxonomyPaperExtractor(extraction_client, trace_dir=self.run_dir / "llm_raw" / "paper_extraction")
            new_extractions = []
            failures: list[dict[str, str]] = []
            for index, paper in enumerate(missing_extractions, start=1):
                try:
                    extraction = extractor.extract_one(paper, packs[paper.paper_id], scope_card=scope_card)
                    new_extractions.append(extraction)
                except Exception as exc:
                    failures.append({"paper_id": paper.paper_id, "error": f"{type(exc).__name__}: {exc}"})
                self._progress(f"Contribution extraction: processed {index}/{len(missing_extractions)} papers.", "space")
            extractions.extend(new_extractions)
            extractions = self._ordered_extractions(parsed, extractions)
            self.logger.write_json("paper_cards/extractions.json", [item.model_dump(mode="json") for item in extractions])
            self.logger.write_json("paper_cards/extraction_failures.json", failures)
        else:
            failures = self._cached_extraction_failures()
            self._progress(f"Existing extracted contributions found; reusing {extraction_reused} pairs.", "space")
        repository = TaxonomySpaceRepository(self.run_dir / "space")
        repository.initialize()
        admitted = [item for item in extractions if item.contributions and not item.needs_more_evidence]
        exclusion_path = self.run_dir / "space" / "taxonomy_scope_exclusions.json"
        if membership_mode == "inherit_frozen":
            # The holdout-derived corpus already fixed its membership against a
            # frozen source space.  Tree rebuilding changes taxonomy placement,
            # while this policy preserves the declared train/test split.
            persisted_exclusions: set[tuple[str, str]] = set()
            exclusion_path.unlink(missing_ok=True)
        else:
            persisted_exclusions = (
                set()
                if rebuild_taxonomy or selection_changed
                else _load_taxonomy_scope_exclusions(exclusion_path)
            )
            if not rebuild_taxonomy and not selection_changed:
                persisted_exclusions.update(
                    (item.paper_id, item.contribution_id)
                    for item in repository.reconciliation_state().scope_exclusions
                )
        if persisted_exclusions:
            admitted = _without_excluded_contributions(admitted, persisted_exclusions)
        primary_contribution_count = sum(
            contribution.contribution_scope.value == "primary"
            for extraction in admitted
            for contribution in extraction.contributions
        )
        independent_contribution_count = sum(
            contribution.contribution_scope.value == "independent"
            for extraction in admitted
            for contribution in extraction.contributions
        )
        space_manifest.update({
            "contribution_extraction_contract_version": "3.2",
            "extracted_paper_count": len(extractions),
            "admitted_paper_count": len(admitted),
            "primary_contribution_count": primary_contribution_count,
            "independent_contribution_count": independent_contribution_count,
            "extraction_failure_count": len(failures),
        })
        if len(admitted) < min_space_papers:
            self.logger.write_json("space_manifest.json", space_manifest)
            raise ValueError(
                f"taxonomy construction needs {min_space_papers} complete paper contribution pairs; "
                f"only {len(admitted)} papers passed evidence extraction."
            )

        self._progress("Constructing a reusable landscape with problem and solution trees and paper contribution edges.", "space")
        if rebuild_taxonomy or selection_changed:
            repository.reset()
            exclusion_path.unlink(missing_ok=True)
            space_manifest.pop("taxonomy_checkpoint", None)
            space_manifest["taxonomy_rebuilt_at"] = datetime.now().isoformat()
            reason = "User-requested rebuild" if rebuild_taxonomy else "Screened collection updated"
            self._progress(f"Cleared prior derived taxonomies and contribution edges: {reason}; reusing archived paper processing.", "space")
        elif retry_review_trees:
            repository.write_reconciliation_state(TaxonomyReconciliationState())
        if rebuild_taxonomy or selection_changed or retry_review_trees or not space_manifest.get("taxonomy_build_session_id"):
            space_manifest["taxonomy_build_session_id"] = f"taxonomy_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.logger.write_json("space_manifest.json", space_manifest)
        taxonomy_trace_dir = self.run_dir / "llm_raw" / "taxonomy" / str(space_manifest["taxonomy_build_session_id"])
        recovered_audits = _recover_taxonomy_audits_from_traces(repository, taxonomy_trace_dir)
        if recovered_audits:
            space_manifest["taxonomy_audit_ledger"] = {
                "path": "space/taxonomy_audits.json",
                "recovered_record_count": recovered_audits,
                "recovery_source": str(taxonomy_trace_dir),
            }
            self.logger.write_json("space_manifest.json", space_manifest)

        def persist_taxonomy_checkpoint(payload: dict[str, object]) -> None:
            space_manifest["taxonomy_checkpoint"] = {**payload, "updated_at": datetime.now().isoformat()}
            self.logger.write_json("space_manifest.json", space_manifest)
            if pause_path.exists():
                raise TaxonomyBuildPaused("pause requested after durable taxonomy checkpoint")

        def persist_interrupted_taxonomy_status(status: str, *, reason: str | None = None) -> None:
            """Persist one complete, resumable snapshot for every stopped build state."""
            integrity = TaxonomyIntegrityChecker().check(repository)
            quality = taxonomy_quality_report(
                repository,
                repository.audit_records(),
                alignment_completed=False,
            )
            quality["ready_for_freeze"] = False
            report: dict[str, object] = {
                "status": status,
                "integrity": integrity,
                "quality": quality,
                "checkpoint": space_manifest.get("taxonomy_checkpoint"),
                "scope_membership": {
                    "mode": membership_mode,
                    "source": space_manifest["scope_membership_source"],
                },
                "audit_ledger": {
                    "path": "space/taxonomy_audits.json",
                    "record_count": len(repository.audit_records()),
                },
                "resume_required": True,
            }
            if reason:
                report["reason"] = reason
            self.logger.write_json("reports/taxonomy_build_report.json", report)
            space_manifest.update({
                "status": status,
                "taxonomy_build_report": "reports/taxonomy_build_report.json",
                "integrity": integrity,
                "taxonomy_quality": quality,
                "paused_at": datetime.now().isoformat(),
            })
            self.logger.write_json("space_manifest.json", space_manifest)

        try:
            build_report = TaxonomyBuilder(
                router.for_task(LLMTask.TAXONOMY_DESIGN),
                repository,
                classifier_client=router.for_task(LLMTask.TAXONOMY_CLASSIFICATION),
                auditor_client=router.for_task(LLMTask.TAXONOMY_AUDIT),
                trace_dir=taxonomy_trace_dir,
                min_split_items=self.request.taxonomy_min_split_items,
                max_depth=self.request.taxonomy_max_depth,
                progress_callback=lambda event, payload: self._progress(
                    f"Dual-tree construction: {event}, {_format_taxonomy_progress(payload)}", "space"
                ),
                checkpoint_callback=persist_taxonomy_checkpoint,
                enable_level_alignment=True,
                retry_review_trees=retry_review_trees,
            ).build(admitted)
        except TaxonomyBuildPaused:
            persist_interrupted_taxonomy_status("taxonomy_paused")
            self._progress("Dual-tree construction paused at the latest checkpoint; use build-space --resume.", "space")
            return self.run_dir
        except TaxonomyAuditUnavailable as exc:
            persist_interrupted_taxonomy_status("taxonomy_audit_unavailable", reason=str(exc))
            self._progress("Independent audit produced no valid JSON; stopped revising this taxonomy level and retained paper processing results.", "space")
            return self.run_dir
        except TaxonomyClassificationUnavailable as exc:
            persist_interrupted_taxonomy_status("taxonomy_classification_unavailable", reason=str(exc))
            self._progress(
                f"Taxonomy model request interrupted ({exc.error_type}); stopped at the latest checkpoint. Restore the connection and use build-space --resume.",
                "space",
            )
            return self.run_dir
        try:
            reconciliation = TaxonomyReviewReconciler(
                repository,
                classifier_client=router.for_task(LLMTask.TAXONOMY_CLASSIFICATION),
                auditor_client=router.for_task(LLMTask.TAXONOMY_AUDIT),
                scope_client=router.for_task(LLMTask.SCREENING_SCOPE_ADJUDICATION),
                designer_client=router.for_task(LLMTask.TAXONOMY_DESIGN),
                trace_dir=self.run_dir / "llm_raw" / "taxonomy_reconciliation" / str(space_manifest["taxonomy_build_session_id"]),
                progress_callback=lambda event, payload: self._progress(
                    f"Dual-tree construction: {event}, {_format_taxonomy_progress(payload)}", "space"
                ),
            ).reconcile(
                admitted,
                scope_card,
                allow_scope_exclusion=membership_mode == "revalidate",
            )
        except TaxonomyReconciliationOutputInvalid as exc:
            persist_interrupted_taxonomy_status("taxonomy_reconciliation_output_invalid", reason=str(exc))
            self._progress("Taxonomy repair output failed the schema contract; both trees retained. Correct model output and use build-space --resume.", "space")
            return self.run_dir
        except TaxonomyReconciliationUnavailable as exc:
            persist_interrupted_taxonomy_status("taxonomy_reconciliation_unavailable", reason=str(exc))
            self._progress("Taxonomy repair model unavailable; both trees retained. Restore the connection and use build-space --resume.", "space")
            return self.run_dir
        self.logger.write_json("reports/taxonomy_reconciliation.json", reconciliation)
        all_exclusions = persisted_exclusions | {
            (str(item["paper_id"]), str(item["contribution_id"]))
            for item in reconciliation["scope_excluded_contributions"]
        }
        self.logger.write_json("space/taxonomy_scope_exclusions.json", [
            {"paper_id": paper_id, "contribution_id": contribution_id}
            for paper_id, contribution_id in sorted(all_exclusions)
        ])
        space_manifest["taxonomy_reconciliation_report"] = "reports/taxonomy_reconciliation.json"
        build_report["taxonomy_reconciliation"] = {
            "report": "reports/taxonomy_reconciliation.json",
            **{key: value for key, value in reconciliation.items() if key != "scope_decisions"},
        }
        build_report["scope_membership_mode"] = membership_mode
        build_report["scope_membership_source"] = space_manifest["scope_membership_source"]
        build_report["audit_ledger"] = {
            "path": "space/taxonomy_audits.json",
            "record_count": len(repository.audit_records()),
        }
        build_report["integrity"] = TaxonomyIntegrityChecker().check(repository)
        build_report["problem_leaf_count"] = build_report["integrity"]["problem_leaf_count"]
        build_report["solution_leaf_count"] = build_report["integrity"]["solution_leaf_count"]
        build_report["contribution_edge_count"] = build_report["integrity"]["contribution_edge_count"]
        build_report["quality"] = taxonomy_quality_report(
            repository,
            repository.audit_records(),
            alignment_completed=all(
                bool(tree.get("level_alignment_completed"))
                for tree in build_report["quality"]["trees"].values()
            ),
        )
        final_space_papers = {edge.paper_id for edge in repository.edges().edges}
        build_funnel = {
            "selected_for_build_count": len(selected),
            "downloaded_pdf_count": sum(item.success for item in downloads),
            "parsed_paper_count": len(parsed),
            "extracted_paper_count": len(extractions),
            "admitted_paper_count": len(admitted),
            "final_space_paper_count": len(final_space_papers),
            "extraction_failure_count": len(failures),
        }
        build_report["build_funnel"] = build_funnel
        space_manifest["build_funnel"] = build_funnel
        space_manifest["final_space_paper_count"] = len(final_space_papers)
        self.logger.write_json("reports/taxonomy_build_report.json", build_report)
        space_manifest["taxonomy_build_report"] = "reports/taxonomy_build_report.json"
        space_manifest["integrity"] = build_report["integrity"]
        space_manifest["taxonomy_selection_fingerprint"] = selected_fingerprint
        space_manifest["taxonomy_quality"] = build_report["quality"]

        if not build_report["quality"]["ready_for_freeze"]:
            space_manifest["status"] = "taxonomy_review_required"
            space_manifest["finished_at"] = datetime.now().isoformat()
            self.logger.write_json("space_manifest.json", space_manifest)
            self._progress("Both trees archived, but semantic quality has not passed the freeze threshold. See taxonomy_build_report.json.", "space")
            return self.run_dir

        if self.evaluate_idea:
            self._progress("Landscape constructed; GPT is retrieving candidates and performing semantic matching.", "verdict")
            matching = router.for_task(LLMTask.SEMANTIC_MATCHING)
            relation_verifier = router.for_task(LLMTask.SEMANTIC_RELATION_VERIFICATION)
            result = TaxonomyNoveltyMatcher(
                matching,
                repository,
                trace_dir=self.run_dir / "llm_raw" / "matching",
                relation_client=relation_verifier,
            ).evaluate(self.request.idea)
            self.logger.write_json("result/evaluation_result.json", result)
            report_json, report_markdown = write_novelty_report(
                self.request.idea,
                result,
                repository,
                self.run_dir / "result",
            )
            space_manifest["evaluation_result"] = "result/evaluation_result.json"
            space_manifest["evaluation_report"] = {
                "json": str(report_json.relative_to(self.run_dir)),
                "markdown": str(report_markdown.relative_to(self.run_dir)),
            }
            self._progress("User-facing novelty assessment report generated.", "verdict")
        space_manifest["status"] = "space_built"
        space_manifest["finished_at"] = datetime.now().isoformat()
        self.logger.write_json("space_manifest.json", space_manifest)
        self._progress("Dual-tree landscape and paper contribution edges archived.", "verdict")
        return self.run_dir

    def _downloads_for_selection(self, selected: list[CorpusPaperRecord]) -> tuple[list[DownloadedPaper], int]:
        """Reuse matching download records when screening changes the selected subset."""
        cached = self._load_cached_models("corpus/download_results.json", DownloadedPaper) or []
        by_record = {item.record_id: item for item in cached}
        reused = [by_record[record.record_id] for record in selected if record.record_id in by_record]
        return reused, len(reused)

    def _parsed_for_downloads(self, downloads: list[DownloadedPaper]) -> tuple[list[ParsedPaper], int]:
        """Reuse parsed full texts by stable paper identifier across selected subsets."""
        cached = self._load_cached_models("corpus/parsed_papers.json", ParsedPaper) or []
        by_paper = {item.paper_id: item for item in cached}
        reused = [by_paper[item.paper_id] for item in downloads if item.success and item.paper_id in by_paper]
        return reused, len(reused)

    def _extractions_for_papers(self, parsed: list[ParsedPaper]) -> tuple[list, int]:
        """Reuse only extractions created under the active contribution contract."""
        from novelty_eva.schemas.taxonomy import PaperTaxonomyExtraction

        cached = self._load_cached_models("paper_cards/extractions.json", PaperTaxonomyExtraction) or []
        by_paper = {
            item.paper_id: item
            for item in cached
            if item.extraction_contract_version == "3.2"
        }
        reused = [by_paper[item.paper_id] for item in parsed if item.paper_id in by_paper]
        return reused, len(reused)

    @staticmethod
    def _ordered_downloads(selected: list[CorpusPaperRecord], downloads: list[DownloadedPaper]) -> list[DownloadedPaper]:
        by_record = {item.record_id: item for item in downloads}
        return [by_record[record.record_id] for record in selected if record.record_id in by_record]

    @staticmethod
    def _ordered_parsed(downloads: list[DownloadedPaper], parsed: list[ParsedPaper]) -> list[ParsedPaper]:
        by_paper = {item.paper_id: item for item in parsed}
        return [by_paper[item.paper_id] for item in downloads if item.success and item.paper_id in by_paper]

    @staticmethod
    def _ordered_extractions(parsed: list[ParsedPaper], extractions: list) -> list:
        by_paper = {item.paper_id: item for item in extractions}
        return [by_paper[paper.paper_id] for paper in parsed if paper.paper_id in by_paper]

    def _cached_extraction_failures(self) -> list[dict[str, str]]:
        path = self.run_dir / "paper_cards" / "extraction_failures.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return []
        return [item for item in data if isinstance(item, dict) and isinstance(item.get("paper_id"), str)]

    def _load_cached_models(self, relative_path: str, model_type):
        path = self.run_dir / relative_path
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                return None
            return [model_type.model_validate(item) for item in data]
        except (FileNotFoundError, json.JSONDecodeError, ValueError):
            return None

    def _collection_context(
        self,
        *,
        require_scope_card: bool = True,
    ) -> tuple[dict[str, object], ResearchQueryPlan, ScopeCard | None]:
        collection_manifest_path = self.run_dir / "collection_manifest.json"
        automatic_candidates_path = self.run_dir / "candidate_pool" / "automatic_candidates.csv"
        if not collection_manifest_path.exists() or not automatic_candidates_path.exists():
            raise FileNotFoundError("space preparation requires a completed corpus collection directory")
        collection_manifest = json.loads(collection_manifest_path.read_text(encoding="utf-8"))
        raw_scope_card = collection_manifest.get("scope_card")
        if raw_scope_card is None:
            if require_scope_card:
                raise ValueError("collection manifest has no scope_card; rerun screening to materialize it from recorded inputs")
            scope_card = None
        else:
            scope_card = ScopeCard.model_validate(raw_scope_card)
        return collection_manifest, ResearchQueryPlan.model_validate(collection_manifest["query_plan"]), scope_card

    def _materialize_scope_card(
        self,
        collection_manifest: dict[str, object],
        client,
        profile_client=None,
    ) -> ScopeCard:
        """Create a canonical card for a legacy collected corpus from its archived inputs."""
        scope_card = ScopeCardBuilder(
            client,
            profile_client,
            trace_path=self.run_dir / "llm_raw" / "scope_card" / "scope_card.txt",
        ).build(self.request, self._seed_records())
        collection_manifest.update({
            "schema_version": "2.2",
            "scope_card": scope_card.model_dump(mode="json"),
            "scope_card_path": "scope_card.json",
            "scope_card_materialized_at": datetime.now().isoformat(),
        })
        self.logger.write_json("scope_card.json", scope_card.model_dump(mode="json"))
        self.logger.write_json("collection_manifest.json", collection_manifest)
        return scope_card

    def _screening_scope_card(
        self,
        collection_manifest: dict[str, object],
        scope_card: ScopeCard | None,
        router: NoveltyModelRouter,
    ) -> ScopeCard:
        """Return the complete semantic boundary used by one screening run."""
        if (
            scope_card is not None
            and scope_card.schema_version == "1.4"
            and scope_card.exclusion_boundary.strip()
            and scope_card.admission_profile is not None
        ):
            return scope_card
        return self._materialize_scope_card(
            collection_manifest,
            router.for_task(LLMTask.SCOPE_DEFINITION),
            router.for_task(LLMTask.SCOPE_ADMISSION_PROFILE),
        )

    def _collect_automatic_records(self, query_plan, seed_records: list[CorpusPaperRecord]) -> list[CorpusPaperRecord]:
        attempts: list[tuple[str, str, str, tuple[tuple[str, ...], ...], list[str]]] = []
        seen: set[str] = set()
        seen_source_queries: set[str] = set()
        skipped_source_queries: list[dict[str, str]] = []
        active_query_texts = [item.query for item in query_plan.queries] or [query_plan.primary_query]
        planned_queries = [
            *((item, arxiv_expression_from_text(item), query_term_groups_from_text(item)) for item in active_query_texts),
        ]
        rejected_queries: list[str] = []
        for item, arxiv_query, query_groups in planned_queries:
            query = " ".join(item.split())
            if not _is_searchable_query(query):
                if query:
                    rejected_queries.append(query)
                continue
            if not query or query.casefold() in seen:
                continue
            seen.add(query.casefold())
            scholarly_query = scholarly_query_from_text(query)
            source_key = _source_query_key(scholarly_query)
            if not scholarly_query:
                skipped_source_queries.append({"query": query, "reason": "fewer than two topic anchors"})
                continue
            if source_key in seen_source_queries:
                skipped_source_queries.append({"query": query, "reason": "duplicate topic-anchor query"})
                continue
            seen_source_queries.add(source_key)
            attempts.append((query, scholarly_query, arxiv_query, query_groups, list(self.request.databases)))
        if not attempts:
            raise ValueError("corpus collection needs at least one informative scholarly search query")
        if rejected_queries:
            self.logger.event("unusable_search_queries_skipped", {"queries": rejected_queries})
        if skipped_source_queries:
            self.logger.event("source_queries_skipped", {"queries": skipped_source_queries})
        per_query = max(50, (self.request.max_candidates + len(attempts) - 1) // len(attempts) * 2)
        batches: list[list[CorpusPaperRecord]] = []
        for index, (query, scholarly_query, arxiv_query, query_groups, databases) in enumerate(attempts, start=1):
            self._progress(f"Literature query {index}/{len(attempts)}: {query}", "extract")
            try:
                source_queries = {database: scholarly_query for database in databases}
                if "arxiv" in databases:
                    source_queries["arxiv"] = arxiv_query
                source_query_groups = {database: query_groups for database in databases}
                source_max_results = {
                    "openalex": self.request.openalex_max_results_per_query,
                    "arxiv": self.request.arxiv_max_results_per_query,
                }
                batch = self.search_service.search(
                    query=query,
                    databases=databases,
                    start_year=self.request.start_year,
                    end_year=self.request.end_year,
                    max_results=per_query,
                    source_queries=source_queries,
                    source_max_results=source_max_results,
                    source_query_groups=source_query_groups,
                )
                batches.append(batch)
                self._progress(
                    f"Query {index}/{len(attempts)} completed: records={len(batch)}, cumulative={sum(len(item) for item in batches)}.",
                    "extract",
                )
            except Exception as exc:
                self.logger.event("search_query_failed", {"query": query, "error": f"{type(exc).__name__}: {exc}"})
                batches.append([])
        return [*_interleave_record_batches(batches), *seed_records]

    def _seed_records(self) -> list[CorpusPaperRecord]:
        if not self.request.seed_corpus_csv:
            return []
        records = self.normalizer.from_csv(Path(self.request.seed_corpus_csv))
        return [record.model_copy(update={"source": "seed"}) for record in records]

    def _exclude_seed_paper(self, records: list[CorpusPaperRecord], *, pool: str) -> list[CorpusPaperRecord]:
        """Drop candidates that are the seed paper itself, by explicit identity only.

        The seed paper produced the research idea used for retrieval; it must not
        join the reference space or its own matching candidates.  Exclusion uses
        explicit identity fields (canonical title equality, and DOI equality when
        both sides carry a DOI) — never topical similarity.  The result — including
        a zero-match outcome — is archived for audit: zero matches mean "no
        identifiable seed-paper candidate found", not a verified absence of the
        target paper, and the archived limitation says so explicitly.
        """
        identity = self.request.seed_paper_identity
        if identity is None or not str(identity.title or "").strip():
            return records
        target_title = _canonical_paper_identity(identity.title)
        target_doi = _canonical_paper_identity(identity.doi)
        kept: list[CorpusPaperRecord] = []
        excluded: list[dict[str, object]] = []
        for record in records:
            title_match = bool(target_title) and _canonical_paper_identity(record.title) == target_title
            doi_match = bool(target_doi) and bool(record.doi) and _canonical_paper_identity(record.doi) == target_doi
            if title_match or doi_match:
                excluded.append({
                    **record.model_dump(mode="json"),
                    "matched_by": "doi" if doi_match and not title_match else "canonical_title",
                })
            else:
                kept.append(record)
        # Archive zero matches too: the exclusion rule ran but found no identifiable candidate match.
        # This does not prove the target paper is absent; title variants may evade identity matching.
        self.logger.write_json(f"candidate_pool/seed_paper_exclusions_{pool}.json", {
            "criteria": "explicit paper identity: canonical title / DOI equality; no topical-similarity exclusion",
            "pool": pool,
            "rule_applied": True,
            "seed_title": identity.title,
            "seed_paper_id": identity.paper_id,
            "seed_doi": identity.doi,
            "seed_sha256": identity.sha256,
            "candidate_count": len(records),
            "excluded_count": len(excluded),
            "excluded_records": excluded,
            "limitation": "Only candidates with the same title or DOI as the seed paper (ignoring case and punctuation) can be identified. Other versions and title variants may not be reliably identified or excluded. Zero matches means no seed paper was identified by this rule, not that the target paper is confirmed absent from the landscape.",
        })
        if excluded:
            self._progress(f"Excluded {len(excluded)} seed-paper candidates by identity; exclusion list archived.", "extract")
        else:
            self._progress("Seed-paper exclusion enabled; no identifiable seed-paper candidate matched (zero matches). Result archived.", "extract")
        return kept

    def _supplemental_records(
        self,
        manual_corpus_csv: Path | None,
        supplemental_corpus_csv: Path | None,
    ) -> list[CorpusPaperRecord]:
        records: list[CorpusPaperRecord] = []
        if supplemental_corpus_csv:
            records.extend(
                record.model_copy(update={"source": "local", "provenance": record.provenance or "local"})
                for record in self.normalizer.from_csv(supplemental_corpus_csv)
            )
        if manual_corpus_csv:
            records.extend(
                record.model_copy(update={"source": "manual", "provenance": record.provenance or "manual"})
                for record in self.normalizer.from_csv(manual_corpus_csv)
            )
        return records


    def _enrich_parsed(self, parsed: list[ParsedPaper], records: list[CorpusPaperRecord], downloads) -> list[ParsedPaper]:
        record_by_id = {record.record_id: record for record in records}
        record_by_paper = {item.paper_id: record_by_id.get(item.record_id) for item in downloads}
        enriched: list[ParsedPaper] = []
        for paper in parsed:
            record = record_by_paper.get(paper.paper_id)
            if record is None:
                enriched.append(paper)
                continue
            enriched.append(paper.model_copy(update={
                "title": record.title or paper.title,
                "year": record.year or paper.year,
                "venue": record.venue or paper.venue,
            }))
        return enriched

    def _evidence_packs(self, papers: list[ParsedPaper], focus_text: str):
        builder = PaperEvidencePackBuilder()
        packs = {
            paper.paper_id: builder.build(paper, focus_text=focus_text, max_chars=self.request.max_paper_chars)
            for paper in papers
        }
        for paper_id, pack in packs.items():
            self.logger.write_json(f"evidence_packs/{paper_id}.json", pack)
            self.logger.write_text(f"evidence_packs/{paper_id}.txt", pack.text)
        return packs

    def _progress(self, message: str, phase: str) -> None:
        self.logger.event("progress", {"phase": phase, "message": message})
        if self.progress_callback:
            self.progress_callback(message, phase)

    def _on_retrieval_progress(self, event: str, payload: dict[str, object]) -> None:
        if event == "source_completed":
            self._progress(
                f"Source {payload['source']} completed: records={payload['records']}.",
                "extract",
            )
        elif event == "source_retry_scheduled":
            self._progress(
                f"Source {payload['source']} returned HTTP {payload['status_code']}; retry {payload['attempt']} in {payload['delay_seconds']:.0f}s.",
                "extract",
            )
        elif event == "source_records_received":
            self._progress(
                f"Source {payload['source']} candidates: retrieved={payload['retrieved']}, retained={payload['retained']}.",
                "extract",
            )


def _fresh_run_dir(root: Path, base_name: str) -> Path:
    candidate = root / base_name
    if not candidate.exists():
        return candidate
    for index in range(1, 1000):
        candidate = root / f"{base_name}_{index:03d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"could not allocate a run directory under {root}")


def _selected_records_fingerprint(records: list[CorpusPaperRecord]) -> str:
    """Bind resumable build artifacts to the exact screened paper selection."""
    identity = "\n".join(
        f"{record.record_id}\x1f{record.paper_id or ''}"
        for record in sorted(records, key=lambda item: item.record_id)
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _optional_path(value: str | None) -> Path | None:
    return Path(value) if value else None


def _canonical_paper_identity(value: str | None) -> str:
    """Normalize optional source identifiers for cross-artifact joins."""
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def _read_holdout_manifest(path: Path) -> list[dict[str, str]]:
    """Read a tabular contribution holdout manifest with explicit atomic keys."""
    delimiter = "\t" if path.suffix.casefold() == ".tsv" else ","
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=delimiter))
    required_fields = {"paper_id"}
    if not rows or not required_fields.issubset(rows[0]):
        raise ValueError("holdout manifest requires a paper_id column")
    normalized: list[dict[str, str]] = []
    for index, row in enumerate(rows, start=2):
        paper_id = str(row.get("paper_id") or "").strip()
        contribution_id = str(row.get("contribution_id") or "primary").strip() or "primary"
        if not paper_id:
            raise ValueError(f"holdout manifest row {index} has an empty paper_id")
        normalized.append({
            "case_id": str(row.get("case_id") or f"holdout_{index - 1:03d}").strip(),
            "paper_id": paper_id,
            "contribution_id": contribution_id,
            "reference_stratum": str(row.get("reference_stratum") or "").strip(),
        })
    return normalized


def _read_json_list(path: Path) -> list[dict[str, object]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"reusable holdout artifact is missing: {path}") from exc
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"reusable holdout artifact must contain a JSON object list: {path}")
    return payload


def _validate_reusable_construction_artifacts(
    train_records: list[CorpusPaperRecord],
    downloads: list[dict[str, object]],
    parsed: list[dict[str, object]],
    extractions: list[dict[str, object]],
) -> None:
    """Verify that an immutable-derived collection can reuse frozen artifacts."""
    record_ids = {record.record_id for record in train_records}
    download_by_record = {str(item.get("record_id", "")): item for item in downloads}
    missing_downloads = sorted(record_ids - set(download_by_record))
    unsuccessful = [record_id for record_id, item in download_by_record.items() if not item.get("success")]
    if missing_downloads or unsuccessful:
        detail = missing_downloads[:3] or unsuccessful[:3]
        raise ValueError(f"derived collection lacks reusable successful downloads: {detail}")
    paper_ids = {str(item.get("paper_id", "")) for item in downloads}
    parsed_ids = {str(item.get("paper_id", "")) for item in parsed}
    extraction_ids = {str(item.get("paper_id", "")) for item in extractions}
    if paper_ids - parsed_ids:
        raise ValueError("derived collection lacks reusable parsed papers")
    if paper_ids - extraction_ids:
        raise ValueError("derived collection lacks reusable contribution extractions")


def _read_cutoff_date_audit(path: Path, cutoff_date: date) -> dict[str, dict[str, str]]:
    """Load reviewed paper dates and verify their declared cutoff partition."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required_fields = {"record_id", "first_public_date", "cutoff_partition"}
    if not rows or not required_fields.issubset(rows[0]):
        raise ValueError(f"cutoff date audit requires columns: {', '.join(sorted(required_fields))}")
    by_record: dict[str, dict[str, str]] = {}
    for row in rows:
        record_id = str(row.get("record_id") or "").strip()
        if not record_id:
            continue
        if record_id in by_record:
            raise ValueError(f"cutoff date audit contains duplicate record_id: {record_id}")
        raw_date = str(row.get("first_public_date") or "").strip()
        precision = str(row.get("date_precision") or "day").strip().casefold()
        expected = _partition_audited_date(raw_date, precision, cutoff_date, record_id)
        declared = str(row.get("cutoff_partition") or "").strip()
        accepted = _declared_cutoff_partition(declared, cutoff_date)
        if accepted != expected:
            raise ValueError(
                f"cutoff date audit partition conflicts with {record_id}: {declared} vs {raw_date}"
            )
        by_record[record_id] = {
            "partition": expected,
            "first_public_date": raw_date,
            "date_basis": str(row.get("date_basis") or "reviewed date audit").strip(),
            "metadata_source_url": str(row.get("metadata_source_url") or "").strip(),
        }
    return by_record


def _declared_cutoff_partition(value: str, cutoff_date: date) -> str | None:
    """Interpret a ledger partition label only when it names the active cutoff."""
    if value in {"historical", "future"}:
        return value
    for prefix, partition in (("at_or_before_", "historical"), ("after_", "future")):
        if value.startswith(prefix) and value.removeprefix(prefix) == cutoff_date.isoformat():
            return partition
    return None


def _partition_audited_date(raw_date: str, precision: str, cutoff_date: date, record_id: str) -> str:
    """Partition a reviewed day, month, or year date without inventing precision."""
    if precision == "day":
        try:
            return "historical" if date.fromisoformat(raw_date) <= cutoff_date else "future"
        except ValueError as exc:
            raise ValueError(f"cutoff date audit has invalid day date for {record_id}: {raw_date}") from exc
    if precision == "month":
        match = re.fullmatch(r"(\d{4})-(\d{2})", raw_date)
        if match is None:
            raise ValueError(f"cutoff date audit has invalid month date for {record_id}: {raw_date}")
        year, month = (int(value) for value in match.groups())
        if not 1 <= month <= 12:
            raise ValueError(f"cutoff date audit has invalid month date for {record_id}: {raw_date}")
        if (year, month) < (cutoff_date.year, cutoff_date.month):
            return "historical"
        if (year, month) > (cutoff_date.year, cutoff_date.month):
            return "future"
        if cutoff_date.day == monthrange(year, month)[1]:
            return "historical"
        raise ValueError(f"cutoff date audit month precision is insufficient for {record_id}: {raw_date}")
    if precision == "year":
        if not re.fullmatch(r"\d{4}", raw_date):
            raise ValueError(f"cutoff date audit has invalid year date for {record_id}: {raw_date}")
        year = int(raw_date)
        if year < cutoff_date.year:
            return "historical"
        if year > cutoff_date.year:
            return "future"
        raise ValueError(f"cutoff date audit year precision is insufficient for {record_id}: {raw_date}")
    raise ValueError(f"cutoff date audit has unsupported date_precision for {record_id}: {precision}")


def _resolve_cutoff_partition(
    record: CorpusPaperRecord,
    frozen_paper_id: str,
    cutoff_date: date,
    audited: dict[str, str] | None,
) -> dict[str, str]:
    """Resolve one paper's temporal membership without guessing in the cutoff year."""
    if audited is not None:
        return audited
    arxiv_match = re.search(r"(?<!\d)(\d{2})(0[1-9]|1[0-2])_\d{4,5}(?:v\d+)?", frozen_paper_id)
    if arxiv_match:
        year = 2000 + int(arxiv_match.group(1))
        month = int(arxiv_match.group(2))
        first_public_date = date(year, month, 1)
        return {
            "partition": "historical" if first_public_date <= cutoff_date else "future",
            "first_public_date": first_public_date.isoformat(),
            "date_basis": "arXiv identifier month",
            "metadata_source_url": record.url,
        }
    if record.year < cutoff_date.year:
        return {
            "partition": "historical",
            "first_public_date": f"{record.year:04d}-01-01",
            "date_basis": "metadata publication year before cutoff year",
            "metadata_source_url": record.url,
        }
    if record.year > cutoff_date.year:
        return {
            "partition": "future",
            "first_public_date": f"{record.year:04d}-01-01",
            "date_basis": "metadata publication year after cutoff year",
            "metadata_source_url": record.url,
        }
    return {
        "partition": "unresolved",
        "first_public_date": "",
        "date_basis": "exact date required for cutoff year",
        "metadata_source_url": record.url,
    }


def _cutoff_audit_tsv(rows: list[dict[str, object]]) -> str:
    """Serialize the temporal decision ledger in a reviewable tabular form."""
    fields = [
        "record_id",
        "paper_id",
        "title",
        "year",
        "partition",
        "first_public_date",
        "date_basis",
        "metadata_source_url",
    ]
    rendered = ["\t".join(fields)]
    for row in rows:
        rendered.append("\t".join(str(row.get(field, "")).replace("\t", " ").replace("\n", " ") for field in fields))
    return "\n".join(rendered) + "\n"


def _interleave_record_batches(batches: list[list[CorpusPaperRecord]]) -> list[CorpusPaperRecord]:
    """Preserve representation from every planned query before candidate capping."""
    records: list[CorpusPaperRecord] = []
    for index in range(max((len(batch) for batch in batches), default=0)):
        records.extend(batch[index] for batch in batches if index < len(batch))
    return records


def _source_distribution(records: list[CorpusPaperRecord]) -> dict[str, int]:
    distribution: dict[str, int] = {}
    for record in records:
        source = record.source_db or record.source or "unknown"
        distribution[source] = distribution.get(source, 0) + 1
    return dict(sorted(distribution.items()))


def _record_coverage_topics(record: CorpusPaperRecord) -> set[str]:
    return {topic.strip() for topic in record.screening_coverage_topics.split(";") if topic.strip()}


def _screening_distribution(records: list[CorpusPaperRecord]) -> dict[str, dict[str, int]]:
    fields = {
        "status": "screening_status",
        "relevance_tier": "screening_relevance_tier",
        "scope_relation": "screening_scope_relation",
        "scope_claim_basis": "screening_scope_claim_basis",
        "claim_form": "screening_claim_form",
        "intervention_target": "screening_intervention_target",
        "operating_context": "screening_operating_context",
        "generality_claim": "screening_generality_claim",
        "contribution_role": "screening_contribution_role",
        "publication_evidence": "screening_publication_evidence",
        "reference_value": "screening_reference_value",
    }
    distribution: dict[str, dict[str, int]] = {}
    for label, field in fields.items():
        counts: dict[str, int] = {}
        for record in records:
            value = str(getattr(record, field) or "unknown")
            counts[value] = counts.get(value, 0) + 1
        distribution[label] = dict(sorted(counts.items()))
    coverage_counts: dict[str, int] = {}
    for record in records:
        for topic in _record_coverage_topics(record):
            coverage_counts[topic] = coverage_counts.get(topic, 0) + 1
    distribution["coverage_topics"] = dict(sorted(coverage_counts.items()))
    return distribution


def _screening_stage_display_name(stage: str) -> str:
    """Render the persisted screening task name in concise progress output."""
    return {
        "claim_extraction": "Claim extraction",
        "scope_adjudication": "Scope adjudication",
    }.get(stage, stage)


def _screening_model_unavailable(
    records: list[CorpusPaperRecord],
    diagnostics: list[dict[str, object]],
) -> bool:
    """Separate recoverable model interruption from a genuine scope-size result."""
    if not _has_unprocessed_screening_records(records):
        return False
    unavailable_types = {"APIConnectionError", "APITimeoutError", "APIStatusError", "RateLimitError"}
    return any(
        item.get("stage") in {"claim_extraction", "scope_adjudication"}
        and _diagnostic_error_type(item) in unavailable_types
        for item in diagnostics
    )


def _screening_output_incomplete(
    records: list[CorpusPaperRecord],
    diagnostics: list[dict[str, object]],
) -> bool:
    """Report exhausted structured-output recovery without mislabeling model availability."""
    if not _has_unprocessed_screening_records(records):
        return False
    return any(
        item.get("stage") in {"claim_extraction", "scope_adjudication"}
        and _diagnostic_error_type(item) == "LLMOutputParseError"
        for item in diagnostics
    )


def _has_unprocessed_screening_records(records: list[CorpusPaperRecord]) -> bool:
    return any(
        record.screening_status == "needs_evidence" and not record.screening_reviewed
        for record in records
    )


def _diagnostic_error_type(item: dict[str, object]) -> str:
    declared = str(item.get("error_type") or "").strip()
    if declared:
        return declared
    return str(item.get("error") or "").split(":", 1)[0].strip()


def _format_taxonomy_progress(payload: dict[str, object]) -> str:
    fields = (
        ("tree", "Tree"),
        ("stage", "Stage"),
        ("node_id", "Node"),
        ("items", "Paper"),
        ("batch_index", "Current batch"),
        ("total_batches", "Total batches"),
        ("processed_items", "Processed papers"),
        ("unresolved", "Review needed"),
        ("review_items", "Papers for review"),
        ("revision_count", "Revision round"),
        ("approved", "Approved"),
        ("error_type", "Error type"),
    )
    return "，".join(
        f"{label}={payload[key]}"
        for key, label in fields
        if key in payload and payload[key] not in {None, ""}
    )


def _retry_review_trees(value: str | None) -> set[TaxonomyTreeKind]:
    if value == "both":
        return {TaxonomyTreeKind.PROBLEM, TaxonomyTreeKind.SOLUTION}
    if value:
        return {TaxonomyTreeKind(value)}
    return set()


def _load_taxonomy_scope_exclusions(path: Path) -> set[tuple[str, str]]:
    """Read durable contribution-pair exclusions without trusting malformed entries."""
    if not path.exists():
        return set()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if not isinstance(payload, list):
        return set()
    return {
        (str(item.get("paper_id", "")).strip(), str(item.get("contribution_id", "")).strip())
        for item in payload
        if isinstance(item, dict)
        and str(item.get("paper_id", "")).strip()
        and str(item.get("contribution_id", "")).strip()
    }


def _without_excluded_contributions(
    extractions: list[PaperTaxonomyExtraction],
    exclusions: set[tuple[str, str]],
) -> list[PaperTaxonomyExtraction]:
    """Apply persisted scope decisions at contribution-pair granularity."""
    retained: list[PaperTaxonomyExtraction] = []
    for extraction in extractions:
        contributions = [
            contribution
            for contribution in extraction.contributions
            if (extraction.paper_id, contribution.contribution_id) not in exclusions
        ]
        if contributions:
            retained.append(extraction.model_copy(update={"contributions": contributions}))
    return retained


def _resolve_scope_membership_mode(manifest: dict[str, object], override: str | None) -> str:
    """Resolve an explicit membership policy before taxonomy mutations begin."""
    mode = str(override or manifest.get("scope_membership_mode") or "revalidate")
    if mode not in {"revalidate", "inherit_frozen"}:
        raise ValueError(f"unsupported scope membership mode: {mode}")
    immutable_derivation = manifest.get("holdout_manifest") or manifest.get("temporal_cutoff_manifest")
    if mode == "inherit_frozen" and not (manifest.get("derived_from") and immutable_derivation):
        raise ValueError("inherit_frozen scope membership requires immutable holdout or temporal-cutoff provenance")
    return mode


def _recover_taxonomy_audits_from_traces(repository: TaxonomySpaceRepository, trace_dir: Path) -> int:
    """Backfill legacy audit provenance from valid raw model responses once.

    Earlier runs already retained raw audit responses, while their aggregate
    report kept audit counts only in process memory.  This recovery converts
    those verifiable responses into the same durable ledger used by new runs.
    A populated ledger always takes precedence, so resumed processes never
    duplicate recovered evidence.
    """
    repository.initialize()
    if repository.audit_records() or not trace_dir.exists():
        return 0
    parser = LLMJsonParser()
    recovered = 0
    for tree in TaxonomyTreeKind:
        audit_dir = trace_dir / tree.value / "audit"
        for path in sorted(audit_dir.glob("*.txt")):
            try:
                audit = parser.parse_model(path.read_text(encoding="utf-8"), TaxonomyLayerAudit)
            except Exception:
                continue
            parent_id, separator, _sequence = path.stem.rpartition("_")
            if not separator or not parent_id:
                continue
            repository.append_audit_record({
                "stage": "taxonomy_layer_audit",
                "tree": tree.value,
                "parent_id": parent_id,
                "approved": audit.approved,
                "action": audit.action.value if audit.action else None,
                "category_ids_needing_revision": audit.category_ids_needing_revision,
                "item_ids_needing_reassignment": audit.item_ids_needing_reassignment,
                "reason": audit.reason,
                "source": "trace_recovery",
                "raw_response_path": str(path),
            })
            recovered += 1
    return recovered


def _source_query_key(query: str) -> str:
    """Canonicalize a source-agnostic query for request-level de-duplication."""
    return " ".join(sorted(query.casefold().split()))


def _is_searchable_query(query: str) -> bool:
    return len(re.findall(r"[A-Za-z][A-Za-z0-9+-]{2,}", query)) >= 3
