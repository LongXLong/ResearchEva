"""ATLAS-inspired construction of paper contribution taxonomies."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from novelty_eva.llm.client import LLMClient
from novelty_eva.llm.parser import LLMJsonParser
from novelty_eva.schemas.common import Evidence, EvidenceInstance
from novelty_eva.schemas.taxonomy import (
    ContributionEdge,
    ContributionEdgeDocument,
    PaperContributionDraft,
    PaperTaxonomyExtraction,
    TaxonomyAssignmentDocument,
    TaxonomyAlignmentDocument,
    TaxonomyAuditAction,
    TaxonomyBuildState,
    TaxonomyLayerAudit,
    TaxonomyPendingBranch,
    TaxonomyTerminalPlacementAudit,
    TaxonomyLeafDraft,
    TaxonomyNode,
    TaxonomyNodeKind,
    TaxonomyRevisionStrategy,
    TaxonomySplitDesign,
    TaxonomyTreeDocument,
    TaxonomyTreeKind,
)
from novelty_eva.storage.taxonomy_repository import TaxonomyIntegrityChecker, TaxonomySpaceRepository
from novelty_eva.taxonomy.quality import taxonomy_quality_report
from novelty_eva.utils.exceptions import LLMOutputParseError


@dataclass(frozen=True)
class _TreeItem:
    """One paper side awaiting a location in one taxonomy tree."""

    item_id: str
    paper_id: str
    title: str
    year: int | None
    venue: str | None
    contribution: PaperContributionDraft
    draft: TaxonomyLeafDraft
    tree: TaxonomyTreeKind


@dataclass
class _PartitionValidation:
    """The validated remainder of one taxonomy layer."""

    design: TaxonomySplitDesign
    assignments: dict[str, str]
    review_items: list[_TreeItem]
    result: TaxonomyLayerAudit
    revision_count: int
    stop_split: bool = False
    termination_reason: str = ""


class TaxonomyBuildPaused(RuntimeError):
    """Raised after a durable taxonomy checkpoint observes a pause request."""


class TaxonomyAuditUnavailable(RuntimeError):
    """Raised when an independent audit cannot produce a verifiable finding."""


class TaxonomyClassificationUnavailable(RuntimeError):
    """Raised when the classification model is unavailable before a semantic result exists."""

    def __init__(self, *, parent: TaxonomyNode, item_count: int, cause: Exception):
        self.node_id = parent.node_id
        self.item_count = item_count
        self.error_type = type(cause).__name__
        super().__init__(
            f"classification model unavailable at {parent.tree.value}/{parent.node_id} "
            f"for {item_count} contributions: {self.error_type}: {cause}"
        )


class TaxonomyBuilder:
    """Build both semantic trees and contribution edges from paper extractions.

    The builder separates dimension design from batch classification.  Tree
    mutations stay in Python; the LLM only proposes category semantics and
    assignments validated by the schemas in ``schemas.taxonomy``.
    """

    def __init__(
        self,
        client: LLMClient,
        repository: TaxonomySpaceRepository,
        *,
        classifier_client: LLMClient | None = None,
        auditor_client: LLMClient | None = None,
        trace_dir: Path | None = None,
        min_split_items: int = 12,
        max_depth: int = 4,
        sample_size: int = 80,
        batch_size: int = 6,
        max_revisions: int = 3,
        progress_callback: Callable[[str, dict[str, object]], None] | None = None,
        checkpoint_callback: Callable[[dict[str, object]], None] | None = None,
        enable_level_alignment: bool = False,
        retry_review_trees: set[TaxonomyTreeKind] | None = None,
    ):
        self.client = client
        self.classifier_client = classifier_client or client
        self.auditor_client = auditor_client or client
        self.repository = repository
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.min_split_items = max(4, min_split_items)
        self.max_depth = max(1, max_depth)
        self.sample_size = max(8, sample_size)
        self.batch_size = max(1, batch_size)
        self.max_revisions = max(0, max_revisions)
        self.parser = LLMJsonParser()
        self.progress_callback = progress_callback
        self.checkpoint_callback = checkpoint_callback
        self.enable_level_alignment = enable_level_alignment
        self.retry_review_trees = set(retry_review_trees or set())
        self._aligned_trees: set[TaxonomyTreeKind] = set()
        self._leaf_ids: dict[str, str] = {}
        self._diagnostics: list[dict[str, object]] = []
        self._active_documents: dict[TaxonomyTreeKind, TaxonomyTreeDocument] = {}
        self._tree_processing: dict[str, dict[str, int]] = {}
        self._build_state = TaxonomyBuildState()

    def build(self, extractions: list[PaperTaxonomyExtraction]) -> dict[str, object]:
        """Add extracted papers to a reusable space and return its audit report."""
        self.repository.initialize()
        self._build_state = self.repository.build_state()
        # Audit findings are durable evidence about the already-persisted
        # taxonomy.  A resumed process starts with that evidence, then appends
        # any new audit findings it produces in this invocation.
        self._diagnostics = self.repository.audit_records()
        valid = [item for item in extractions if item.contributions and not item.needs_more_evidence]
        if len(valid) != len(extractions):
            self._diagnostics.append({
                "stage": "extraction_admission",
                "retained": len(valid),
                "deferred": len(extractions) - len(valid),
                "reason": "papers requesting more evidence stay outside the frozen taxonomy",
            })
        for tree in (TaxonomyTreeKind.PROBLEM, TaxonomyTreeKind.SOLUTION):
            self._emit_progress("Starting taxonomy construction", {"tree": tree.value, "items": len(valid)})
            document = self.repository.tree(tree)
            document = self._ensure_root(document)
            category_structure_before = self._category_structure_signature(document)
            if tree in self.retry_review_trees:
                document, requeued = self._remove_review_queue(document)
                if requeued:
                    self._diagnostics.append({
                        "stage": "taxonomy_review_retry",
                        "tree": tree.value,
                        "requeued_leaf_count": requeued,
                    })
                    self._emit_progress("Papers awaiting review returned to construction queue", {
                        "tree": tree.value,
                        "items": requeued,
                    })
            self._active_documents[tree] = document
            items = self._new_tree_items(valid, tree, document)
            if not self._pending_branches(tree):
                recovered = self._recover_root_classification_from_trace(document, items)
                if recovered:
                    self._emit_progress("Interrupted taxonomy batch restored", {
                        "tree": tree.value,
                        "node_id": recovered.node_id,
                        "completed_items": len(recovered.assignments),
                        "items": len(items),
                    })
            try:
                if self._pending_branches(tree):
                    self._emit_progress("Incomplete taxonomy branch found; resuming from latest audit state", {
                        "tree": tree.value,
                        "branches": len(self._pending_branches(tree)),
                    })
                    self._resume_pending_branches(document, items)
                    items = self._new_tree_items(valid, tree, document)
                self._tree_processing[tree.value] = {"new_item_count": len(items)}
                if items:
                    self._place_items(document, items)
                    self._ensure_leaf_coverage(document, root=next(node for node in document.nodes if node.parent_id is None), items=items)
            except TaxonomyClassificationUnavailable as exc:
                # A transport failure is not semantic evidence. Persist the
                # completed portion so a resumed run can continue without
                # converting the remaining papers into review leaves.
                self.repository.write_tree(document)
                self._checkpoint(document, "classification_unavailable", {
                    "tree": tree.value,
                    "node_id": exc.node_id,
                    "items": exc.item_count,
                    "error_type": exc.error_type,
                })
                raise
            self._tree_processing[tree.value]["category_structure_changed"] = (
                category_structure_before != self._category_structure_signature(document)
            )
            self.repository.write_tree(document)
            self._checkpoint(document, "tree_completed", {"tree": tree.value, "node_count": len(document.nodes)})
            self._emit_progress("Taxonomy saved", {"tree": tree.value, "node_count": len(document.nodes)})
        self._write_contribution_edges(valid)
        if self.enable_level_alignment:
            for tree in TaxonomyTreeKind:
                try:
                    document = self.repository.tree(tree)
                    if self._tree_processing[tree.value]["category_structure_changed"]:
                        self._align_tree_levels(document)
                    else:
                        self._reuse_level_alignment(document)
                except Exception as exc:
                    self._diagnostics.append({
                        "stage": "level_alignment",
                        "tree": tree.value,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
        self._emit_progress("Paper contribution edges saved", {"edge_source_papers": len(valid)})
        integrity = TaxonomyIntegrityChecker().check(self.repository)
        return {
            "papers_received": len(extractions),
            "papers_admitted": len(valid),
            "problem_leaf_count": integrity["problem_leaf_count"],
            "solution_leaf_count": integrity["solution_leaf_count"],
            "contribution_edge_count": integrity["contribution_edge_count"],
            "diagnostics": self._diagnostics,
            "integrity": integrity,
            "quality": self._quality_report(),
            "tree_processing": self._tree_processing,
        }

    def _new_tree_items(
        self,
        extractions: list[PaperTaxonomyExtraction],
        tree: TaxonomyTreeKind,
        document: TaxonomyTreeDocument,
    ) -> list[_TreeItem]:
        known = {
            (node.paper_id, node.contribution_id)
            for node in document.nodes
            if node.node_kind == TaxonomyNodeKind.PAPER_LEAF
        }
        items: list[_TreeItem] = []
        for extraction in extractions:
            for contribution in extraction.contributions:
                key = (extraction.paper_id, contribution.contribution_id)
                if key in known:
                    self._leaf_ids[self._side_key(extraction.paper_id, contribution.contribution_id, tree)] = next(
                        node.node_id
                        for node in document.nodes
                        if node.paper_id == extraction.paper_id and node.contribution_id == contribution.contribution_id
                    )
                    continue
                draft = contribution.problem if tree == TaxonomyTreeKind.PROBLEM else contribution.solution
                items.append(_TreeItem(
                    item_id=self._side_key(extraction.paper_id, contribution.contribution_id, tree),
                    paper_id=extraction.paper_id,
                    title=extraction.title,
                    year=extraction.year,
                    venue=extraction.venue,
                    contribution=contribution,
                    draft=draft,
                    tree=tree,
                ))
        return items

    def _ensure_root(self, document: TaxonomyTreeDocument) -> TaxonomyTreeDocument:
        if any(node.parent_id is None for node in document.nodes):
            return document
        root = TaxonomyNode(
            node_id=f"{document.tree.value}_root",
            tree=document.tree,
            node_kind=TaxonomyNodeKind.CATEGORY,
            label=f"{document.tree.value}_space",
            definition=f"Reusable {document.tree.value} taxonomy for research-paper contributions.",
            semantic_rank=0,
            splitting_dimension="research contribution scope",
            inclusion_criteria="A retained paper contribution belongs to exactly one primary path.",
            exclusion_criteria="",
        )
        return document.model_copy(update={"nodes": [*document.nodes, root]})

    def _place_items(self, document: TaxonomyTreeDocument, items: list[_TreeItem]) -> None:
        root = next(node for node in document.nodes if node.parent_id is None)
        if self._semantic_children(document, root.node_id):
            self._route_into_existing(document, root, items)
            return
        self._build_branch(document, root, items, depth=0)

    def _pending_branches(self, tree: TaxonomyTreeKind) -> list[TaxonomyPendingBranch]:
        return [branch for branch in self._build_state.pending_branches if branch.tree == tree]

    def _replace_pending_branch(self, branch: TaxonomyPendingBranch) -> None:
        retained = [
            item for item in self._build_state.pending_branches
            if (item.tree, item.node_id) != (branch.tree, branch.node_id)
        ]
        self._build_state = TaxonomyBuildState(
            pending_branches=[*retained, branch],
            reconciliation=self._build_state.reconciliation,
        )
        self.repository.write_build_state(self._build_state)

    def _complete_pending_branch(self, document: TaxonomyTreeDocument, parent: TaxonomyNode) -> None:
        self.repository.write_tree(document)
        self._build_state = TaxonomyBuildState(
            pending_branches=[
                branch for branch in self._build_state.pending_branches
                if (branch.tree, branch.node_id) != (parent.tree, parent.node_id)
            ],
            reconciliation=self._build_state.reconciliation,
        )
        self.repository.write_build_state(self._build_state)

    def _set_pending_audit(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        design: TaxonomySplitDesign,
        assignments: dict[str, str],
        review_items: list[_TreeItem],
        history: list[dict[str, object]],
        *,
        stage: str = "audit",
    ) -> None:
        self.repository.write_tree(document)
        self._replace_pending_branch(TaxonomyPendingBranch(
            tree=parent.tree,
            node_id=parent.node_id,
            item_ids=[item.item_id for item in items],
            stage=stage,
            design=design,
            assignments=assignments,
            review_item_ids=[item.item_id for item in review_items],
            history=history,
        ))
        self._checkpoint(document, "audit_pending", {
            "tree": parent.tree.value,
            "parent_id": parent.node_id,
            "item_count": len(items),
        })

    def _set_pending_classification(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        design: TaxonomySplitDesign,
        assignments: dict[str, str] | None = None,
    ) -> None:
        """Persist a proposed partition before its batches begin executing."""
        self.repository.write_tree(document)
        self._replace_pending_branch(TaxonomyPendingBranch(
            tree=parent.tree,
            node_id=parent.node_id,
            item_ids=[item.item_id for item in items],
            stage="classification",
            design=design,
            assignments=dict(assignments or {}),
        ))

    def _persist_classification_assignments(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        design: TaxonomySplitDesign,
        assignments: dict[str, str],
    ) -> None:
        """Advance one durable classification checkpoint after a successful batch."""
        valid_ids = {item.item_id for item in items}
        self._set_pending_classification(
            document,
            parent,
            items,
            design,
            {item_id: label for item_id, label in assignments.items() if item_id in valid_ids},
        )
        self._checkpoint(document, "classification_checkpoint", {
            "tree": parent.tree.value,
            "node_id": parent.node_id,
            "completed_items": len(assignments),
            "item_count": len(items),
        })

    def _commit_child_branches(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        grouped: dict[str, list[_TreeItem]],
    ) -> None:
        retained = [
            branch for branch in self._build_state.pending_branches
            if (branch.tree, branch.node_id) != (parent.tree, parent.node_id)
        ]
        retained.extend(
            TaxonomyPendingBranch(
                tree=parent.tree,
                node_id=node_id,
                item_ids=[item.item_id for item in items],
            )
            for node_id, items in grouped.items()
            if items
        )
        self.repository.write_tree(document)
        self._build_state = TaxonomyBuildState(
            pending_branches=retained,
            reconciliation=self._build_state.reconciliation,
        )
        self.repository.write_build_state(self._build_state)
        self._checkpoint(document, "layer_committed", {
            "tree": parent.tree.value,
            "parent_id": parent.node_id,
            "depth": self._node_depth(document, parent),
            "node_count": len(document.nodes),
        })

    def _resume_pending_branches(self, document: TaxonomyTreeDocument, items: list[_TreeItem]) -> None:
        by_id = {item.item_id: item for item in items}
        while branches := self._pending_branches(document.tree):
            branch = min(branches, key=lambda item: self._node_depth(document, self._node_by_id(document, item.node_id)))
            parent = self._node_by_id(document, branch.node_id)
            completed_item_ids = {
                self._side_key(str(node.paper_id), str(node.contribution_id), document.tree)
                for node in document.nodes
                if node.node_kind == TaxonomyNodeKind.PAPER_LEAF
            }
            remaining_item_ids = [item_id for item_id in branch.item_ids if item_id not in completed_item_ids]
            missing = sorted(set(remaining_item_ids) - set(by_id))
            if missing:
                raise ValueError(f"taxonomy resume state is missing {len(missing)} contribution records for {branch.node_id}")
            if not remaining_item_ids:
                self._complete_pending_branch(document, parent)
                continue
            branch_items = [by_id[item_id] for item_id in remaining_item_ids]
            self._emit_progress("Resuming incomplete taxonomy branch", {
                "tree": parent.tree.value,
                "node_id": parent.node_id,
                "stage": branch.stage,
                "items": len(branch_items),
            })
            if branch.stage == "existing_route_audit":
                self._route_into_existing(document, parent, branch_items, resume_branch=branch)
            else:
                self._build_branch(document, parent, branch_items, self._node_depth(document, parent), resume_branch=branch)

    def _recover_root_classification_from_trace(
        self,
        document: TaxonomyTreeDocument,
        items: list[_TreeItem],
    ) -> TaxonomyPendingBranch | None:
        """Recover validated root-batch assignments left by older interrupted runs.

        Current runs persist every batch before requesting the next one.  This
        guarded recovery upgrades the preceding trace-only state once: it
        accepts a response only when every returned item belongs to the
        current construction set and the recovered split design.
        """
        if self.trace_dir is None or len(document.nodes) != 1 or not items:
            return None
        root = document.nodes[0]
        design_dir = self.trace_dir / document.tree.value / "design"
        classify_dir = self.trace_dir / document.tree.value / "classify"
        design_paths = sorted(design_dir.glob(f"{root.node_id}_*.txt"))
        response_paths = sorted(classify_dir.glob(f"{root.node_id}_*.txt"))
        if not design_paths or not response_paths:
            return None
        try:
            design = self.parser.parse_model(design_paths[0].read_text(encoding="utf-8"), TaxonomySplitDesign)
        except Exception:
            return None
        if not design.should_split:
            return None
        category_models = {f"c{index}": category for index, category in enumerate(design.categories, start=1)}
        assignments: dict[str, str] = {}
        seen_response_ids: set[str] = set()
        valid_item_ids = {item.item_id for item in items}
        for path in response_paths:
            try:
                result = self.parser.parse_model(path.read_text(encoding="utf-8"), TaxonomyAssignmentDocument)
            except Exception:
                continue
            returned_ids = {assignment.item_id for assignment in result.assignments}
            # Trace sequence is not a semantic contract: corpus normalization
            # may reorder records before a resumed invocation.  Identity,
            # uniqueness, and the recovered split design are the durable
            # contracts that make a response safe to reuse.
            if (
                not returned_ids
                or len(returned_ids) != len(result.assignments)
                or not returned_ids.issubset(valid_item_ids)
                or returned_ids & seen_response_ids
            ):
                return None
            seen_response_ids.update(returned_ids)
            for assignment in result.assignments:
                if assignment.category_id is None:
                    # A null category is deliberately unresolved.  Preserve
                    # the valid assignments from its batch and let normal
                    # resume logic request only this contribution again.
                    continue
                category = category_models.get(assignment.category_id or "")
                if category is None:
                    return None
                assignments[assignment.item_id] = category.label
        if not assignments:
            return None
        self._set_pending_classification(document, root, items, design, assignments)
        pending = next(
            branch for branch in self._pending_branches(document.tree)
            if branch.node_id == root.node_id and branch.stage == "classification"
        )
        self._diagnostics.append({
            "stage": "classification_trace_recovery",
            "tree": document.tree.value,
            "parent_id": root.node_id,
            "recovered_item_count": len(assignments),
        })
        return pending

    @staticmethod
    def _node_by_id(document: TaxonomyTreeDocument, node_id: str) -> TaxonomyNode:
        node = next((item for item in document.nodes if item.node_id == node_id), None)
        if node is None:
            raise ValueError(f"taxonomy resume state references missing node {node_id}")
        return node

    def _route_into_existing(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        *,
        resume_branch: TaxonomyPendingBranch | None = None,
    ) -> None:
        categories = self._semantic_children(document, parent.node_id)
        if not categories:
            # A review queue records unresolved historical placements.  It is
            # never a semantic branch for future contributions.  A parent that
            # currently has only such a queue resumes normal construction from
            # its own semantic context.
            self._build_branch(document, parent, items, depth=self._node_depth(document, parent))
            return
        if len(categories) == 1:
            # A surviving single child carries no partition choice.  Follow
            # that path directly instead of constructing an invalid one-class
            # split contract for the classifier.
            self._route_into_existing(document, categories[0], items)
            self._complete_pending_branch(document, parent)
            return
        if resume_branch is not None and resume_branch.stage == "existing_route_audit":
            if resume_branch.design is None:
                raise ValueError(f"taxonomy route resume lacks a split design for {parent.node_id}")
            design = resume_branch.design
            assignments = dict(resume_branch.assignments)
            unresolved = [item for item in items if item.item_id in set(resume_branch.review_item_ids)]
            active_items = [item for item in items if item.item_id not in set(resume_branch.review_item_ids)]
            self._emit_progress("Reusing completed tree routing; continuing independent audit", {
                "tree": parent.tree.value,
                "node_id": parent.node_id,
                "items": len(active_items),
            })
        else:
            design = TaxonomySplitDesign(
                should_split=True,
                splitting_dimension=parent.splitting_dimension or "existing taxonomy category",
                categories=[
                    {
                        "label": category.label,
                        "definition": category.definition,
                        "inclusion_criteria": category.inclusion_criteria or category.definition,
                        "exclusion_criteria": category.exclusion_criteria,
                    }
                    for category in categories
                ],
            )
            assignments, unresolved = self._classify(items, parent, design)
            active_items = [item for item in items if item.item_id in assignments]
            self._set_pending_audit(
                document,
                parent,
                items,
                design,
                assignments,
                unresolved,
                [],
                stage="existing_route_audit",
            )
        audit = (
            self._audit_layer(parent, design, assignments, active_items)
            if active_items
            else TaxonomyLayerAudit(approved=False, reason="existing categories did not cover any new contribution")
        )
        if audit.action == TaxonomyAuditAction.STOP_SPLIT and parent.parent_id is not None:
            self._attach_terminal_items(document, parent, active_items, audit)
            self._complete_pending_branch(document, parent)
            return
        repair_attempts = 0
        resolution_steps = 0
        maximum_resolution_steps = self.max_revisions + len(categories) + 1
        while active_items and not audit.approved and resolution_steps < maximum_resolution_steps:
            repair_items = [
                item for item in active_items
                if item.item_id in set(audit.item_ids_needing_reassignment)
            ]
            if repair_items and repair_attempts < self.max_revisions:
                repaired, repair_unresolved = self._classify(
                    repair_items,
                    parent,
                    design,
                    repair_context=self._classification_repair_context(design, audit, repair_items),
                )
                assignments.update(repaired)
                unresolved = self._unique_items([*unresolved, *repair_unresolved])
                repair_attempts += 1
            else:
                rejected = self._audit_failure_items(active_items, assignments, design, audit)
                unresolved = self._unique_items([*unresolved, *(rejected or active_items)])
            unresolved_ids = {item.item_id for item in unresolved}
            active_items = [item for item in active_items if item.item_id not in unresolved_ids]
            assignments = {
                item_id: label
                for item_id, label in assignments.items()
                if item_id not in unresolved_ids
            }
            resolution_steps += 1
            if active_items:
                audit = self._audit_layer(parent, design, assignments, active_items)
                if audit.action == TaxonomyAuditAction.STOP_SPLIT and parent.parent_id is not None:
                    self._attach_terminal_items(document, parent, active_items, audit)
                    self._complete_pending_branch(document, parent)
                    return
        if active_items and not audit.approved:
            unresolved = self._unique_items([*unresolved, *active_items])
            assignments = {}
        self._record_final_audit(parent, audit)
        category_by_label = {node.label.casefold(): node for node in categories}
        grouped: dict[str, list[_TreeItem]] = {node.node_id: [] for node in categories}
        for item in items:
            category = category_by_label.get(assignments.get(item.item_id, "").casefold())
            if category:
                grouped[category.node_id].append(item)
            else:
                unresolved.append(item)
        for category in categories:
            selected = grouped[category.node_id]
            if selected:
                descendants = self._children(document, category.node_id)
                if descendants:
                    self._route_into_existing(document, category, selected)
                elif self._all_children(document, category.node_id):
                    for item in selected:
                        self._attach_leaf(document, category, item)
                else:
                    # A checkpoint is written immediately after a layer is
                    # committed, before its child branches are expanded.  On
                    # resume, an empty category is therefore an unfinished
                    # branch, not a completed terminal category.  Re-entering
                    # the normal branch constructor preserves the intended
                    # depth and avoids flattening a partially built tree.
                    self._build_branch(
                        document,
                        category,
                        selected,
                        depth=self._node_depth(document, category),
                    )
        if unresolved:
            self._attach_review_items(
                document,
                parent,
                self._unique_items(unresolved),
                "incremental_route",
                ValueError("existing categories did not cover the contribution"),
            )
        if unresolved:
            self._diagnostics.append({
                "stage": "incremental_route",
                "tree": parent.tree.value,
                "parent_id": parent.node_id,
                "review_leaf_count": len(self._unique_items(unresolved)),
            })
        self._complete_pending_branch(document, parent)

    def _attach_terminal_items(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        audit: TaxonomyLayerAudit,
    ) -> None:
        """Attach only independently validated terminal placements."""
        accepted_items, review_items, result = self._resolve_terminal_placement(parent, items, audit)
        self._record_final_audit(parent, result)
        for item in accepted_items:
            self._attach_leaf(document, parent, item)
        if review_items:
            self._attach_review_items(
                document,
                parent,
                review_items,
                "taxonomy_terminal_placement_review",
                ValueError(result.reason),
            )
        self._diagnostics.append({
            "stage": "taxonomy_split_terminated",
            "tree": parent.tree.value,
            "parent_id": parent.node_id,
            "retained_leaf_count": len(accepted_items),
            "review_leaf_count": len(review_items),
            "reason": result.reason,
        })

    def _build_branch(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        depth: int,
        *,
        resume_branch: TaxonomyPendingBranch | None = None,
    ) -> None:
        """Construct one taxonomy layer through coverage, then validation.

        This follows the ATLAS construction order.  Category design and
        classification first establish coverage; semantic validation then
        checks the covered partition.  Keeping those phases separate prevents
        one sampled misassignment from repeatedly redesigning an otherwise
        valid layer.
        """
        if resume_branch is not None and resume_branch.stage == "audit":
            if resume_branch.design is None:
                raise ValueError(f"taxonomy resume audit lacks a split design for {parent.node_id}")
            design = resume_branch.design
            assignments = dict(resume_branch.assignments)
            review_ids = set(resume_branch.review_item_ids)
            review_items = [item for item in items if item.item_id in review_ids]
            active_items = [item for item in items if item.item_id not in review_ids]
            assignments = {
                item_id: label for item_id, label in assignments.items()
                if item_id in {item.item_id for item in active_items}
            }
            history = list(resume_branch.history)
            coverage_revisions = sum(1 for item in history if item.get("phase") == "coverage")
            self._emit_progress("Reusing completed taxonomy design and assignments; continuing independent audit", {
                "tree": parent.tree.value,
                "node_id": parent.node_id,
                "items": len(active_items),
            })
        elif len(items) < self.min_split_items or depth >= self.max_depth:
            for item in items:
                self._attach_leaf(document, parent, item)
            self._complete_pending_branch(document, parent)
            return
        else:
            if resume_branch is not None and resume_branch.stage == "classification":
                if resume_branch.design is None:
                    raise ValueError(f"taxonomy resume classification lacks a split design for {parent.node_id}")
                design = resume_branch.design
                assignments = dict(resume_branch.assignments)
                history = list(resume_branch.history)
                coverage_revisions = sum(1 for item in history if item.get("phase") == "coverage")
                self._emit_progress("Reusing completed taxonomy batches; continuing remaining assignments", {
                    "tree": parent.tree.value,
                    "node_id": parent.node_id,
                    "items": len(items),
                    "completed_items": len(assignments),
                })
            else:
                try:
                    design = self._design_split(parent, items)
                except TaxonomyClassificationUnavailable:
                    raise
                except Exception as exc:
                    self._attach_review_items(document, parent, items, "split_design", exc)
                    self._complete_pending_branch(document, parent)
                    return
                if not design.should_split:
                    for item in items:
                        self._attach_leaf(document, parent, item)
                    self._complete_pending_branch(document, parent)
                    return
                assignments = {}
                history = []
                coverage_revisions = 0
                self._set_pending_classification(document, parent, items, design, assignments)
            assignments, unresolved = self._classify(
                items,
                parent,
                design,
                existing_assignments=assignments,
                checkpoint_callback=lambda completed: self._persist_classification_assignments(
                    document,
                    parent,
                    items,
                    design,
                    completed,
                ),
            )
            self._emit_progress("Taxonomy coverage check completed", {
                "tree": parent.tree.value,
                "node_id": parent.node_id,
                "items": len(items),
                "unresolved": len(unresolved),
            })
            while unresolved and coverage_revisions < self.max_revisions:
                failed_items = self._unique_items(unresolved)
                try:
                    revised = self._design_split(
                        parent,
                        items,
                        previous=design,
                        failed=failed_items,
                        history=history,
                        audit=None,
                        required_strategy=self._coverage_revision_strategy(len(failed_items), len(items)),
                    )
                except TaxonomyClassificationUnavailable:
                    raise
                except Exception as exc:
                    self._diagnostics.append({
                        "stage": "split_revision",
                        "tree": parent.tree.value,
                        "parent_id": parent.node_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    break
                if not revised.should_split:
                    break
                if revised.revision_strategy == TaxonomyRevisionStrategy.INITIAL:
                    revised = revised.model_copy(update={"revision_strategy": TaxonomyRevisionStrategy.CHANGE_DIMENSION})
                prior_design = design
                design = revised
                history.append({
                    "phase": "coverage",
                    "strategy": revised.revision_strategy.value,
                    "previous_dimension": prior_design.splitting_dimension,
                    "new_dimension": revised.splitting_dimension,
                    "failed_count": len(failed_items),
                })
                assignments, unresolved = self._reclassify_after_revision(
                    items,
                    parent,
                    prior_design,
                    design,
                    assignments,
                    failed_items,
                )
                coverage_revisions += 1

            self._emit_progress("Taxonomy coverage repair completed", {
                "tree": parent.tree.value,
                "node_id": parent.node_id,
                "items": len(items),
                "unresolved": len(unresolved),
                "revision_count": coverage_revisions,
            })

            unresolved = self._unique_items([
                *unresolved,
                *(item for item in items if item.item_id not in assignments),
            ])
            review_items = self._unique_items(unresolved)
            review_ids = {item.item_id for item in review_items}
            active_items = [item for item in items if item.item_id not in review_ids]
            assignments = {
                item_id: label for item_id, label in assignments.items() if item_id not in review_ids
            }

        self._set_pending_audit(document, parent, items, design, assignments, review_items, history)

        audit = self._validated_partition(
            parent,
            active_items,
            design,
            assignments,
            history,
        )
        self._emit_progress("Taxonomy-level semantic validation completed", {
            "tree": parent.tree.value,
            "node_id": parent.node_id,
            "approved": audit.result.approved,
            "review_items": len(audit.review_items),
            "revision_count": audit.revision_count,
        })
        design = audit.design
        assignments = audit.assignments
        review_items = self._unique_items([*review_items, *audit.review_items])
        review_ids = {item.item_id for item in review_items}
        active_items = [item for item in active_items if item.item_id not in review_ids]
        assignments = {
            item_id: label for item_id, label in assignments.items() if item_id not in review_ids
        }
        if review_items:
            self._attach_review_items(
                document,
                parent,
                review_items,
                "taxonomy_semantic_review",
                ValueError("a bounded taxonomy validation could not establish a supported placement"),
            )
        self._record_final_audit(parent, audit.result)
        if audit.stop_split:
            for item in active_items:
                self._attach_leaf(document, parent, item)
            self._diagnostics.append({
                "stage": "taxonomy_split_terminated",
                "tree": parent.tree.value,
                "parent_id": parent.node_id,
                "retained_leaf_count": len(active_items),
                "reason": audit.termination_reason,
            })
            self._complete_pending_branch(document, parent)
            self._checkpoint(document, "layer_committed", {
                "tree": parent.tree.value,
                "parent_id": parent.node_id,
                "depth": depth,
                "node_count": len(document.nodes),
            })
            return
        active_labels = {label.casefold() for label in assignments.values()}
        categories = self._create_categories(document, parent, design, active_labels)
        if not categories:
            if active_items:
                self._attach_review_items(
                    document,
                    parent,
                    active_items,
                    "empty_category_split",
                    ValueError("the split retained no populated semantic category"),
                )
            self._complete_pending_branch(document, parent)
            return
        category_by_label = {category.label.casefold(): category for category in categories}
        grouped: dict[str, list[_TreeItem]] = {category.node_id: [] for category in categories}
        for item in active_items:
            label = assignments.get(item.item_id, "").casefold()
            category = category_by_label.get(label)
            if category:
                grouped[category.node_id].append(item)
        self._commit_child_branches(document, parent, grouped)
        for category in categories:
            selected = grouped[category.node_id]
            if selected:
                self._build_branch(document, category, selected, depth + 1)
                self._checkpoint(document, "branch_completed", {
                    "tree": parent.tree.value,
                    "parent_id": category.node_id,
                    "depth": depth + 1,
                    "node_count": len(document.nodes),
                })
        self._diagnostics.append({
            "stage": "taxonomy_layer",
            "tree": parent.tree.value,
            "parent_id": parent.node_id,
            "depth": depth,
            "items": len(items),
            "children": len(categories),
            "unresolved": len(review_items),
            "coverage_revision_count": coverage_revisions,
            "validation_revision_count": audit.revision_count,
            "unresolved_fraction": round(len(review_items) / len(items), 4),
        })

    def _design_split(
        self,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        *,
        previous: TaxonomySplitDesign | None = None,
        failed: list[_TreeItem] | None = None,
        history: list[dict[str, object]] | None = None,
        audit: TaxonomyLayerAudit | None = None,
        required_strategy: TaxonomyRevisionStrategy | None = None,
    ) -> TaxonomySplitDesign:
        path = self._path_context(parent)
        sample = self._sample_items(items)
        revision_mode = previous is not None
        dimension_hints = self._dimension_hints(parent.tree, parent.semantic_rank)
        category_count_range = "3 to 6" if parent.semantic_rank == 0 else "2 to 5"
        prompt = """You design one level of a reusable scientific-paper taxonomy as the Designer Agent.
The tree organizes extracted research contributions. Infer one stable splitting dimension from the representative samples, their parent path, and the supplied dimension hints. The hints are candidate directions, not a required answer. Define every sibling category through that one semantic property. The parent path establishes the meaning already captured above this layer; select a narrower property that adds information beyond it.
Each category must have one distinct positive boundary. Keep research task, target artifact, operating setting, technical approach, and evaluation setting as separate semantic properties. Before returning, test whether the category labels would remain distinct after removing modifiers from a different semantic property; if they would not, redesign the dimension. A paper title, model name, metric, dataset, implementation detail, or result granularity is never a category dimension.
Create the requested number of mutually exclusive categories. Each category requires a concise definition plus positive and negative boundaries. The categories must cover the supplied representative sample. Set should_split false only when the required layer would be artificial.
Return exactly one JSON document with this schema:
{"should_split":true,"splitting_dimension":"...","rationale":"...","revision_strategy":"initial|add_category|modify_definition|change_dimension","categories":[{"label":"...","definition":"...","inclusion_criteria":"...","exclusion_criteria":"..."}]}
For an initial design use revision_strategy initial. For a revision, use the supplied semantic_audit finding and classification failures as binding evidence. Select add_category when a localized semantic gap exists, modify_definition when boundaries are ambiguous, and change_dimension when the current dimension itself is unsuitable. When required_revision_strategy is supplied, obey it and return the complete replacement category list for that action."""
        payload = {
            "tree": parent.tree.value,
            "dimension_hints": dimension_hints,
            "category_count_range": category_count_range,
            "path_context": path,
            "items": [self._tree_side_payload(item) for item in sample],
            "previous_design": previous.model_dump(mode="json") if previous else None,
            "classification_failures": [self._tree_side_payload(item) for item in self._sample_items(failed or [], 16)],
            "semantic_audit": audit.model_dump(mode="json") if audit else None,
            "required_revision_strategy": required_strategy.value if required_strategy else None,
            "failure_rate": round(len(failed or []) / len(items), 4) if items else 0.0,
            "revision_history": history or [],
            "mode": "revision" if revision_mode else "initial_design",
        }
        design = self._design_model_json(parent, items, "design", prompt, payload)
        if revision_mode and required_strategy and design.should_split and design.revision_strategy != required_strategy:
            correction_prompt = (
                f"{prompt}\n\nThe revision strategy must be {required_strategy.value}. "
                "Return a complete replacement design that uses exactly that strategy."
            )
            design = self._design_model_json(
                parent,
                items,
                "design_revision_correction",
                correction_prompt,
                payload,
            )
            if design.should_split and design.revision_strategy != required_strategy:
                self._diagnostics.append({
                    "stage": "revision_strategy_deviation",
                    "tree": parent.tree.value,
                    "parent_id": parent.node_id,
                    "required_strategy": required_strategy.value,
                    "returned_strategy": design.revision_strategy.value,
                })
        if parent.semantic_rank == 0 and len(items) >= self.min_split_items and not design.should_split:
            correction_prompt = f"{prompt}\n\nThe root contains a substantial corpus and must establish an initial semantic partition. Return should_split true with {category_count_range} durable categories."
            correction_payload = {**payload, "root_partition_required": True}
            design = self._design_model_json(
                parent,
                items,
                "design_root_correction",
                correction_prompt,
                correction_payload,
            )
        return design

    def _design_model_json(
        self,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        stage: str,
        prompt: str,
        payload: dict[str, object],
    ) -> TaxonomySplitDesign:
        """Translate a design-model transport failure into resumable taxonomy state."""
        try:
            return self._model_json(
                stage,
                parent.tree,
                parent.node_id,
                prompt,
                payload,
                TaxonomySplitDesign,
            )
        except Exception as exc:
            if self._is_unavailable_model_error(exc):
                raise TaxonomyClassificationUnavailable(
                    parent=parent,
                    item_count=len(items),
                    cause=exc,
                ) from exc
            raise

    def _classify(
        self,
        items: list[_TreeItem],
        parent: TaxonomyNode,
        design: TaxonomySplitDesign,
        *,
        repair_context: dict[str, object] | None = None,
        existing_assignments: dict[str, str] | None = None,
        checkpoint_callback: Callable[[dict[str, str]], None] | None = None,
    ) -> tuple[dict[str, str], list[_TreeItem]]:
        assignments: dict[str, str] = dict(existing_assignments or {})
        category_models = {f"c{index}": category for index, category in enumerate(design.categories, start=1)}
        category_ids = {category_id: category.label for category_id, category in category_models.items()}
        allowed = {category.label.casefold() for category in design.categories}
        for offset in range(0, len(items), self.batch_size):
            batch = items[offset : offset + self.batch_size]
            batch_index = (offset // self.batch_size) + 1
            total_batches = (len(items) + self.batch_size - 1) // self.batch_size
            batch_ids = {item.item_id for item in batch}
            if batch_ids.issubset(assignments):
                self._emit_progress("Reusing completed taxonomy batch", {
                    "tree": parent.tree.value,
                    "node_id": parent.node_id,
                    "batch_index": batch_index,
                    "total_batches": total_batches,
                    "processed_items": offset,
                    "items": len(items),
                })
                continue
            pending_batch = [item for item in batch if item.item_id not in assignments]
            self._emit_progress("Taxonomy batch started", {
                "tree": parent.tree.value,
                "node_id": parent.node_id,
                "batch_index": batch_index,
                "total_batches": total_batches,
                "processed_items": offset,
                "pending_items": len(pending_batch),
                "items": len(items),
            })
            prompt = """Classify each research contribution into exactly one supplied taxonomy category.
Use the contribution definition, summary, and evidence_quotes as the only semantic evidence. A category assignment requires positive support for the required splitting dimension; do not infer target scope, operating setting, or technical mechanism from a title, venue, or unstated background knowledge. When revision_context is present, treat its prior independent audit as binding corrective evidence: reconsider the listed previously failed items from first principles under the current categories and do not repeat a conflict described by the audit. Return an exact category_id from the supplied list, or null only when every category boundary fails. Return only JSON:
{"assignments":[{"item_id":"...","category_id":"c1|c2|...|null","confidence":0.0}]}
Return item_id, category_id, confidence, and rationale for every assignment. The rationale must state the category boundary used in one concise sentence. Do not include analysis, prose outside JSON, Markdown, or a second JSON document."""
            payload = {
                "tree": parent.tree.value,
                "path_context": self._path_context(parent),
                "required_splitting_dimension": design.splitting_dimension,
                "categories": [
                    {"category_id": category_id, **category.model_dump(mode="json")}
                    for category_id, category in category_models.items()
                ],
                "items": [self._tree_side_payload(item) for item in pending_batch],
                "revision_context": repair_context,
            }
            try:
                result = self._model_json(
                    "classify",
                    parent.tree,
                    parent.node_id,
                    prompt,
                    payload,
                    TaxonomyAssignmentDocument,
                    max_tokens=2400,
                )
            except Exception as exc:
                self._diagnostics.append({
                    "stage": "classification_batch",
                    "tree": parent.tree.value,
                    "parent_id": parent.node_id,
                    "item_count": len(pending_batch),
                    "error": f"{type(exc).__name__}: {exc}",
                })
                self._emit_progress("Taxonomy batch request failed", {
                    "tree": parent.tree.value,
                    "node_id": parent.node_id,
                    "batch_index": batch_index,
                    "total_batches": total_batches,
                    "error_type": type(exc).__name__,
                })
                if self._is_unavailable_model_error(exc):
                    raise TaxonomyClassificationUnavailable(
                        parent=parent,
                        item_count=len(pending_batch),
                        cause=exc,
                    ) from exc
                completed_item_ids = self._retry_single_items(
                    items=pending_batch,
                    parent=parent,
                    design=design,
                    category_ids=category_ids,
                    assignments=assignments,
                )
                if not completed_item_ids:
                    raise TaxonomyClassificationUnavailable(
                        parent=parent,
                        item_count=len(pending_batch),
                        cause=exc,
                    ) from exc
                if checkpoint_callback:
                    checkpoint_callback(assignments)
                continue
            permitted_ids = {item.item_id for item in pending_batch}
            for assignment in result.assignments:
                label = category_ids.get(assignment.category_id or "")
                if label is None and assignment.category_label and assignment.category_label.casefold() in allowed:
                    label = assignment.category_label
                if assignment.item_id in permitted_ids and label:
                    assignments[assignment.item_id] = label
                if assignment.item_id in permitted_ids:
                    self._diagnostics.append({
                        "stage": "classification_signal",
                        "tree": parent.tree.value,
                        "parent_id": parent.node_id,
                        "item_id": assignment.item_id,
                        "category_id": assignment.category_id,
                        "confidence": assignment.confidence,
                        "rationale": assignment.rationale,
                    })
            if checkpoint_callback:
                checkpoint_callback(assignments)
        unresolved = [item for item in items if item.item_id not in assignments]
        return assignments, unresolved

    def _reclassify_after_revision(
        self,
        items: list[_TreeItem],
        parent: TaxonomyNode,
        prior_design: TaxonomySplitDesign,
        revised_design: TaxonomySplitDesign,
        assignments: dict[str, str],
        failed_items: list[_TreeItem],
        *,
        audit: TaxonomyLayerAudit | None = None,
    ) -> tuple[dict[str, str], list[_TreeItem]]:
        """Apply the least-disruptive valid reclassification after a revision.

        A changed dimension invalidates every placement at this layer.  A
        category addition or boundary edit keeps placements whose labels still
        exist and reconsiders only failed or displaced leaves.
        """
        if revised_design.revision_strategy == TaxonomyRevisionStrategy.CHANGE_DIMENSION:
            retained: dict[str, str] = {}
            targets = items
        else:
            allowed_labels = {category.label.casefold() for category in revised_design.categories}
            retained = {
                item_id: label
                for item_id, label in assignments.items()
                if label.casefold() in allowed_labels
            }
            targets = self._unique_items([
                *failed_items,
                *(item for item in items if item.item_id not in retained),
            ])
        repair_context = (
            self._classification_repair_context(prior_design, audit, targets)
            if audit is not None
            else None
        )
        repaired, retry_unresolved = self._classify(
            targets,
            parent,
            revised_design,
            repair_context=repair_context,
        )
        updated = {**retained, **repaired}
        unresolved = self._unique_items([
            *retry_unresolved,
            *(item for item in items if item.item_id not in updated),
        ])
        return updated, unresolved

    def _validated_partition(
        self,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        design: TaxonomySplitDesign,
        assignments: dict[str, str],
        history: list[dict[str, object]],
    ) -> _PartitionValidation:
        """Validate a covered layer and localize only residual failures.

        Validation runs after coverage.  Exact leaf findings have priority,
        because they are assignment errors under a still-valid partition.
        Structural findings trigger a bounded designer revision.  A terminal
        localization queue retains paper coverage and makes any unresolved
        semantic evidence explicit in the build report.
        """
        active_items = list(items)
        current_design = design
        current_assignments = dict(assignments)
        review_items: list[_TreeItem] = []
        if not active_items:
            return _PartitionValidation(
                design=current_design,
                assignments=current_assignments,
                review_items=review_items,
                result=TaxonomyLayerAudit(
                    approved=False,
                    reason="no covered contributions remained for semantic validation",
                ),
                revision_count=0,
            )

        audit = self._audit_layer(parent, current_design, current_assignments, active_items)
        revision_count = 0
        local_repair_states: set[tuple[tuple[str, str], ...]] = set()
        local_repair_limit = max(1, len(active_items) * max(1, len(current_design.categories)))
        local_repair_count = 0
        if audit.action == TaxonomyAuditAction.STOP_SPLIT and parent.parent_id is not None:
            return self._terminal_validation(
                parent,
                current_design,
                active_items,
                review_items,
                audit,
                revision_count,
                "the independent audit found no evidence-supported child dimension",
            )
        while not audit.approved and active_items:
            if audit.action == TaxonomyAuditAction.STOP_SPLIT and parent.parent_id is not None:
                return self._terminal_validation(
                    parent,
                    current_design,
                    active_items,
                    review_items,
                    audit,
                    revision_count,
                    "the independent audit found no evidence-supported child dimension",
                )
            exact_ids = set(audit.item_ids_needing_reassignment)
            exact_items = [item for item in active_items if item.item_id in exact_ids]
            prior_design = current_design
            if exact_items:
                state = tuple(sorted((item.item_id, current_assignments.get(item.item_id, "")) for item in exact_items))
                if state in local_repair_states or local_repair_count >= local_repair_limit:
                    break
                local_repair_states.add(state)
                current_assignments, newly_unresolved, changed = self._repair_exact_assignments(
                    exact_items,
                    parent,
                    current_design,
                    current_assignments,
                    audit,
                )
                local_repair_count += 1
                if not changed and not newly_unresolved:
                    break
            else:
                if revision_count >= self.max_revisions:
                    break
                failed_items = self._audit_failure_items(
                    active_items,
                    current_assignments,
                    current_design,
                    audit,
                )
                if not failed_items:
                    failed_items = list(active_items)
                try:
                    required_strategy = self._audit_revision_strategy(
                        audit,
                        failed_count=len(failed_items),
                        total_count=len(active_items),
                    )
                    revised = self._design_split(
                        parent,
                        active_items,
                        previous=current_design,
                        failed=failed_items,
                        history=history,
                        audit=audit,
                        required_strategy=required_strategy,
                    )
                except TaxonomyClassificationUnavailable:
                    raise
                except Exception as exc:
                    self._diagnostics.append({
                        "stage": "semantic_revision",
                        "tree": parent.tree.value,
                        "parent_id": parent.node_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    break
                if not revised.should_split:
                    self._diagnostics.append({
                        "stage": "semantic_revision",
                        "tree": parent.tree.value,
                        "parent_id": parent.node_id,
                        "error": "designer withdrew an already covered split",
                    })
                    break
                if revised.revision_strategy == TaxonomyRevisionStrategy.INITIAL:
                    revised = revised.model_copy(update={"revision_strategy": TaxonomyRevisionStrategy.CHANGE_DIMENSION})
                current_design = revised
                history.append({
                    "phase": "validation",
                    "strategy": revised.revision_strategy.value,
                    "previous_dimension": prior_design.splitting_dimension,
                    "new_dimension": revised.splitting_dimension,
                    "failed_count": len(failed_items),
                })
                current_assignments, newly_unresolved = self._reclassify_after_revision(
                    active_items,
                    parent,
                    prior_design,
                    current_design,
                    current_assignments,
                    failed_items,
                    audit=audit,
                )
                revision_count += 1

            if newly_unresolved:
                review_items = self._unique_items([*review_items, *newly_unresolved])
                deferred_ids = {item.item_id for item in review_items}
                active_items = [item for item in active_items if item.item_id not in deferred_ids]
                current_assignments = {
                    item_id: label
                    for item_id, label in current_assignments.items()
                    if item_id not in deferred_ids
                }
            if active_items:
                audit = self._audit_layer(parent, current_design, current_assignments, active_items)

        if active_items and not audit.approved:
            recovered = self._try_dimension_recovery(
                parent,
                active_items,
                current_design,
                current_assignments,
                audit,
                history,
            )
            if recovered is not None:
                current_design, current_assignments, audit = recovered

        if active_items and not audit.approved and parent.parent_id is not None:
            return self._terminal_validation(
                parent,
                current_design,
                active_items,
                review_items,
                audit,
                revision_count,
                "bounded repair could not validate an evidence-supported child partition",
            )

        if active_items and not audit.approved and parent.parent_id is None:
            for _ in range(len(current_design.categories)):
                exact_failures = self._audit_failure_items(
                    active_items,
                    current_assignments,
                    current_design,
                    audit,
                )
                if not exact_failures or len(exact_failures) >= len(active_items):
                    break
                review_items = self._unique_items([*review_items, *exact_failures])
                deferred_ids = {item.item_id for item in review_items}
                active_items = [item for item in active_items if item.item_id not in deferred_ids]
                current_assignments = {
                    item_id: label
                    for item_id, label in current_assignments.items()
                    if item_id not in deferred_ids
                }
                if not active_items:
                    break
                audit = self._audit_layer(parent, current_design, current_assignments, active_items)
                if audit.approved:
                    break

        if active_items and not audit.approved:
            review_items = self._unique_items([*review_items, *active_items])
            current_assignments = {}
            active_items = []
        return _PartitionValidation(
            design=current_design,
            assignments=current_assignments,
            review_items=review_items,
            result=audit,
            revision_count=revision_count,
        )

    def _repair_exact_assignments(
        self,
        items: list[_TreeItem],
        parent: TaxonomyNode,
        design: TaxonomySplitDesign,
        assignments: dict[str, str],
        audit: TaxonomyLayerAudit,
    ) -> tuple[dict[str, str], list[_TreeItem], bool]:
        """Apply an auditor-directed correction, with classifier recovery for legacy output."""
        category_labels = {f"c{index}": category.label for index, category in enumerate(design.categories, start=1)}
        item_ids = {item.item_id for item in items}
        targets = {
            item.item_id: category_labels[item.category_id]
            for item in audit.item_reassignments
            if item.item_id in item_ids and item.category_id in category_labels
        }
        updated = dict(assignments)
        if len(targets) == len(items):
            changed = any(updated.get(item_id) != label for item_id, label in targets.items())
            updated.update(targets)
            self._diagnostics.append({
                "stage": "taxonomy_audited_reassignment",
                "tree": parent.tree.value,
                "parent_id": parent.node_id,
                "item_count": len(targets),
                "changed": changed,
            })
            return updated, [], changed
        repaired, unresolved = self._classify(
            items,
            parent,
            design,
            repair_context=self._classification_repair_context(design, audit, items),
        )
        changed = any(updated.get(item_id) != label for item_id, label in repaired.items())
        updated.update(repaired)
        return updated, self._unique_items(unresolved), changed

    def _terminal_validation(
        self,
        parent: TaxonomyNode,
        design: TaxonomySplitDesign,
        items: list[_TreeItem],
        review_items: list[_TreeItem],
        audit: TaxonomyLayerAudit,
        revision_count: int,
        reason: str,
    ) -> _PartitionValidation:
        """Stop child splitting only after independently validating parent placement."""
        accepted_items, terminal_review_items, result = self._resolve_terminal_placement(parent, items, audit)
        return _PartitionValidation(
            design=design,
            assignments={},
            review_items=self._unique_items([*review_items, *terminal_review_items]),
            result=result,
            revision_count=revision_count,
            stop_split=True,
            termination_reason=f"{reason}; original audit: {audit.reason}; retained_items={len(accepted_items)}",
        )

    def _resolve_terminal_placement(
        self,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        source_audit: TaxonomyLayerAudit,
    ) -> tuple[list[_TreeItem], list[_TreeItem], TaxonomyLayerAudit]:
        """Verify parent-level fit before replacing a rejected child partition with leaves."""
        verification = self._audit_terminal_placement(parent, items, source_audit)
        reviewed_ids = set(verification.item_ids_needing_review)
        if verification.approved:
            return items, [], TaxonomyLayerAudit(
                approved=True,
                action=TaxonomyAuditAction.APPROVE,
                reason=f"terminal parent placement approved: {verification.reason}",
            )
        review_items = [item for item in items if item.item_id in reviewed_ids]
        if not review_items:
            review_items = list(items)
        review_ids = {item.item_id for item in review_items}
        return (
            [item for item in items if item.item_id not in review_ids],
            review_items,
            TaxonomyLayerAudit(
                approved=False,
                action=TaxonomyAuditAction.REVISE_DIMENSION,
                reason=f"terminal parent placement requires review: {verification.reason}",
            ),
        )

    def _audit_terminal_placement(
        self,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        source_audit: TaxonomyLayerAudit,
    ) -> TaxonomyTerminalPlacementAudit:
        """Audit the parent assignment separately from the decision to stop child splitting."""
        sample = self._sample_items(items)
        prompt = """You independently validate terminal placement in a scientific-paper taxonomy.
An earlier child-partition audit concluded that a narrower common dimension may be unsupported. Decide whether every supplied contribution-side record has direct positive evidence for remaining under the current parent category and its semantic path. This is a parent-placement decision only; do not propose a child partition.

Return only JSON:
{\"approved\":true,\"item_ids_needing_review\":[\"problem:paper:primary\"],\"reason\":\"brief evidence-grounded finding\"}

Set approved to true only when every supplied item fits the current parent category. Set approved to false and list every supplied item_id lacking direct positive support. The list must remain empty when approved is true. Use only supplied item_ids."""
        payload = {
            "tree": parent.tree.value,
            "parent_category": {
                "node_id": parent.node_id,
                "label": parent.label,
                "definition": parent.definition,
                "inclusion_criteria": parent.inclusion_criteria,
                "path_context": self._path_context(parent),
            },
            "sampled_items": [self._tree_side_payload(item) for item in sample],
            "source_child_audit": {
                "action": source_audit.action.value if source_audit.action else None,
                "reason": source_audit.reason,
            },
        }
        try:
            result = self._model_json(
                "terminal_audit",
                parent.tree,
                parent.node_id,
                prompt,
                payload,
                TaxonomyTerminalPlacementAudit,
                max_tokens=3000,
            )
        except Exception as exc:
            self._diagnostics.append({
                "stage": "taxonomy_terminal_placement_audit",
                "tree": parent.tree.value,
                "parent_id": parent.node_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
            raise TaxonomyAuditUnavailable(
                f"terminal placement audit at {parent.node_id} did not return a verifiable finding: {type(exc).__name__}: {exc}"
            ) from exc
        supplied_ids = {item.item_id for item in sample}
        review_ids = [item_id for item_id in result.item_ids_needing_review if item_id in supplied_ids]
        if not result.approved and not review_ids:
            review_ids = [item.item_id for item in sample]
        normalized = TaxonomyTerminalPlacementAudit(
            approved=result.approved,
            item_ids_needing_review=review_ids,
            reason=result.reason,
        )
        self._diagnostics.append({
            "stage": "taxonomy_terminal_placement_audit",
            "tree": parent.tree.value,
            "parent_id": parent.node_id,
            "approved": normalized.approved,
            "item_ids_needing_review": normalized.item_ids_needing_review,
            "reason": normalized.reason,
        })
        return normalized

    def _try_dimension_recovery(
        self,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        design: TaxonomySplitDesign,
        assignments: dict[str, str],
        audit: TaxonomyLayerAudit,
        history: list[dict[str, object]],
    ) -> tuple[TaxonomySplitDesign, dict[str, str], TaxonomyLayerAudit] | None:
        """Attempt one full re-design before ending an unsupported child split."""
        failed_items = self._audit_failure_items(items, assignments, design, audit) or list(items)
        try:
            revised = self._design_split(
                parent,
                items,
                previous=design,
                failed=failed_items,
                history=history,
                audit=audit,
                required_strategy=TaxonomyRevisionStrategy.CHANGE_DIMENSION,
            )
        except TaxonomyClassificationUnavailable:
            raise
        except Exception as exc:
            self._diagnostics.append({
                "stage": "semantic_dimension_recovery",
                "tree": parent.tree.value,
                "parent_id": parent.node_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
            return None
        if not revised.should_split:
            return None
        if revised.splitting_dimension.casefold() == design.splitting_dimension.casefold():
            self._diagnostics.append({
                "stage": "semantic_dimension_recovery",
                "tree": parent.tree.value,
                "parent_id": parent.node_id,
                "error": "designer retained the unsupported splitting dimension",
            })
            return None
        repaired, unresolved = self._reclassify_after_revision(
            items,
            parent,
            design,
            revised,
            assignments,
            failed_items,
            audit=audit,
        )
        if unresolved:
            return None
        repaired_audit = self._audit_layer(parent, revised, repaired, items)
        if repaired_audit.approved:
            history.append({
                "phase": "terminal_recovery",
                "strategy": revised.revision_strategy.value,
                "previous_dimension": design.splitting_dimension,
                "new_dimension": revised.splitting_dimension,
                "failed_count": len(failed_items),
            })
            return revised, repaired, repaired_audit
        return None

    @staticmethod
    def _classification_repair_context(
        prior_design: TaxonomySplitDesign,
        audit: TaxonomyLayerAudit,
        failed_items: list[_TreeItem],
    ) -> dict[str, object] | None:
        """Carry an audit finding into the classification step that follows it."""
        if audit.approved:
            return None
        return {
            "previous_splitting_dimension": prior_design.splitting_dimension,
            "previous_categories": [
                {"category_id": f"c{index}", "label": category.label}
                for index, category in enumerate(prior_design.categories, start=1)
            ],
            "semantic_audit_reason": audit.reason,
            "previous_category_ids_needing_revision": audit.category_ids_needing_revision,
            "semantic_audit_action": audit.action.value if audit.action else None,
            "items_requiring_reconsideration": [item.item_id for item in failed_items],
        }

    @staticmethod
    def _coverage_revision_strategy(failed_count: int, total_count: int) -> TaxonomyRevisionStrategy:
        """Choose the smallest ATLAS-style revision supported by coverage evidence."""
        if total_count and failed_count / total_count < 0.5:
            return TaxonomyRevisionStrategy.ADD_CATEGORY
        return TaxonomyRevisionStrategy.CHANGE_DIMENSION

    @classmethod
    def _audit_revision_strategy(
        cls,
        audit: TaxonomyLayerAudit,
        *,
        failed_count: int,
        total_count: int,
    ) -> TaxonomyRevisionStrategy:
        """Translate an independent audit finding into one structural repair."""
        if audit.action == TaxonomyAuditAction.REVISE_CATEGORIES:
            return TaxonomyRevisionStrategy.MODIFY_DEFINITION
        if audit.action in {TaxonomyAuditAction.REVISE_DIMENSION, TaxonomyAuditAction.STOP_SPLIT}:
            return TaxonomyRevisionStrategy.CHANGE_DIMENSION
        return cls._coverage_revision_strategy(failed_count, total_count)

    def _audit_layer(
        self,
        parent: TaxonomyNode,
        design: TaxonomySplitDesign,
        assignments: dict[str, str],
        items: list[_TreeItem],
    ) -> TaxonomyLayerAudit:
        """Validate the semantic coherence of a partition before mutating a tree."""
        category_ids = {f"c{index}": category for index, category in enumerate(design.categories, start=1)}
        grouped = {
            category_id: [item for item in items if assignments.get(item.item_id) == category.label]
            for category_id, category in category_ids.items()
        }
        populated_category_ids = {category_id for category_id, group in grouped.items() if group}
        prompt = """You independently audit one proposed layer of a scientific-paper taxonomy.
The payload contains one side of each paper contribution, never a judgement of the paper as a whole. For a problem tree, judge only the research obstacle, target, constraint, or task stated in each contribution-side record. A paper may introduce a method while its problem side validly belongs to vulnerability detection, localization, repair, evaluation, or another task; the method contribution must not alter the problem-side classification. For a solution tree, judge only the contribution-side technical mechanism. Do not infer a category from a paper title, author, venue, result, or the other side of its contribution pair.
Check the supplied category definitions against the assigned contribution-side samples and the required semantic dimension. Approve only when every populated category uses that exact dimension, follows the parent path, has a distinct positive boundary, and its assigned samples match the category definition. A child category requires positive support for the splitting dimension in the contribution definition, summary, or evidence quotes. Apply this rule consistently to every research area and technical mechanism.
Return only JSON:
{"approved":true,"action":"approve|reassign_items|revise_categories|revise_dimension|stop_split","category_ids_needing_revision":["c1"],"item_ids_needing_reassignment":["problem:paper:c1"],"item_reassignments":[{"item_id":"problem:paper:c1","category_id":"c2","rationale":"direct evidence fits c2"}],"reason":"brief evidence-grounded audit finding"}
Choose exactly one action. Use approve with all lists empty. Use reassign_items only for exact supplied item_ids when direct evidence supports another supplied category; category_ids_needing_revision must be empty, and item_reassignments must give one target category_id for every listed item. Use revise_categories only when a category definition or boundary remains invalid after mentally removing misassigned samples; item_ids_needing_reassignment and item_reassignments must be empty. Use revise_dimension when the full populated partition uses an unsuitable dimension and another evidence-supported dimension may exist; all item and category lists must be empty. Use stop_split when the parent category is valid but the supplied records do not support any narrower common dimension; all item and category lists must be empty. List only category_ids and item_ids supplied in the payload."""
        payload = {
            "tree": parent.tree.value,
            "path_context": self._path_context(parent),
            "required_splitting_dimension": design.splitting_dimension,
            "categories": [
                {"category_id": category_id, **category.model_dump(mode="json")}
                for category_id, category in category_ids.items()
                if category_id in populated_category_ids
            ],
            "assigned_samples": [
                {
                    "category_id": category_id,
                    "items": [self._tree_side_payload(item) for item in self._sample_items(group, 4)],
                    "assigned_item_count": len(group),
                }
                for category_id, group in grouped.items()
                if group
            ],
        }
        try:
            audit = self._model_json(
                "audit",
                parent.tree,
                parent.node_id,
                prompt,
                payload,
                TaxonomyLayerAudit,
                max_tokens=2400,
            )
        except Exception as exc:
            self._record_audit_event({
                "stage": "taxonomy_layer_audit",
                "tree": parent.tree.value,
                "parent_id": parent.node_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
            raise TaxonomyAuditUnavailable(
                f"independent {parent.tree.value} taxonomy audit at {parent.node_id} "
                f"did not return a verifiable JSON finding: {type(exc).__name__}: {exc}"
            ) from exc
        valid_ids = set(category_ids)
        sampled_item_ids = {
            item["item_id"]
            for sample in payload["assigned_samples"]
            for item in sample["items"]
        }
        requested_ids = [
            category_id
            for category_id in audit.category_ids_needing_revision
            if category_id in valid_ids
        ]
        revised_ids = [category_id for category_id in requested_ids if category_id in populated_category_ids]
        reassignment_ids = [
            item_id
            for item_id in audit.item_ids_needing_reassignment
            if item_id in sampled_item_ids
        ]
        reassignment_targets = [
            item
            for item in audit.item_reassignments
            if item.item_id in reassignment_ids and item.category_id in valid_ids
        ]
        if {item.item_id for item in reassignment_targets} != set(reassignment_ids):
            reassignment_targets = []
        approved = audit.approved
        action = audit.action
        ignored_empty_ids = [category_id for category_id in requested_ids if category_id not in populated_category_ids]
        if not approved and action == TaxonomyAuditAction.REASSIGN_ITEMS and not reassignment_ids:
            action = TaxonomyAuditAction.REVISE_DIMENSION
        if not approved and action == TaxonomyAuditAction.REVISE_CATEGORIES and not revised_ids:
            if ignored_empty_ids:
                approved = True
                action = TaxonomyAuditAction.APPROVE
            else:
                action = TaxonomyAuditAction.REVISE_DIMENSION
        if action == TaxonomyAuditAction.REVISE_DIMENSION:
            revised_ids = []
            reassignment_ids = []
            reassignment_targets = []
        if action == TaxonomyAuditAction.STOP_SPLIT:
            revised_ids = []
            reassignment_ids = []
            reassignment_targets = []
        normalized = TaxonomyLayerAudit(
            approved=approved,
            action=action,
            category_ids_needing_revision=revised_ids,
            item_ids_needing_reassignment=reassignment_ids,
            item_reassignments=reassignment_targets,
            reason=audit.reason,
        )
        self._record_audit_event({
            "stage": "taxonomy_layer_audit",
            "tree": parent.tree.value,
            "parent_id": parent.node_id,
            "approved": normalized.approved,
            "action": normalized.action.value if normalized.action else None,
            "category_ids_needing_revision": revised_ids,
            "item_ids_needing_reassignment": reassignment_ids,
            "item_reassignments": [item.model_dump(mode="json") for item in reassignment_targets],
            "ignored_empty_category_ids": ignored_empty_ids,
            "assigned_item_count": len(assignments),
            "reason": normalized.reason,
        })
        return normalized

    def _record_final_audit(self, parent: TaxonomyNode, audit: TaxonomyLayerAudit) -> None:
        self._record_audit_event({
            "stage": "taxonomy_layer_audit_final",
            "tree": parent.tree.value,
            "parent_id": parent.node_id,
            "approved": audit.approved,
            "action": audit.action.value if audit.action else None,
            "category_ids_needing_revision": audit.category_ids_needing_revision,
            "item_ids_needing_reassignment": audit.item_ids_needing_reassignment,
            "reason": audit.reason,
        })

    def _record_audit_event(self, event: dict[str, object]) -> None:
        """Append audit provenance before subsequent branch mutations occur."""
        self._diagnostics.append(event)
        self.repository.append_audit_record(event)

    @staticmethod
    def _audit_failure_items(
        items: list[_TreeItem],
        assignments: dict[str, str],
        design: TaxonomySplitDesign,
        audit: TaxonomyLayerAudit,
    ) -> list[_TreeItem]:
        if audit.approved:
            return []
        if audit.action == TaxonomyAuditAction.STOP_SPLIT:
            return list(items)
        if audit.action == TaxonomyAuditAction.REVISE_DIMENSION:
            return list(items)
        category_labels = {
            f"c{index}": category.label
            for index, category in enumerate(design.categories, start=1)
        }
        failed_labels = {category_labels[category_id] for category_id in audit.category_ids_needing_revision if category_id in category_labels}
        reassignment_ids = set(audit.item_ids_needing_reassignment)
        return [
            item for item in items
            if assignments.get(item.item_id) in failed_labels or item.item_id in reassignment_ids
        ]

    def _retry_single_items(
        self,
        *,
        items: list[_TreeItem],
        parent: TaxonomyNode,
        design: TaxonomySplitDesign,
        category_ids: dict[str, str],
        assignments: dict[str, str],
    ) -> set[str]:
        """Recover a malformed batch without discarding the surrounding taxonomy layer."""
        prompt = """Assign this one research contribution to one supplied category_id.
Use the required semantic dimension and category boundaries. Return only one complete JSON document:
{"assignments":[{"item_id":"...","category_id":"c1|c2|...|null","confidence":0.0}]}"""
        categories = [
            {"category_id": category_id, **category.model_dump(mode="json")}
            for category_id, category in zip(category_ids, design.categories, strict=True)
        ]
        completed_item_ids: set[str] = set()
        for item in items:
            try:
                result = self._model_json(
                    "classify_single",
                    parent.tree,
                    parent.node_id,
                    prompt,
                    {
                        "tree": parent.tree.value,
                        "path_context": self._path_context(parent),
                        "required_splitting_dimension": design.splitting_dimension,
                        "categories": categories,
                        "items": [self._tree_side_payload(item)],
                    },
                    TaxonomyAssignmentDocument,
                    max_tokens=800,
                )
            except Exception as exc:
                self._diagnostics.append({
                    "stage": "classification_single_item",
                    "tree": parent.tree.value,
                    "parent_id": parent.node_id,
                    "item_id": item.item_id,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue
            completed_item_ids.add(item.item_id)
            assignment = next((candidate for candidate in result.assignments if candidate.item_id == item.item_id), None)
            label = category_ids.get(assignment.category_id or "") if assignment else None
            if label:
                assignments[item.item_id] = label
        return completed_item_ids

    @staticmethod
    def _is_unavailable_model_error(exc: Exception) -> bool:
        """Identify failures where a semantic fallback request cannot be trusted."""
        if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
            return True
        return isinstance(exc, APIStatusError) and (
            exc.status_code in {408, 409, 429} or exc.status_code >= 500
        )

    @staticmethod
    def _dimension_hints(tree: TaxonomyTreeKind, semantic_rank: int) -> list[str]:
        """Offer semantic directions while leaving taxonomy design to the LLM."""
        hints = {
            TaxonomyTreeKind.PROBLEM: (
                ["primary research task", "research-object family", "primary contribution role"],
                ["target artifact or environment", "problem constraint", "operating setting"],
            ),
            TaxonomyTreeKind.SOLUTION: (
                ["technical approach family", "solution operating mode", "system architecture family"],
                ["core operating mechanism", "program representation", "analysis or generation strategy"],
            ),
        }
        choices = hints[tree]
        return choices[min(semantic_rank, len(choices) - 1)]

    def _create_categories(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        design: TaxonomySplitDesign,
        active_labels: set[str],
    ) -> list[TaxonomyNode]:
        categories: list[TaxonomyNode] = []
        for index, category in enumerate(design.categories, start=1):
            if category.label.casefold() not in active_labels:
                continue
            node = TaxonomyNode(
                node_id=self._stable_id("category", parent.tree.value, parent.node_id, design.splitting_dimension, str(index), category.label),
                tree=parent.tree,
                node_kind=TaxonomyNodeKind.CATEGORY,
                label=category.label,
                definition=category.definition,
                parent_id=parent.node_id,
                semantic_rank=parent.semantic_rank + 1,
                splitting_dimension=design.splitting_dimension,
                inclusion_criteria=category.inclusion_criteria,
                exclusion_criteria=category.exclusion_criteria,
            )
            document.nodes.append(node)
            categories.append(node)
        return categories

    def _attach_leaf(self, document: TaxonomyTreeDocument, parent: TaxonomyNode, item: _TreeItem) -> None:
        known = next((node for node in document.nodes if node.paper_id == item.paper_id and node.contribution_id == item.contribution.contribution_id), None)
        if known:
            self._leaf_ids[item.item_id] = known.node_id
            return
        evidence = [
            evidence.model_copy(update={
                "paper_id": item.paper_id,
                "title": evidence.title or item.title,
                "year": evidence.year or item.year,
                "venue": evidence.venue or item.venue,
            })
            for evidence in item.draft.evidence
        ]
        leaf = TaxonomyNode(
            node_id=self._stable_id("leaf", item.tree.value, item.paper_id, item.contribution.contribution_id),
            tree=item.tree,
            node_kind=TaxonomyNodeKind.PAPER_LEAF,
            label=item.draft.label,
            definition=item.draft.definition,
            parent_id=parent.node_id,
            semantic_rank=parent.semantic_rank + 1,
            paper_id=item.paper_id,
            contribution_id=item.contribution.contribution_id,
            summary=item.draft.summary,
            evidence=evidence,
        )
        document.nodes.append(leaf)
        self._leaf_ids[item.item_id] = leaf.node_id

    def _write_contribution_edges(self, extractions: list[PaperTaxonomyExtraction]) -> None:
        document = self.repository.edges()
        known = {edge.edge_id for edge in document.edges}
        for extraction in extractions:
            for contribution in extraction.contributions:
                problem_key = self._side_key(extraction.paper_id, contribution.contribution_id, TaxonomyTreeKind.PROBLEM)
                solution_key = self._side_key(extraction.paper_id, contribution.contribution_id, TaxonomyTreeKind.SOLUTION)
                problem_leaf_id = self._leaf_ids.get(problem_key)
                solution_leaf_id = self._leaf_ids.get(solution_key)
                if not problem_leaf_id or not solution_leaf_id:
                    raise ValueError(f"missing taxonomy leaves for {extraction.paper_id}/{contribution.contribution_id}")
                edge_id = self._stable_id("contribution", extraction.paper_id, contribution.contribution_id)
                if edge_id in known:
                    continue
                evidence = [
                    item.model_copy(update={
                        "paper_id": extraction.paper_id,
                        "contribution_id": contribution.contribution_id,
                        "title": item.title or extraction.title,
                        "year": item.year or extraction.year,
                        "venue": item.venue or extraction.venue,
                    })
                    for item in contribution.relation_evidence
                ]
                document.edges.append(ContributionEdge(
                    edge_id=edge_id,
                    paper_id=extraction.paper_id,
                    contribution_id=contribution.contribution_id,
                    problem_leaf_id=problem_leaf_id,
                    solution_leaf_id=solution_leaf_id,
                    relation_type=contribution.relation_type,
                    validation_level=contribution.validation_level,
                    evidence=evidence,
                ))
                known.add(edge_id)
        self.repository.write_edges(document)

    def _model_json(
        self,
        stage,
        tree,
        node_id,
        prompt,
        payload,
        model_type,
        *,
        max_tokens: int = 6000,
        timeout_seconds: float | None = None,
    ):
        self._emit_progress("Model request started", {"tree": tree.value, "stage": stage, "node_id": node_id})
        request_prompt = prompt
        last_error: LLMOutputParseError | None = None
        attempts = 3 if model_type is TaxonomySplitDesign else 2
        for attempt in range(attempts):
            model_client = self._client_for_stage(stage)
            raw = model_client.complete(
                request_prompt,
                json.dumps(payload, ensure_ascii=False),
                timeout_seconds=timeout_seconds,
                max_tokens=max_tokens,
                retries=None,
            )
            if self.trace_dir:
                path = self.trace_dir / tree.value / stage
                path.mkdir(parents=True, exist_ok=True)
                (path / f"{node_id}_{len(list(path.glob('*.txt'))):04d}.txt").write_text(raw, encoding="utf-8")
            try:
                result = self.parser.parse_model(raw, model_type)
            except LLMOutputParseError as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    self._emit_progress("Invalid model output format; retrying", {"tree": tree.value, "stage": stage, "node_id": node_id})
                    category_limit_instruction = ""
                    if model_type is TaxonomySplitDesign and "at most 8 items" in str(exc):
                        category_limit_instruction = (
                            " The replacement taxonomy must contain two to eight categories. "
                            "Consolidate semantically adjacent categories instead of returning a ninth category."
                        )
                    audit_action_instruction = ""
                    if model_type is TaxonomyLayerAudit:
                        audit_action_instruction = (
                            " A rejected audit must choose exactly one action: reassign_items with item IDs only, "
                            "revise_categories with category IDs only, or revise_dimension with both lists empty."
                        )
                    request_prompt = (
                        f"{prompt}\n\nThe previous response was malformed. Return one complete JSON document only. "
                        "Do not include analysis, explanations, Markdown, or repeated JSON."
                        f"{category_limit_instruction}{audit_action_instruction}"
                    )
                    continue
                raise
            self._emit_progress("Model request completed", {"tree": tree.value, "stage": stage, "node_id": node_id})
            return result
        raise last_error or LLMOutputParseError(f"No valid JSON response for {model_type.__name__}")

    def _client_for_stage(self, stage: str) -> LLMClient:
        if stage.startswith("classify"):
            return self.classifier_client
        if stage == "audit" or stage.endswith("_audit") or stage.startswith("alignment"):
            return self.auditor_client
        return self.client

    def _align_tree_levels(self, document: TaxonomyTreeDocument) -> None:
        categories = [
            node for node in document.nodes
            if node.node_kind == TaxonomyNodeKind.CATEGORY and node.parent_id and node.splitting_dimension != "taxonomy review queue"
        ]
        if len(categories) < 2:
            self._aligned_trees.add(document.tree)
            self._diagnostics.append({
                "stage": "level_alignment",
                "tree": document.tree.value,
                "aligned_sample_category_count": 0,
                "derived_category_count": 0,
            })
            return
        prompt = """You align a completed scientific-paper taxonomy after local construction.
Assign every supplied category node a semantic rank based on the granularity of its splitting dimension along its ancestor path. Equivalent conceptual granularity across different branches receives the same rank. Ranks increase from coarse to fine; consecutive dimensions may share a rank when they refine the same conceptual level. Return one assignment for every supplied node_id and no other node_id. Return only JSON:
{\"assignments\":[{\"node_id\":\"...\",\"semantic_rank\":1,\"rationale\":\"...\"}]}"""
        sampled_categories = self._sample_items_for_alignment(categories)
        payload = {
            "tree": document.tree.value,
            "categories": [
                {
                    "node_id": node.node_id,
                    "parent_id": node.parent_id,
                    "label": node.label,
                    "definition": node.definition,
                    "splitting_dimension": node.splitting_dimension,
                    "path_context": self._path_context(node),
                }
                for node in sampled_categories
            ],
        }
        result = self._model_json(
            "alignment",
            document.tree,
            f"{document.tree.value}_alignment",
            prompt,
            payload,
            TaxonomyAlignmentDocument,
            max_tokens=6000,
        )
        requested = {item.node_id: item.semantic_rank for item in result.assignments}
        expected_ids = {node.node_id for node in sampled_categories}
        unexpected = set(requested) - expected_ids
        if unexpected:
            raise ValueError(
                f"level alignment returned unexpected category ids: {len(unexpected)}"
            )
        missing_ids = expected_ids - set(requested)
        if missing_ids:
            missing_categories = [
                item for item in payload["categories"]
                if item["node_id"] in missing_ids
            ]
            completion_prompt = """Complete a partially returned scientific-paper taxonomy level alignment.
Assign a semantic rank to every supplied missing category node. Return only JSON with one assignment for every supplied node_id and no other node_id:
{\"assignments\":[{\"node_id\":\"...\",\"semantic_rank\":1,\"rationale\":\"...\"}]}"""
            completion = self._model_json(
                "alignment_completion",
                document.tree,
                f"{document.tree.value}_alignment",
                completion_prompt,
                {"tree": document.tree.value, "categories": missing_categories},
                TaxonomyAlignmentDocument,
                max_tokens=1600,
            )
            completion_requested = {
                item.node_id: item.semantic_rank
                for item in completion.assignments
            }
            if set(completion_requested) != missing_ids:
                raise ValueError(
                    "level alignment completion requires every missing category exactly once; "
                    f"missing={len(missing_ids - set(completion_requested))}, "
                    f"unexpected={len(set(completion_requested) - missing_ids)}"
                )
            requested.update(completion_requested)
        by_id = {node.node_id: node for node in document.nodes}
        updated = []
        for node in document.nodes:
            if node.node_kind == TaxonomyNodeKind.CATEGORY and node.parent_id and node.node_id in requested:
                parent_rank = by_id[node.parent_id].semantic_rank if node.parent_id in by_id else 0
                node = node.model_copy(update={"semantic_rank": max(parent_rank, requested[node.node_id])})
            elif node.node_kind == TaxonomyNodeKind.PAPER_LEAF and node.parent_id in by_id:
                node = node.model_copy(update={"semantic_rank": by_id[node.parent_id].semantic_rank + 1})
            updated.append(node)
            by_id[node.node_id] = node
        document.nodes = updated
        self.repository.write_tree(document)
        self._aligned_trees.add(document.tree)
        self._diagnostics.append({
            "stage": "level_alignment",
            "tree": document.tree.value,
            "aligned_sample_category_count": len(requested),
            "derived_category_count": len(categories) - len(requested),
        })

    def _reuse_level_alignment(self, document: TaxonomyTreeDocument) -> None:
        """Reuse category-level alignment when a resumed build added leaves only."""
        by_id = {node.node_id: node for node in document.nodes}
        updated = []
        for node in document.nodes:
            if node.node_kind == TaxonomyNodeKind.PAPER_LEAF and node.parent_id in by_id:
                node = node.model_copy(update={"semantic_rank": by_id[node.parent_id].semantic_rank + 1})
            updated.append(node)
            by_id[node.node_id] = node
        document.nodes = updated
        self.repository.write_tree(document)
        self._aligned_trees.add(document.tree)
        self._diagnostics.append({
            "stage": "level_alignment",
            "tree": document.tree.value,
            "alignment_mode": "reused_existing_category_structure",
            "aligned_sample_category_count": 0,
            "derived_category_count": 0,
        })

    @staticmethod
    def _category_structure_signature(document: TaxonomyTreeDocument) -> tuple[tuple[str, str | None, str, str, str], ...]:
        """Describe the category topology that determines semantic rank alignment."""
        return tuple(sorted(
            (
                node.node_id,
                node.parent_id,
                node.label,
                node.definition,
                node.splitting_dimension,
            )
            for node in document.nodes
            if node.node_kind == TaxonomyNodeKind.CATEGORY
        ))

    @staticmethod
    def _sample_items_for_alignment(categories: list[TaxonomyNode], limit: int = 100) -> list[TaxonomyNode]:
        """Take a deterministic, depth-stratified alignment sample."""
        by_rank: dict[int, list[TaxonomyNode]] = {}
        for category in categories:
            by_rank.setdefault(category.semantic_rank, []).append(category)
        buckets = [
            sorted(bucket, key=lambda node: hashlib.sha1(node.node_id.encode("utf-8")).hexdigest())
            for _rank, bucket in sorted(by_rank.items())
        ]
        selected: list[TaxonomyNode] = []
        positions = [0] * len(buckets)
        while len(selected) < limit:
            progressed = False
            for index, bucket in enumerate(buckets):
                if len(selected) >= limit:
                    break
                if positions[index] < len(bucket):
                    selected.append(bucket[positions[index]])
                    positions[index] += 1
                    progressed = True
            if not progressed:
                break
        return selected

    def _checkpoint(self, document: TaxonomyTreeDocument, stage: str, payload: dict[str, object]) -> None:
        if self.checkpoint_callback:
            self.checkpoint_callback({"stage": stage, **payload})

    def _attach_review_items(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        items: list[_TreeItem],
        stage: str,
        exc: Exception,
    ) -> None:
        review = self._review_category(document, parent)
        for item in items:
            self._attach_leaf(document, review, item)
        self._diagnostics.append({
            "stage": stage,
            "tree": parent.tree.value,
            "parent_id": parent.node_id,
            "review_leaf_count": len(items),
            "error": f"{type(exc).__name__}: {exc}",
        })

    def _ensure_leaf_coverage(
        self,
        document: TaxonomyTreeDocument,
        *,
        root: TaxonomyNode,
        items: list[_TreeItem],
    ) -> None:
        """Enforce the paper-contribution coverage invariant before edge creation."""
        present = {
            (node.paper_id, node.contribution_id)
            for node in document.nodes
            if node.node_kind == TaxonomyNodeKind.PAPER_LEAF
        }
        missing = [
            item for item in items
            if (item.paper_id, item.contribution.contribution_id) not in present
        ]
        if not missing:
            return
        self._attach_review_items(
            document,
            root,
            missing,
            "leaf_coverage_repair",
            ValueError("a contribution was not represented after taxonomy placement"),
        )

    def _review_category(self, document: TaxonomyTreeDocument, parent: TaxonomyNode) -> TaxonomyNode:
        """Preserve unresolved papers without representing review status as a semantic class."""
        for child in self._children(document, parent.node_id):
            if child.splitting_dimension == "taxonomy review queue":
                return child
        review = TaxonomyNode(
            node_id=self._stable_id("category", parent.tree.value, parent.node_id, "taxonomy review queue"),
            tree=parent.tree,
            node_kind=TaxonomyNodeKind.CATEGORY,
            label="requires taxonomy review",
            definition="Retained contributions whose current taxonomy design requires targeted review before a semantic category can be assigned.",
            parent_id=parent.node_id,
            semantic_rank=parent.semantic_rank + 1,
            splitting_dimension="taxonomy review queue",
            inclusion_criteria="The bounded design and classification loop did not establish a valid semantic category.",
            exclusion_criteria="A contribution already covered by a populated semantic category.",
        )
        document.nodes.append(review)
        return review

    @staticmethod
    def _remove_review_queue(document: TaxonomyTreeDocument) -> tuple[TaxonomyTreeDocument, int]:
        """Return review leaves to the construction queue while preserving semantic branches."""
        review_ids = {
            node.node_id
            for node in document.nodes
            if node.node_kind == TaxonomyNodeKind.CATEGORY and node.splitting_dimension == "taxonomy review queue"
        }
        if not review_ids:
            return document, 0
        removed_ids = set(review_ids)
        changed = True
        while changed:
            changed = False
            for node in document.nodes:
                if node.parent_id in removed_ids and node.node_id not in removed_ids:
                    removed_ids.add(node.node_id)
                    changed = True
        requeued = sum(
            node.node_kind == TaxonomyNodeKind.PAPER_LEAF and node.node_id in removed_ids
            for node in document.nodes
        )
        return document.model_copy(update={
            "nodes": [node for node in document.nodes if node.node_id not in removed_ids],
        }), requeued

    def _quality_report(self) -> dict[str, object]:
        return taxonomy_quality_report(
            self.repository,
            self._diagnostics,
            alignment_completed=(
                all(tree in self._aligned_trees for tree in TaxonomyTreeKind)
                if self.enable_level_alignment
                else True
            ),
        )

    def _emit_progress(self, event: str, payload: dict[str, object]) -> None:
        if self.progress_callback:
            self.progress_callback(event, payload)

    def _path_context(self, node: TaxonomyNode) -> list[dict[str, object]]:
        document = self._active_documents.get(node.tree) or self.repository.tree(node.tree)
        by_id = {item.node_id: item for item in document.nodes}
        path: list[dict[str, object]] = []
        current = node
        while current:
            path.append({
                "label": current.label,
                "definition": current.definition,
                "splitting_dimension": current.splitting_dimension,
                "semantic_rank": current.semantic_rank,
            })
            current = by_id.get(current.parent_id) if current.parent_id else None
        return list(reversed(path))

    @staticmethod
    def _children(document: TaxonomyTreeDocument, parent_id: str) -> list[TaxonomyNode]:
        return [node for node in document.nodes if node.parent_id == parent_id and node.node_kind == TaxonomyNodeKind.CATEGORY]

    @classmethod
    def _semantic_children(cls, document: TaxonomyTreeDocument, parent_id: str) -> list[TaxonomyNode]:
        """Return category children eligible to represent a scientific taxonomy branch."""
        return [
            node for node in cls._children(document, parent_id)
            if node.splitting_dimension != "taxonomy review queue"
        ]

    @staticmethod
    def _all_children(document: TaxonomyTreeDocument, parent_id: str) -> list[TaxonomyNode]:
        return [node for node in document.nodes if node.parent_id == parent_id]

    @staticmethod
    def _node_depth(document: TaxonomyTreeDocument, node: TaxonomyNode) -> int:
        """Return a structural depth that remains valid before rank alignment."""
        by_id = {candidate.node_id: candidate for candidate in document.nodes}
        depth = 0
        current = node
        while current.parent_id:
            parent = by_id.get(current.parent_id)
            if parent is None:
                raise ValueError(f"taxonomy node {current.node_id} has no parent")
            depth += 1
            current = parent
        return depth

    def _sample_items(self, items: list[_TreeItem], limit: int | None = None) -> list[_TreeItem]:
        """Use a stable uniform sample so item order cannot define a taxonomy level."""
        size = self.sample_size if limit is None else limit
        return sorted(
            items,
            key=lambda item: hashlib.sha1(item.item_id.encode("utf-8")).hexdigest(),
        )[:size]

    @staticmethod
    def _tree_side_payload(item: _TreeItem) -> dict[str, object]:
        """Return the only semantic view allowed in taxonomy decisions.

        Paper identity and bibliographic metadata remain on persisted leaves and
        evidence records.  Design, classification, repair, and audit operate
        on the extracted side of a contribution through this single projection.
        """
        def compact(value: str, limit: int) -> str:
            return " ".join(value.split())[:limit]

        return {
            "item_id": item.item_id,
            "label": compact(item.draft.label, 220),
            "definition": compact(item.draft.definition, 360),
            "summary": compact(item.draft.summary, 280),
            "evidence_quotes": [
                compact(evidence.quote or "", 320)
                for evidence in item.draft.evidence
                if evidence.quote
            ][:2],
        }

    @staticmethod
    def _side_key(paper_id: str, contribution_id: str, tree: TaxonomyTreeKind) -> str:
        return f"{tree.value}:{paper_id}:{contribution_id}"

    @staticmethod
    def _stable_id(prefix: str, *parts: str) -> str:
        digest = hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]
        return f"{prefix}_{digest}"

    @staticmethod
    def _unique_items(items: list[_TreeItem]) -> list[_TreeItem]:
        seen: set[str] = set()
        return [item for item in items if not (item.item_id in seen or seen.add(item.item_id))]
