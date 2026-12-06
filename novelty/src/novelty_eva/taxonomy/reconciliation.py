"""Resolve taxonomy review leaves through structural, local, and scope evidence."""

from __future__ import annotations

import json
import hashlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from novelty_eva.llm.client import LLMClient
from novelty_eva.llm.parser import LLMJsonParser
from novelty_eva.schemas.research import ScopeCard
from novelty_eva.schemas.taxonomy import (
    TaxonomyCategoryExtension,
    TaxonomyContributionReference,
    TaxonomyReconciliationPhase,
    TaxonomyReconciliationState,
    PaperContributionDraft,
    PaperTaxonomyExtraction,
    TaxonomyAuditAction,
    TaxonomyAssignmentDocument,
    TaxonomyLayerAudit,
    TaxonomyNode,
    TaxonomyNodeKind,
    TaxonomyRerouteAuditDocument,
    TaxonomyScopeDisposition,
    TaxonomyScopeReconciliation,
    TaxonomyScopeReconciliationDocument,
    TaxonomySplitDesign,
    TaxonomyTerminalPlacementAudit,
    TaxonomyTreeDocument,
    TaxonomyTreeKind,
)
from novelty_eva.storage.taxonomy_repository import TaxonomySpaceRepository
from novelty_eva.utils.exceptions import LLMOutputParseError
from novelty_eva.utils.time import utc_now


class TaxonomyReconciliationUnavailable(RuntimeError):
    """Raised when a reconciliation model transport request cannot complete."""


class TaxonomyReconciliationOutputInvalid(RuntimeError):
    """Raised when a reconciliation model exhausts schema-correction attempts."""


@dataclass(frozen=True)
class _ReviewLeaf:
    tree: TaxonomyTreeKind
    leaf_id: str
    paper_id: str
    contribution_id: str
    rounds: tuple[tuple[str, ...], ...]


class TaxonomyReviewReconciler:
    """Perform one bounded, evidence-backed reconciliation pass over review leaves.

    The builder owns taxonomy construction.  This component operates only after
    both trees exist, which makes neighbouring branches visible at once.  It
    first searches structural neighbours.  When a valid parent contains a
    substantial evidence-supported review queue whose records require a
    narrower distinction, it creates and audits one local child partition.
    The scope adjudicator then evaluates complete contribution pairs that
    remain unresolved.  Removal always applies to both tree sides and their
    contribution edge.
    """

    batch_size = 4
    min_local_expansion_items = 4
    max_local_expansion_revisions = 2
    terminal_placement_batch_size = 8

    def __init__(
        self,
        repository: TaxonomySpaceRepository,
        *,
        classifier_client: LLMClient,
        auditor_client: LLMClient,
        scope_client: LLMClient,
        designer_client: LLMClient | None = None,
        trace_dir: Path | None = None,
        progress_callback: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self.repository = repository
        self.classifier_client = classifier_client
        self.auditor_client = auditor_client
        self.scope_client = scope_client
        self.designer_client = designer_client or classifier_client
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.progress_callback = progress_callback
        self.parser = LLMJsonParser()
        self.diagnostics: list[dict[str, object]] = []
        self.scope_decisions: list[dict[str, object]] = []
        self.reroute_decisions: list[dict[str, object]] = []
        self.expansion_decisions: list[dict[str, object]] = []
        self.terminally_placed_leaf_count = 0
        self.sibling_extended_leaf_count = 0
        self._state = TaxonomyReconciliationState()

    def reconcile(
        self,
        extractions: list[PaperTaxonomyExtraction],
        scope_card: ScopeCard,
        *,
        allow_scope_exclusion: bool = True,
    ) -> dict[str, object]:
        """Route review leaves and apply the configured scope-membership policy."""
        self.repository.initialize()
        self._state = self.repository.reconciliation_state()
        self.diagnostics = list(self._state.diagnostics)
        self.scope_decisions = list(self._state.scope_decisions)
        self.reroute_decisions = list(self._state.reroute_decisions)
        self.expansion_decisions = list(self._state.expansion_decisions)
        self.terminally_placed_leaf_count = self._state.terminally_placed_leaf_count
        self.sibling_extended_leaf_count = self._state.sibling_extended_leaf_count
        contribution_index = {
            (extraction.paper_id, contribution.contribution_id): (extraction, contribution)
            for extraction in extractions
            for contribution in extraction.contributions
        }
        removed = {"problem_leaf_count": 0, "solution_leaf_count": 0, "edge_count": 0, "category_count": 0}
        if self._state.phase == TaxonomyReconciliationPhase.NEIGHBOUR_ROUTING:
            initial_review_count = self._review_leaf_count()
            self._emit("Starting adjacent-branch rerouting for pending leaves", {"review_leaf_count": initial_review_count})
            initial_rerouted = self._reroute_neighbours()
            self._update_state(
                initial_review_leaf_count=initial_review_count,
                initial_rerouted_leaf_count=initial_rerouted,
                phase=TaxonomyReconciliationPhase.LOCAL_RESOLUTION,
            )
        if self._state.phase == TaxonomyReconciliationPhase.LOCAL_RESOLUTION:
            self._expand_local_branches()
            self._update_state(
                terminally_placed_leaf_count=self.terminally_placed_leaf_count,
                phase=TaxonomyReconciliationPhase.ANCESTOR_EXTENSION,
            )
        if self._state.phase == TaxonomyReconciliationPhase.ANCESTOR_EXTENSION:
            self._extend_ancestor_categories()
            self._update_state(
                sibling_extended_leaf_count=self.sibling_extended_leaf_count,
                phase=TaxonomyReconciliationPhase.POST_EXTENSION_ROUTING,
            )
        if self._state.phase == TaxonomyReconciliationPhase.POST_EXTENSION_ROUTING:
            post_rerouted = self._reroute_neighbours()
            self._update_state(
                post_extension_rerouted_leaf_count=post_rerouted,
                phase=TaxonomyReconciliationPhase.SCOPE_REVALIDATION,
            )
        if self._state.phase == TaxonomyReconciliationPhase.SCOPE_REVALIDATION:
            exclusions = {(item.paper_id, item.contribution_id) for item in self._state.scope_exclusions}
            if not exclusions and allow_scope_exclusion:
                unresolved = self._review_pairs()
                exclusions = self._reconsider_scope(unresolved, contribution_index, scope_card)
                self._update_state(
                    scope_exclusions=[
                        TaxonomyContributionReference(paper_id=paper_id, contribution_id=contribution_id)
                        for paper_id, contribution_id in sorted(exclusions)
                    ],
                )
            if exclusions:
                removed = self.repository.remove_contributions(exclusions)
            self._remove_empty_review_categories()
            self._update_state(phase=TaxonomyReconciliationPhase.COMPLETE)
        remaining_pairs = self._review_pairs()
        result = {
            "reconciliation_phase": self._state.phase.value,
            "initial_review_leaf_count": self._state.initial_review_leaf_count,
            "rerouted_leaf_count": self._state.initial_rerouted_leaf_count + self._state.post_extension_rerouted_leaf_count,
            "initial_rerouted_leaf_count": self._state.initial_rerouted_leaf_count,
            "post_expansion_rerouted_leaf_count": self._state.post_extension_rerouted_leaf_count,
            "locally_expanded_leaf_count": self._state.locally_expanded_leaf_count,
            "terminally_placed_leaf_count": self._state.terminally_placed_leaf_count,
            "sibling_extended_leaf_count": self._state.sibling_extended_leaf_count,
            "local_expansion_decisions": self.expansion_decisions,
            "scope_excluded_contribution_count": len(self._state.scope_exclusions),
            "scope_membership_mode": "revalidate" if allow_scope_exclusion else "inherit_frozen",
            "reroute_decisions": self.reroute_decisions,
            "scope_excluded_contributions": [
                {"paper_id": paper_id, "contribution_id": contribution_id}
                for paper_id, contribution_id in sorted(
                    (item.paper_id, item.contribution_id) for item in self._state.scope_exclusions
                )
            ],
            "scope_decisions": self.scope_decisions,
            "removed_artifacts": removed,
            "remaining_review_contribution_count": len(remaining_pairs),
            "diagnostics": self.diagnostics,
        }
        self._emit("Pending leaf routing repair completed", result)
        return result

    def _update_state(self, **updates: object) -> None:
        """Persist one complete reconciliation checkpoint after a durable transition."""
        updates.setdefault("diagnostics", list(self.diagnostics))
        updates.setdefault("scope_decisions", list(self.scope_decisions))
        updates.setdefault("reroute_decisions", list(self.reroute_decisions))
        updates.setdefault("expansion_decisions", list(self.expansion_decisions))
        self._state = self._state.model_copy(update=updates)
        self.repository.write_reconciliation_state(self._state)

    def _reroute_neighbours(self) -> int:
        pending = self._review_leaves()
        moved = 0
        max_rounds = max((len(item.rounds) for item in pending), default=0)
        for round_index in range(max_rounds):
            groups: dict[tuple[TaxonomyTreeKind, tuple[str, ...]], list[_ReviewLeaf]] = defaultdict(list)
            for item in pending:
                if len(item.rounds) > round_index:
                    groups[(item.tree, item.rounds[round_index])].append(item)
            next_pending: list[_ReviewLeaf] = [item for item in pending if len(item.rounds) <= round_index]
            for (tree, candidate_ids), items in groups.items():
                document = self.repository.tree(tree)
                by_id = {node.node_id: node for node in document.nodes}
                candidates = [by_id[node_id] for node_id in candidate_ids if node_id in by_id]
                if not candidates:
                    next_pending.extend(items)
                    continue
                for offset in range(0, len(items), self.batch_size):
                    batch = items[offset : offset + self.batch_size]
                    proposed = self._propose_reroutes(document, batch, candidates, round_index)
                    approved = self._audit_reroutes(document, batch, candidates, proposed, round_index)
                    moved += self._move_approved_leaves(document, approved)
                    approved_ids = set(approved)
                    next_pending.extend(item for item in batch if item.leaf_id not in approved_ids)
            pending = next_pending
        return moved

    def _review_leaves(self) -> list[_ReviewLeaf]:
        output: list[_ReviewLeaf] = []
        for tree in TaxonomyTreeKind:
            document = self.repository.tree(tree)
            by_id = {node.node_id: node for node in document.nodes}
            for leaf in document.nodes:
                if leaf.node_kind != TaxonomyNodeKind.PAPER_LEAF:
                    continue
                parent = by_id.get(leaf.parent_id or "")
                if parent is None or parent.splitting_dimension != "taxonomy review queue":
                    continue
                output.append(_ReviewLeaf(
                    tree=tree,
                    leaf_id=leaf.node_id,
                    paper_id=str(leaf.paper_id),
                    contribution_id=str(leaf.contribution_id),
                    rounds=tuple(self._candidate_rounds(document, parent)),
                ))
        return output

    @staticmethod
    def _candidate_rounds(document: TaxonomyTreeDocument, review_queue: TaxonomyNode) -> list[tuple[str, ...]]:
        """Return adjacent semantic categories from nearest to broadest context."""
        by_id = {node.node_id: node for node in document.nodes}
        rounds: list[tuple[str, ...]] = []
        current = by_id.get(review_queue.parent_id or "")
        excluded_child = review_queue.node_id
        seen: set[tuple[str, ...]] = set()
        while current is not None:
            candidates = tuple(sorted(
                node.node_id
                for node in document.nodes
                if node.parent_id == current.node_id
                and node.node_kind == TaxonomyNodeKind.CATEGORY
                and node.node_id != excluded_child
                and node.splitting_dimension != "taxonomy review queue"
            ))
            if candidates and candidates not in seen:
                rounds.append(candidates)
                seen.add(candidates)
            excluded_child = current.node_id
            current = by_id.get(current.parent_id or "")
        return rounds

    def _propose_reroutes(
        self,
        document: TaxonomyTreeDocument,
        items: list[_ReviewLeaf],
        candidates: list[TaxonomyNode],
        round_index: int,
    ) -> dict[str, str]:
        by_id = {node.node_id: node for node in document.nodes}
        leaf_payloads = [self._leaf_payload(by_id[item.leaf_id]) for item in items if item.leaf_id in by_id]
        prompt = """Route unresolved contribution-side records to an existing scientific-paper taxonomy branch.
Each record was previously rejected from one local branch. Select one supplied neighbouring category only when its semantic path, definition, and inclusion criteria have direct positive support in the record. Select null when none of these candidates is supported. This task concerns only the supplied contribution side; do not infer a route from the paper title, venue, author, or the paired contribution side.

Return only JSON:
{\"assignments\":[{\"item_id\":\"...\",\"category_id\":\"candidate node id or null\",\"confidence\":0.0,\"rationale\":\"brief evidence-grounded reason\"}]}"""
        payload = {
            "tree": document.tree.value,
            "routing_round": round_index + 1,
            "candidate_categories": [self._category_payload(document, node) for node in candidates],
            "items": leaf_payloads,
        }
        result = self._model_json(
            self.classifier_client,
            "neighbour_reroute",
            document.tree,
            f"round_{round_index + 1}",
            prompt,
            payload,
            TaxonomyAssignmentDocument,
            max_tokens=2200,
            timeout_seconds=180,
        )
        valid_items = {item.leaf_id for item in items}
        valid_categories = {item.node_id for item in candidates}
        assignments = {
            item.item_id: item.category_id
            for item in result.assignments
            if item.item_id in valid_items and item.category_id in valid_categories
        }
        self.diagnostics.append({
            "stage": "taxonomy_neighbour_reroute_proposal",
            "tree": document.tree.value,
            "round": round_index + 1,
            "items": len(items),
            "proposed": len(assignments),
        })
        return {item_id: str(category_id) for item_id, category_id in assignments.items()}

    def _audit_reroutes(
        self,
        document: TaxonomyTreeDocument,
        items: list[_ReviewLeaf],
        candidates: list[TaxonomyNode],
        proposals: dict[str, str],
        round_index: int,
    ) -> dict[str, str]:
        if not proposals:
            return {}
        by_id = {node.node_id: node for node in document.nodes}
        prompt = """Independently validate proposed cross-branch taxonomy placements.
Approve a placement only when the supplied contribution-side record directly fits the full target category path and its definition. Reject it when the relationship is merely topical, inferred, or belongs to a different branch. Do not redesign categories and do not assess the paper as a whole.

Return only JSON:
{\"decisions\":[{\"item_id\":\"...\",\"approved\":true,\"reason\":\"brief evidence-grounded finding\"}]}"""
        candidate_by_id = {node.node_id: node for node in candidates}
        payload = {
            "tree": document.tree.value,
            "routing_round": round_index + 1,
            "proposals": [
                {
                    "item": self._leaf_payload(by_id[item_id]),
                    "target_category": self._category_payload(document, candidate_by_id[target_id]),
                }
                for item_id, target_id in proposals.items()
                if item_id in by_id and target_id in candidate_by_id
            ],
        }
        result = self._model_json(
            self.auditor_client,
            "neighbour_reroute_audit",
            document.tree,
            f"round_{round_index + 1}",
            prompt,
            payload,
            TaxonomyRerouteAuditDocument,
            max_tokens=2200,
            timeout_seconds=300,
        )
        approved_ids = {
            decision.item_id
            for decision in result.decisions
            if decision.approved and decision.item_id in proposals
        }
        self.reroute_decisions.extend(
            {
                "tree": document.tree.value,
                "item_id": decision.item_id,
                "target_category_id": proposals[decision.item_id],
                "round": round_index + 1,
                "audit_reason": decision.reason,
            }
            for decision in result.decisions
            if decision.item_id in approved_ids
        )
        self._record_audit_event({
            "stage": "taxonomy_reroute_audit",
            "tree": document.tree.value,
            "round": round_index + 1,
            "proposed_item_count": len(proposals),
            "approved_item_count": len(approved_ids),
        })
        self.diagnostics.append({
            "stage": "taxonomy_neighbour_reroute_audit",
            "tree": document.tree.value,
            "round": round_index + 1,
            "proposed": len(proposals),
            "approved": len(approved_ids),
        })
        return {item_id: proposals[item_id] for item_id in approved_ids}

    def _move_approved_leaves(self, document: TaxonomyTreeDocument, assignments: dict[str, str]) -> int:
        if not assignments:
            return 0
        by_id = {node.node_id: node for node in document.nodes}
        moved = 0
        updated: list[TaxonomyNode] = []
        for node in document.nodes:
            target = by_id.get(assignments.get(node.node_id, ""))
            if target is not None:
                node = node.model_copy(update={
                    "parent_id": target.node_id,
                    "semantic_rank": target.semantic_rank + 1,
                    "updated_at": utc_now(),
                })
                moved += 1
            updated.append(node)
        self.repository.write_tree(document.model_copy(update={"nodes": updated}))
        return moved

    def _expand_local_branches(self) -> int:
        """Build one evidence-audited child partition for each substantial review queue."""
        moved = 0
        for tree, _document, queue, parent, leaves in self._review_queue_groups():
            if queue.node_id in self._state.completed_queue_ids:
                continue
            # Earlier queue commits may have updated this same tree.  Reload
            # the persisted document so each local expansion preserves all
            # prior sibling branches created during this reconciliation pass.
            document = self.repository.tree(tree)
            by_id = {node.node_id: node for node in document.nodes}
            queue = by_id.get(queue.node_id)
            parent = by_id.get(parent.node_id)
            leaves = [by_id[leaf.node_id] for leaf in leaves if leaf.node_id in by_id]
            if queue is None or parent is None or not leaves:
                continue
            if len(leaves) < self.min_local_expansion_items:
                self.expansion_decisions.append({
                    "tree": tree.value,
                    "parent_id": parent.node_id,
                    "review_queue_id": queue.node_id,
                    "item_count": len(leaves),
                    "outcome": "deferred_to_ancestor_extension",
                    "reason": "the queue is resolved with records sharing its ancestor layer",
                })
                self._mark_queue_completed(queue.node_id)
                continue
            self._emit("Constructing local semantic branches for pending leaves", {
                "tree": tree.value,
                "node_id": parent.node_id,
                "items": len(leaves),
            })
            design = self._design_local_expansion(document, parent, leaves)
            if not design.should_split:
                accepted_ids = self._place_terminal_parent_items(
                    document,
                    parent,
                    leaves,
                    reason=design.rationale,
                )
                accepted = len(accepted_ids)
                self.terminally_placed_leaf_count += accepted
                self.expansion_decisions.append({
                    "tree": tree.value,
                    "parent_id": parent.node_id,
                    "review_queue_id": queue.node_id,
                    "item_count": len(leaves),
                    "accepted_item_count": accepted,
                    "remaining_review_item_count": len(leaves) - accepted,
                    "outcome": "terminal_parent_placement",
                    "reason": design.rationale,
                })
                self._mark_queue_completed(queue.node_id)
                continue
            validation = self._validate_local_expansion(document, parent, leaves, design)
            if validation is None:
                self.expansion_decisions.append({
                    "tree": tree.value,
                    "parent_id": parent.node_id,
                    "review_queue_id": queue.node_id,
                    "item_count": len(leaves),
                    "outcome": "insufficient_partition_coverage",
                    "reason": "the classifier did not support at least two populated child categories",
                })
                self._mark_queue_completed(queue.node_id)
                continue
            design, assignments, active_leaves, audit, revision_count = validation
            if not audit.approved:
                accepted_ids = self._place_terminal_parent_items(
                    document,
                    parent,
                    leaves,
                    reason=audit.reason,
                )
                accepted = len(accepted_ids)
                self.terminally_placed_leaf_count += accepted
                self.expansion_decisions.append({
                    "tree": tree.value,
                    "parent_id": parent.node_id,
                    "review_queue_id": queue.node_id,
                    "item_count": len(leaves),
                    "assigned_item_count": len(active_leaves),
                    "accepted_item_count": accepted,
                    "remaining_review_item_count": len(leaves) - accepted,
                    "outcome": "terminal_parent_placement",
                    "audit_action": audit.action.value if audit.action else None,
                    "revision_count": revision_count,
                    "reason": audit.reason,
                })
                self._mark_queue_completed(queue.node_id)
                continue
            committed = self._commit_local_expansion(document, parent, active_leaves, assignments, design)
            moved += committed
            self.expansion_decisions.append({
                "tree": tree.value,
                "parent_id": parent.node_id,
                "review_queue_id": queue.node_id,
                "item_count": len(leaves),
                "assigned_item_count": len(active_leaves),
                "outcome": "committed",
                "splitting_dimension": design.splitting_dimension,
                "revision_count": revision_count,
                "reason": design.rationale,
            })
            self._update_state(
                locally_expanded_leaf_count=self._state.locally_expanded_leaf_count + committed,
            )
            self._mark_queue_completed(queue.node_id)
        self._remove_empty_review_categories()
        return moved

    def _mark_queue_completed(self, queue_id: str) -> None:
        """Record a queue disposition after its tree mutation has been committed."""
        completed = [*self._state.completed_queue_ids]
        if queue_id not in completed:
            completed.append(queue_id)
        self._update_state(
            completed_queue_ids=completed,
            terminally_placed_leaf_count=self.terminally_placed_leaf_count,
        )

    def _place_terminal_parent_items(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        leaves: list[TaxonomyNode],
        *,
        reason: str,
    ) -> set[str]:
        """Commit only independently validated terminal placements.

        A rejected local child partition says that the proposed finer boundary
        lacks support.  It does not invalidate the already established parent
        path.  Every record therefore receives a separate parent-placement
        audit before leaving the review queue; records lacking that support
        remain available for neighbour routing and scope reconciliation.
        """
        accepted_ids: set[str] = set()
        for offset in range(0, len(leaves), self.terminal_placement_batch_size):
            batch = leaves[offset : offset + self.terminal_placement_batch_size]
            result = self._audit_terminal_parent_placement(document, parent, batch, reason)
            supplied_ids = {leaf.node_id for leaf in batch}
            review_ids = set(result.item_ids_needing_review) & supplied_ids
            batch_accepted = supplied_ids if result.approved else supplied_ids - review_ids
            accepted_ids.update(batch_accepted)
            self.diagnostics.append({
                "stage": "taxonomy_terminal_parent_placement",
                "tree": document.tree.value,
                "parent_id": parent.node_id,
                "supplied_item_count": len(batch),
                "accepted_item_count": len(batch_accepted),
                "review_item_count": len(review_ids),
                "reason": result.reason,
            })
        if not accepted_ids:
            return set()
        updated = [
            node.model_copy(update={
                "parent_id": parent.node_id,
                "semantic_rank": parent.semantic_rank + 1,
                "updated_at": utc_now(),
            }) if node.node_id in accepted_ids else node
            for node in document.nodes
        ]
        self.repository.write_tree(document.model_copy(update={"nodes": updated}))
        return accepted_ids

    def _audit_terminal_parent_placement(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        leaves: list[TaxonomyNode],
        reason: str,
    ) -> TaxonomyTerminalPlacementAudit:
        prompt = """Independently validate terminal placement in a scientific-paper taxonomy.
A prior attempt to create a narrower child partition did not establish one coherent semantic dimension. Decide whether every supplied contribution-side record has direct positive evidence for remaining under the current parent category and its semantic path. This is a parent-placement decision only; do not propose a child partition.

Return only JSON:
{\"approved\":true,\"item_ids_needing_review\":[\"item id\"],\"reason\":\"brief evidence-grounded finding\"}

Set approved to true only when every supplied item fits the current parent category. Set approved to false and list every supplied item_id lacking direct positive support. The list remains empty when approved is true. Use only supplied item_ids."""
        payload = {
            "tree": document.tree.value,
            "parent_category": self._category_payload(document, parent),
            "items": [self._leaf_payload(leaf) for leaf in leaves],
            "source_child_audit_reason": reason,
        }
        result = self._model_json(
            self.auditor_client,
            "terminal_parent_placement_audit",
            document.tree,
            parent.node_id,
            prompt,
            payload,
            TaxonomyTerminalPlacementAudit,
            max_tokens=1800,
            timeout_seconds=300,
        )
        supplied_ids = {leaf.node_id for leaf in leaves}
        review_ids = [item_id for item_id in result.item_ids_needing_review if item_id in supplied_ids]
        if not result.approved and not review_ids:
            review_ids = [leaf.node_id for leaf in leaves]
        normalized = TaxonomyTerminalPlacementAudit(
            approved=result.approved,
            item_ids_needing_review=review_ids,
            reason=result.reason,
        )
        self._record_audit_event({
            "stage": "taxonomy_terminal_placement_audit",
            "tree": document.tree.value,
            "parent_id": parent.node_id,
            "approved": normalized.approved,
            "review_item_count": len(normalized.item_ids_needing_review),
            "reason": normalized.reason,
        })
        return normalized

    def _extend_ancestor_categories(self) -> int:
        """Resolve residual review leaves by adding audited sibling categories once per ancestor.

        A review queue records a failed path, not a semantic category.  After
        local repair and terminal parent placement, remaining leaves are
        aggregated at their nearest established ancestor.  This gives the
        model the full missing coverage at one layer and prevents separate
        queues from inventing overlapping sibling categories.
        """
        moved = 0
        for tree, ancestor, leaves in self._ancestor_extension_groups():
            if ancestor.node_id in self._state.completed_ancestor_ids:
                continue
            document = self.repository.tree(tree)
            by_id = {node.node_id: node for node in document.nodes}
            ancestor = by_id.get(ancestor.node_id)
            leaves = [by_id[leaf.node_id] for leaf in leaves if leaf.node_id in by_id]
            if ancestor is None or not leaves:
                self._mark_ancestor_completed(ancestor.node_id if ancestor else "")
                continue
            siblings = self._semantic_children(document, ancestor.node_id)
            dimensions = {self._normalized_dimension(node.splitting_dimension) for node in siblings}
            dimensions.discard("")
            if len(dimensions) != 1:
                self.diagnostics.append({
                    "stage": "taxonomy_ancestor_extension",
                    "tree": tree.value,
                    "ancestor_id": ancestor.node_id,
                    "item_count": len(leaves),
                    "outcome": "missing_shared_sibling_dimension",
                })
                self._mark_ancestor_completed(ancestor.node_id)
                continue
            sibling_dimension = next(iter(dimensions))
            extension = self._design_ancestor_extension(
                document,
                ancestor,
                siblings,
                leaves,
                sibling_dimension,
            )
            validation = self._validate_ancestor_extension(
                document,
                ancestor,
                siblings,
                leaves,
                sibling_dimension,
                extension,
            )
            if validation is None:
                self.diagnostics.append({
                    "stage": "taxonomy_ancestor_extension",
                    "tree": tree.value,
                    "ancestor_id": ancestor.node_id,
                    "item_count": len(leaves),
                    "outcome": "extension_not_approved",
                })
                self._mark_ancestor_completed(ancestor.node_id)
                continue
            extension, assignments, active_leaves, audit, revision_count = validation
            sibling_ranks = {node.semantic_rank for node in siblings}
            category_rank = next(iter(sibling_ranks)) if len(sibling_ranks) == 1 else ancestor.semantic_rank + 1
            committed = self._commit_local_expansion(
                document,
                ancestor,
                active_leaves,
                assignments,
                extension,
                category_rank=category_rank,
            )
            moved += committed
            self.sibling_extended_leaf_count += committed
            self.expansion_decisions.append({
                "tree": tree.value,
                "ancestor_id": ancestor.node_id,
                "item_count": len(leaves),
                "assigned_item_count": len(active_leaves),
                "outcome": "ancestor_sibling_extension_committed",
                "splitting_dimension": extension.splitting_dimension,
                "revision_count": revision_count,
                "reason": audit.reason,
            })
            self._update_state(sibling_extended_leaf_count=self.sibling_extended_leaf_count)
            self._mark_ancestor_completed(ancestor.node_id)
        self._remove_empty_review_categories()
        return moved

    def _ancestor_extension_groups(self) -> list[tuple[TaxonomyTreeKind, TaxonomyNode, list[TaxonomyNode]]]:
        groups: dict[tuple[TaxonomyTreeKind, str], list[TaxonomyNode]] = defaultdict(list)
        ancestors: dict[tuple[TaxonomyTreeKind, str], TaxonomyNode] = {}
        for tree, document, _queue, parent, leaves in self._review_queue_groups():
            by_id = {node.node_id: node for node in document.nodes}
            ancestor = by_id.get(parent.parent_id or "") or parent
            key = (tree, ancestor.node_id)
            groups[key].extend(leaves)
            ancestors[key] = ancestor
        return [
            (tree, ancestors[(tree, ancestor_id)], leaves)
            for (tree, ancestor_id), leaves in sorted(groups.items(), key=lambda item: (item[0][0].value, item[0][1]))
        ]

    def _mark_ancestor_completed(self, ancestor_id: str) -> None:
        if not ancestor_id:
            return
        completed = [*self._state.completed_ancestor_ids]
        if ancestor_id not in completed:
            completed.append(ancestor_id)
        self._update_state(completed_ancestor_ids=completed)

    def _design_ancestor_extension(
        self,
        document: TaxonomyTreeDocument,
        ancestor: TaxonomyNode,
        siblings: list[TaxonomyNode],
        leaves: list[TaxonomyNode],
        sibling_dimension: str,
        *,
        previous: TaxonomyCategoryExtension | None = None,
        audit: TaxonomyLayerAudit | None = None,
    ) -> TaxonomyCategoryExtension:
        prompt = """Extend one established scientific-paper taxonomy layer with missing sibling categories.
The existing sibling categories use the required splitting dimension. The supplied records fit the ancestor path and lack direct support for every existing sibling. Propose one to five durable sibling categories. Copy the required splitting dimension exactly. Each category requires distinct positive and negative boundaries. Existing categories remain unchanged.

Revision context identifies why an earlier extension failed independent audit. Replace the invalid category boundary or dimension while preserving the required sibling dimension.

Return should_extend false when the supplied records lack an evidence-supported category at this ancestor. Return only JSON:
{\"should_extend\":true,\"splitting_dimension\":\"...\",\"rationale\":\"...\",\"categories\":[{\"label\":\"...\",\"definition\":\"...\",\"inclusion_criteria\":\"...\",\"exclusion_criteria\":\"...\"}]}"""
        payload = {
            "tree": document.tree.value,
            "ancestor_category": self._category_payload(document, ancestor),
            "required_sibling_dimension": sibling_dimension,
            "existing_sibling_categories": [self._category_payload(document, node) for node in siblings],
            "unplaced_items": [self._leaf_payload(leaf) for leaf in leaves],
            "revision_context": (
                {
                    "previous_categories": [item.model_dump(mode="json") for item in previous.categories],
                    "audit_action": audit.action.value if audit and audit.action else None,
                    "audit_reason": audit.reason if audit else "",
                }
                if previous and audit else None
            ),
        }
        return self._model_json(
            self.designer_client,
            "ancestor_extension_design",
            document.tree,
            ancestor.node_id,
            prompt,
            payload,
            TaxonomyCategoryExtension,
            max_tokens=3600,
            timeout_seconds=300,
        )

    def _validate_ancestor_extension(
        self,
        document: TaxonomyTreeDocument,
        ancestor: TaxonomyNode,
        siblings: list[TaxonomyNode],
        leaves: list[TaxonomyNode],
        sibling_dimension: str,
        extension: TaxonomyCategoryExtension,
    ) -> tuple[TaxonomyCategoryExtension, dict[str, str], list[TaxonomyNode], TaxonomyLayerAudit, int] | None:
        current = extension
        for revision_count in range(self.max_local_expansion_revisions + 1):
            if not self._extension_contract_valid(current, siblings, sibling_dimension):
                return None
            assignments = self._classify_local_expansion(document, ancestor, leaves, current)
            active_leaves = [leaf for leaf in leaves if leaf.node_id in assignments]
            if not active_leaves:
                return None
            audit = self._audit_ancestor_extension(document, ancestor, siblings, active_leaves, assignments, current)
            if audit.approved:
                return current, assignments, active_leaves, audit, revision_count
            if audit.action == TaxonomyAuditAction.REASSIGN_ITEMS:
                revised = self._apply_audited_local_reassignments(assignments, active_leaves, current, audit)
                if revised is not None:
                    assignments = revised
                    audit = self._audit_ancestor_extension(document, ancestor, siblings, active_leaves, assignments, current)
                    if audit.approved:
                        return current, assignments, active_leaves, audit, revision_count
            if audit.action == TaxonomyAuditAction.STOP_SPLIT or revision_count >= self.max_local_expansion_revisions:
                return None
            current = self._design_ancestor_extension(
                document,
                ancestor,
                siblings,
                leaves,
                sibling_dimension,
                previous=current,
                audit=audit,
            )
        return None

    def _audit_ancestor_extension(
        self,
        document: TaxonomyTreeDocument,
        ancestor: TaxonomyNode,
        siblings: list[TaxonomyNode],
        leaves: list[TaxonomyNode],
        assignments: dict[str, str],
        extension: TaxonomyCategoryExtension,
    ) -> TaxonomyLayerAudit:
        categories = {f"c{index}": category for index, category in enumerate(extension.categories, start=1)}
        grouped = {
            category_id: [leaf for leaf in leaves if assignments.get(leaf.node_id) == category_id]
            for category_id in categories
        }
        prompt = """Independently audit proposed sibling categories in one established scientific-paper taxonomy layer.
Approve only when every new category uses the required sibling splitting dimension, has a distinct positive boundary from every existing and new sibling, and every assigned record directly fits its category and ancestor path. Existing sibling categories remain outside the revision scope.

Return exactly one JSON object. Choose one complete contract below:
1. approve: {\"approved\":true,\"action\":\"approve\",\"category_ids_needing_revision\":[],\"item_ids_needing_reassignment\":[],\"item_reassignments\":[],\"reason\":\"...\"}
2. reassign_items: {\"approved\":false,\"action\":\"reassign_items\",\"category_ids_needing_revision\":[],\"item_ids_needing_reassignment\":[\"leaf id\"],\"item_reassignments\":[{\"item_id\":\"leaf id\",\"category_id\":\"c2\",\"rationale\":\"...\"}],\"reason\":\"...\"}
3. revise_categories: {\"approved\":false,\"action\":\"revise_categories\",\"category_ids_needing_revision\":[\"c1\"],\"item_ids_needing_reassignment\":[],\"item_reassignments\":[],\"reason\":\"...\"}
4. revise_dimension: {\"approved\":false,\"action\":\"revise_dimension\",\"category_ids_needing_revision\":[],\"item_ids_needing_reassignment\":[],\"item_reassignments\":[],\"reason\":\"...\"}
5. stop_split: {\"approved\":false,\"action\":\"stop_split\",\"category_ids_needing_revision\":[],\"item_ids_needing_reassignment\":[],\"item_reassignments\":[],\"reason\":\"...\"}"""
        payload = {
            "tree": document.tree.value,
            "ancestor_category": self._category_payload(document, ancestor),
            "required_sibling_dimension": extension.splitting_dimension,
            "existing_sibling_categories": [self._category_payload(document, node) for node in siblings],
            "new_categories": [
                {"category_id": category_id, **category.model_dump(mode="json")}
                for category_id, category in categories.items()
                if grouped[category_id]
            ],
            "assigned_samples": [
                {
                    "category_id": category_id,
                    "assigned_item_count": len(group),
                    "items": [self._leaf_payload(leaf) for leaf in group[:4]],
                }
                for category_id, group in grouped.items()
                if group
            ],
        }
        result = self._model_json(
            self.auditor_client,
            "ancestor_extension_audit",
            document.tree,
            ancestor.node_id,
            prompt,
            payload,
            TaxonomyLayerAudit,
            max_tokens=3000,
            timeout_seconds=300,
        )
        self._record_audit_event({
            "stage": "taxonomy_layer_audit",
            "operation": "ancestor_sibling_extension",
            "tree": document.tree.value,
            "parent_id": ancestor.node_id,
            "approved": result.approved,
            "action": result.action.value if result.action else None,
            "reason": result.reason,
        })
        return result

    def _extension_contract_valid(
        self,
        extension: TaxonomyCategoryExtension,
        siblings: list[TaxonomyNode],
        sibling_dimension: str,
    ) -> bool:
        if not extension.should_extend:
            return False
        if self._normalized_dimension(extension.splitting_dimension) != sibling_dimension:
            return False
        existing_labels = {node.label.casefold() for node in siblings}
        return all(category.label.casefold() not in existing_labels for category in extension.categories)

    def _validate_local_expansion(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        leaves: list[TaxonomyNode],
        design: TaxonomySplitDesign,
    ) -> tuple[TaxonomySplitDesign, dict[str, str], list[TaxonomyNode], TaxonomyLayerAudit, int] | None:
        """Apply the same bounded audit-repair contract used during initial construction.

        A local partition is a normal taxonomy layer.  Its independent audit
        may therefore correct exact assignments or request a new dimension;
        recording either finding without executing it leaves scientifically
        valid repair work stranded in the review queue.
        """
        current_design = design
        revision_count = 0
        while True:
            assignments = self._classify_local_expansion(document, parent, leaves, current_design)
            active_leaves = [leaf for leaf in leaves if leaf.node_id in assignments]
            if not active_leaves or len(set(assignments.values())) < 2:
                return None
            audit = self._audit_local_expansion(document, parent, active_leaves, assignments, current_design)
            if audit.approved:
                return current_design, assignments, active_leaves, audit, revision_count

            if audit.action == TaxonomyAuditAction.REASSIGN_ITEMS:
                revised_assignments = self._apply_audited_local_reassignments(
                    assignments,
                    active_leaves,
                    current_design,
                    audit,
                )
                if revised_assignments is not None:
                    assignments = revised_assignments
                    audit = self._audit_local_expansion(document, parent, active_leaves, assignments, current_design)
                    if audit.approved:
                        return current_design, assignments, active_leaves, audit, revision_count

            if revision_count >= self.max_local_expansion_revisions:
                return current_design, assignments, active_leaves, audit, revision_count
            revised_design = self._design_local_expansion(
                document,
                parent,
                leaves,
                previous=current_design,
                audit=audit,
            )
            if not revised_design.should_split:
                return current_design, assignments, active_leaves, audit, revision_count
            current_design = revised_design
            revision_count += 1

    @staticmethod
    def _apply_audited_local_reassignments(
        assignments: dict[str, str],
        leaves: list[TaxonomyNode],
        design: TaxonomySplitDesign | TaxonomyCategoryExtension,
        audit: TaxonomyLayerAudit,
    ) -> dict[str, str] | None:
        valid_categories = {f"c{index}" for index, _category in enumerate(design.categories, start=1)}
        active_ids = {leaf.node_id for leaf in leaves}
        requested_ids = set(audit.item_ids_needing_reassignment)
        targets = {
            item.item_id: item.category_id
            for item in audit.item_reassignments
            if item.item_id in active_ids and item.category_id in valid_categories
        }
        if not requested_ids or set(targets) != requested_ids:
            return None
        updated = dict(assignments)
        updated.update({item_id: str(category_id) for item_id, category_id in targets.items()})
        return updated if updated != assignments else None

    def _review_queue_groups(self) -> list[tuple[TaxonomyTreeKind, TaxonomyTreeDocument, TaxonomyNode, TaxonomyNode, list[TaxonomyNode]]]:
        groups: list[tuple[TaxonomyTreeKind, TaxonomyTreeDocument, TaxonomyNode, TaxonomyNode, list[TaxonomyNode]]] = []
        for tree in TaxonomyTreeKind:
            document = self.repository.tree(tree)
            by_id = {node.node_id: node for node in document.nodes}
            leaves_by_queue: dict[str, list[TaxonomyNode]] = defaultdict(list)
            for leaf in document.nodes:
                if leaf.node_kind != TaxonomyNodeKind.PAPER_LEAF:
                    continue
                queue = by_id.get(leaf.parent_id or "")
                if queue and queue.splitting_dimension == "taxonomy review queue":
                    leaves_by_queue[queue.node_id].append(leaf)
            for queue_id, leaves in leaves_by_queue.items():
                queue = by_id[queue_id]
                parent = by_id.get(queue.parent_id or "")
                if parent is not None:
                    groups.append((tree, document, queue, parent, leaves))
        return groups

    def _design_local_expansion(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        leaves: list[TaxonomyNode],
        *,
        previous: TaxonomySplitDesign | None = None,
        audit: TaxonomyLayerAudit | None = None,
    ) -> TaxonomySplitDesign:
        prompt = """Design one local child partition for a reusable scientific-paper taxonomy.
The parent category is valid. Earlier routing left the supplied contribution-side records without a supported existing child category. Infer one narrower semantic dimension that separates these records into two to five durable, mutually exclusive child categories. Each category requires a concise definition, an inclusion criterion, and an exclusion criterion. The parent path provides context already captured above this layer, so the new dimension must add information beyond it.

When revision context is supplied, the earlier partition failed independent audit. Replace its invalid boundary or dimension using the audit finding. A revised partition must use one semantic dimension across every child category; it cannot preserve a category whose definition follows a different research attribute.

Set revision_strategy to exactly one of these values: initial for a first partition; add_category when the existing dimension remains valid and a missing child category is added; modify_definition when the existing dimension remains valid and child boundaries are revised; change_dimension when the earlier dimension must be replaced. Return should_split false only when the records lack a common evidence-supported child dimension. Return only JSON:
{\"should_split\":true,\"splitting_dimension\":\"...\",\"rationale\":\"...\",\"revision_strategy\":\"add_category\",\"categories\":[{\"label\":\"...\",\"definition\":\"...\",\"inclusion_criteria\":\"...\",\"exclusion_criteria\":\"...\"}]}"""
        payload = {
            "tree": document.tree.value,
            "parent_category": self._category_payload(document, parent),
            "items": [self._leaf_payload(leaf) for leaf in leaves],
            "item_count": len(leaves),
            "revision_context": (
                {
                    "previous_splitting_dimension": previous.splitting_dimension,
                    "previous_categories": [category.model_dump(mode="json") for category in previous.categories],
                    "audit_action": audit.action.value if audit and audit.action else None,
                    "audit_reason": audit.reason if audit else "",
                }
                if previous and audit else None
            ),
        }
        return self._model_json(
            self.designer_client,
            "local_expansion_design",
            document.tree,
            parent.node_id,
            prompt,
            payload,
            TaxonomySplitDesign,
            max_tokens=3600,
            timeout_seconds=300,
        )

    def _classify_local_expansion(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        leaves: list[TaxonomyNode],
        design: TaxonomySplitDesign | TaxonomyCategoryExtension,
    ) -> dict[str, str]:
        categories = {f"c{index}": category for index, category in enumerate(design.categories, start=1)}
        assignments: dict[str, str] = {}
        for offset in range(0, len(leaves), self.batch_size):
            batch = leaves[offset : offset + self.batch_size]
            batch_index = offset // self.batch_size + 1
            total_batches = (len(leaves) + self.batch_size - 1) // self.batch_size
            self._emit("Local extension taxonomy batch started", {
                "tree": document.tree.value,
                "node_id": parent.node_id,
                "batch_index": batch_index,
                "total_batches": total_batches,
                "items": len(leaves),
            })
            prompt = """Classify each contribution-side record into one supplied local taxonomy category.
Choose a category only when the record directly satisfies its inclusion criterion under the supplied parent path. Return null when every category lacks direct support. Use only the contribution definition, summary, and evidence quotes.

Return only JSON:
{\"assignments\":[{\"item_id\":\"...\",\"category_id\":\"c1|c2|...|null\",\"confidence\":0.0,\"rationale\":\"brief evidence-grounded reason\"}]}"""
            payload = {
                "tree": document.tree.value,
                "parent_category": self._category_payload(document, parent),
                "required_splitting_dimension": design.splitting_dimension,
                "categories": [
                    {"category_id": category_id, **category.model_dump(mode="json")}
                    for category_id, category in categories.items()
                ],
                "items": [self._leaf_payload(leaf) for leaf in batch],
            }
            result = self._model_json(
                self.classifier_client,
                "local_expansion_classification",
                document.tree,
                f"{parent.node_id}_{batch_index:04d}",
                prompt,
                payload,
                TaxonomyAssignmentDocument,
                max_tokens=1800,
                timeout_seconds=180,
            )
            permitted = {leaf.node_id for leaf in batch}
            for item in result.assignments:
                if item.item_id in permitted and item.category_id in categories:
                    assignments[item.item_id] = str(item.category_id)
        return assignments

    def _audit_local_expansion(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        leaves: list[TaxonomyNode],
        assignments: dict[str, str],
        design: TaxonomySplitDesign | TaxonomyCategoryExtension,
    ) -> TaxonomyLayerAudit:
        categories = {f"c{index}": category for index, category in enumerate(design.categories, start=1)}
        grouped = {
            category_id: [leaf for leaf in leaves if assignments.get(leaf.node_id) == category_id]
            for category_id in categories
        }
        prompt = """Independently audit one proposed local taxonomy expansion.
Approve only when the child categories use one coherent splitting dimension, every populated category has a distinct positive boundary, and each assigned contribution-side record directly fits its category and parent path. Reject the expansion when the dimension mixes research task, setting, mechanism, or evaluation property. This decision addresses only the supplied local partition.

Return exactly one JSON object. Choose one complete contract below and copy its empty lists exactly:
1. approve: {\"approved\":true,\"action\":\"approve\",\"category_ids_needing_revision\":[],\"item_ids_needing_reassignment\":[],\"item_reassignments\":[],\"reason\":\"...\"}
2. reassign_items: {\"approved\":false,\"action\":\"reassign_items\",\"category_ids_needing_revision\":[],\"item_ids_needing_reassignment\":[\"leaf id\"],\"item_reassignments\":[{\"item_id\":\"leaf id\",\"category_id\":\"c2\",\"rationale\":\"...\"}],\"reason\":\"...\"}
3. revise_categories: {\"approved\":false,\"action\":\"revise_categories\",\"category_ids_needing_revision\":[\"c1\"],\"item_ids_needing_reassignment\":[],\"item_reassignments\":[],\"reason\":\"...\"}
4. revise_dimension: {\"approved\":false,\"action\":\"revise_dimension\",\"category_ids_needing_revision\":[],\"item_ids_needing_reassignment\":[],\"item_reassignments\":[],\"reason\":\"...\"}
5. stop_split: {\"approved\":false,\"action\":\"stop_split\",\"category_ids_needing_revision\":[],\"item_ids_needing_reassignment\":[],\"item_reassignments\":[],\"reason\":\"...\"}
Use category_id as the target key inside every item_reassignments object."""
        payload = {
            "tree": document.tree.value,
            "parent_category": self._category_payload(document, parent),
            "required_splitting_dimension": design.splitting_dimension,
            "categories": [
                {"category_id": category_id, **category.model_dump(mode="json")}
                for category_id, category in categories.items()
                if grouped[category_id]
            ],
            "assigned_samples": [
                {
                    "category_id": category_id,
                    "assigned_item_count": len(group),
                    "items": [self._leaf_payload(leaf) for leaf in group[:4]],
                }
                for category_id, group in grouped.items()
                if group
            ],
        }
        result = self._model_json(
            self.auditor_client,
            "local_expansion_audit",
            document.tree,
            parent.node_id,
            prompt,
            payload,
            TaxonomyLayerAudit,
            max_tokens=3000,
            timeout_seconds=300,
        )
        self._record_audit_event({
            "stage": "taxonomy_layer_audit",
            "operation": "local_child_partition",
            "tree": document.tree.value,
            "parent_id": parent.node_id,
            "approved": result.approved,
            "action": result.action.value if result.action else None,
            "reason": result.reason,
        })
        return result

    def _commit_local_expansion(
        self,
        document: TaxonomyTreeDocument,
        parent: TaxonomyNode,
        leaves: list[TaxonomyNode],
        assignments: dict[str, str],
        design: TaxonomySplitDesign | TaxonomyCategoryExtension,
        *,
        category_rank: int | None = None,
    ) -> int:
        category_by_assignment: dict[str, TaxonomyNode] = {}
        nodes = list(document.nodes)
        existing = {node.node_id: node for node in nodes}
        used_ids = set(assignments.values())
        for index, category in enumerate(design.categories, start=1):
            assignment_id = f"c{index}"
            if assignment_id not in used_ids:
                continue
            node_id = self._stable_category_id(document.tree, parent.node_id, design.splitting_dimension, category.label)
            node = existing.get(node_id)
            if node is None:
                node = TaxonomyNode(
                    node_id=node_id,
                    tree=document.tree,
                    node_kind=TaxonomyNodeKind.CATEGORY,
                    label=category.label,
                    definition=category.definition,
                    parent_id=parent.node_id,
                    semantic_rank=category_rank if category_rank is not None else parent.semantic_rank + 1,
                    splitting_dimension=design.splitting_dimension,
                    inclusion_criteria=category.inclusion_criteria,
                    exclusion_criteria=category.exclusion_criteria,
                )
                nodes.append(node)
                existing[node_id] = node
            category_by_assignment[assignment_id] = node
        leaf_targets = {
            leaf.node_id: category_by_assignment[assignments[leaf.node_id]]
            for leaf in leaves
            if leaf.node_id in assignments and assignments[leaf.node_id] in category_by_assignment
        }
        moved = 0
        updated: list[TaxonomyNode] = []
        for node in nodes:
            target = leaf_targets.get(node.node_id)
            if target is not None:
                node = node.model_copy(update={
                    "parent_id": target.node_id,
                    "semantic_rank": target.semantic_rank + 1,
                    "updated_at": utc_now(),
                })
                moved += 1
            updated.append(node)
        self.repository.write_tree(document.model_copy(update={"nodes": updated}))
        return moved

    @staticmethod
    def _stable_category_id(tree: TaxonomyTreeKind, parent_id: str, dimension: str, label: str) -> str:
        raw = "\x1f".join([tree.value, parent_id, dimension.casefold(), label.casefold()])
        return f"category_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:16]}"

    @staticmethod
    def _semantic_children(document: TaxonomyTreeDocument, parent_id: str) -> list[TaxonomyNode]:
        return [
            node for node in document.nodes
            if node.parent_id == parent_id
            and node.node_kind == TaxonomyNodeKind.CATEGORY
            and node.splitting_dimension != "taxonomy review queue"
        ]

    @staticmethod
    def _normalized_dimension(value: str) -> str:
        return " ".join(value.casefold().split())

    def _record_audit_event(self, event: dict[str, object]) -> None:
        """Write semantic-audit provenance before a later tree mutation can occur."""
        self.diagnostics.append(event)
        self.repository.append_audit_record(event)

    def _reconsider_scope(
        self,
        unresolved: dict[tuple[str, str], set[TaxonomyTreeKind]],
        contribution_index: dict[tuple[str, str], tuple[PaperTaxonomyExtraction, PaperContributionDraft]],
        scope_card: ScopeCard,
    ) -> set[tuple[str, str]]:
        known = [key for key in unresolved if key in contribution_index]
        exclusions: set[tuple[str, str]] = set()
        for offset in range(0, len(known), self.batch_size):
            batch = known[offset : offset + self.batch_size]
            decisions = self._scope_decisions(batch, unresolved, contribution_index, scope_card, offset // self.batch_size + 1)
            for key, decision in decisions.items():
                if decision.disposition == TaxonomyScopeDisposition.EXCLUDE_CONTRIBUTION:
                    exclusions.add(key)
        missing = set(unresolved) - set(known)
        if missing:
            self.diagnostics.append({
                "stage": "taxonomy_scope_reconciliation",
                "unresolved_without_extraction": len(missing),
            })
        return exclusions

    def _scope_decisions(
        self,
        keys: list[tuple[str, str]],
        unresolved: dict[tuple[str, str], set[TaxonomyTreeKind]],
        contribution_index: dict[tuple[str, str], tuple[PaperTaxonomyExtraction, PaperContributionDraft]],
        scope_card: ScopeCard,
        batch_number: int,
    ) -> dict[tuple[str, str], TaxonomyScopeReconciliation]:
        prompt = """Reconsider unresolved contribution pairs for a reusable scientific reference space.
Earlier screening admitted these papers, but the supplied contribution sides could not be placed into any neighbouring taxonomy branch. Decide whether each complete problem-solution contribution pair has direct positive evidence of advancing the ScopeCard contribution boundary.

Use exclude_contribution only when the primary contribution clearly falls outside the research object, contribution boundary, or permitted application boundary. Topical overlap, a related downstream use, a generic capability, a benchmark, or a contextual deployment does not establish scope membership. Use retain_review whenever the supplied evidence still supports a direct scope contribution but the current taxonomy needs a future semantic branch. Never remove a contribution because a local category was unsuitable.

Return only JSON:
{\"decisions\":[{\"paper_id\":\"...\",\"contribution_id\":\"...\",\"disposition\":\"exclude_contribution|retain_review\",\"confidence\":0.0,\"rationale\":\"brief evidence-grounded reason\"}]}"""
        payload = {
            "scope_card": scope_card.prompt_context(),
            "contributions": [
                self._contribution_payload(
                    contribution_index[key][0],
                    contribution_index[key][1],
                    unresolved[key],
                )
                for key in keys
            ],
        }
        result = self._model_json(
            self.scope_client,
            "scope_reconciliation",
            TaxonomyTreeKind.PROBLEM,
            f"batch_{batch_number:04d}",
            prompt,
            payload,
            TaxonomyScopeReconciliationDocument,
            max_tokens=1800,
            timeout_seconds=180,
        )
        expected = set(keys)
        output = {
            (decision.paper_id, decision.contribution_id): decision
            for decision in result.decisions
            if (decision.paper_id, decision.contribution_id) in expected
        }
        self.scope_decisions.extend(
            decision.model_dump(mode="json")
            for decision in output.values()
        )
        self.diagnostics.append({
            "stage": "taxonomy_scope_reconciliation",
            "batch": batch_number,
            "items": len(keys),
            "excluded": sum(item.disposition == TaxonomyScopeDisposition.EXCLUDE_CONTRIBUTION for item in output.values()),
            "retained": sum(item.disposition == TaxonomyScopeDisposition.RETAIN_REVIEW for item in output.values()),
            "missing": len(expected - set(output)),
        })
        return output

    def _review_pairs(self) -> dict[tuple[str, str], set[TaxonomyTreeKind]]:
        pairs: dict[tuple[str, str], set[TaxonomyTreeKind]] = defaultdict(set)
        for item in self._review_leaves():
            pairs[(item.paper_id, item.contribution_id)].add(item.tree)
        return dict(pairs)

    def _review_leaf_count(self) -> int:
        return sum(len(self._review_leaves()) for _ in [None])

    def _remove_empty_review_categories(self) -> None:
        for tree in TaxonomyTreeKind:
            document = self.repository.tree(tree)
            child_counts: dict[str, int] = defaultdict(int)
            for node in document.nodes:
                if node.parent_id:
                    child_counts[node.parent_id] += 1
            empty_review_ids = {
                node.node_id
                for node in document.nodes
                if node.node_kind == TaxonomyNodeKind.CATEGORY
                and node.splitting_dimension == "taxonomy review queue"
                and child_counts.get(node.node_id, 0) == 0
            }
            if empty_review_ids:
                self.repository.write_tree(document.model_copy(update={
                    "nodes": [node for node in document.nodes if node.node_id not in empty_review_ids],
                }))

    @staticmethod
    def _leaf_payload(leaf: TaxonomyNode) -> dict[str, object]:
        def compact(value: str, limit: int) -> str:
            return " ".join(value.split())[:limit]

        return {
            "item_id": leaf.node_id,
            "label": compact(leaf.label, 220),
            "definition": compact(leaf.definition, 360),
            "summary": compact(leaf.summary, 280),
            "evidence_quotes": [compact(item.quote or "", 320) for item in leaf.evidence if item.quote][:2],
        }

    @staticmethod
    def _category_payload(document: TaxonomyTreeDocument, category: TaxonomyNode) -> dict[str, object]:
        by_id = {node.node_id: node for node in document.nodes}
        path: list[dict[str, str]] = []
        current: TaxonomyNode | None = category
        while current is not None:
            path.append({"label": current.label, "definition": current.definition})
            current = by_id.get(current.parent_id or "")
        return {
            "category_id": category.node_id,
            "label": category.label,
            "definition": category.definition,
            "inclusion_criteria": category.inclusion_criteria,
            "path_context": list(reversed(path)),
        }

    @staticmethod
    def _contribution_payload(
        extraction: PaperTaxonomyExtraction,
        contribution: PaperContributionDraft,
        unresolved_trees: set[TaxonomyTreeKind],
    ) -> dict[str, object]:
        def side_payload(label: str, definition: str, summary: str, evidence) -> dict[str, object]:
            return {
                "label": label[:240],
                "definition": definition[:420],
                "summary": summary[:320],
                "evidence_quotes": [str(item.quote or "")[:320] for item in evidence if item.quote][:2],
            }

        return {
            "paper_id": extraction.paper_id,
            "contribution_id": contribution.contribution_id,
            "unresolved_trees": sorted(tree.value for tree in unresolved_trees),
            "problem": side_payload(
                contribution.problem.label,
                contribution.problem.definition,
                contribution.problem.summary,
                contribution.problem.evidence,
            ),
            "solution": side_payload(
                contribution.solution.label,
                contribution.solution.definition,
                contribution.solution.summary,
                contribution.solution.evidence,
            ),
            "relation_evidence": [str(item.quote or "")[:320] for item in contribution.relation_evidence if item.quote][:2],
        }

    def _model_json(
        self,
        client: LLMClient,
        stage: str,
        tree: TaxonomyTreeKind,
        item: str,
        prompt: str,
        payload: dict[str, object],
        model_type,
        *,
        max_tokens: int,
        timeout_seconds: float,
    ):
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                raw = client.complete(
                    prompt,
                    json.dumps(payload, ensure_ascii=False),
                    timeout_seconds=timeout_seconds,
                    max_tokens=max_tokens,
                    retries=1,
                )
                self._trace(tree, stage, item, raw)
                return self.parser.parse_model(raw, model_type)
            except LLMOutputParseError as exc:
                last_error = exc
                prompt = (
                    f"{prompt}\n\nThe previous response violated the required JSON schema. "
                    "Return one complete JSON document only, with no prose, Markdown, or repeated JSON."
                    f"{self._schema_repair_instruction(model_type)}"
                )
            except Exception as exc:
                raise TaxonomyReconciliationUnavailable(
                    f"{stage} could not obtain a verifiable model result: {type(exc).__name__}: {exc}"
                ) from exc
        raise TaxonomyReconciliationOutputInvalid(
            f"{stage} returned invalid JSON twice: {last_error}"
        )

    @staticmethod
    def _schema_repair_instruction(model_type: type) -> str:
        if model_type is TaxonomySplitDesign:
            return (
                " For TaxonomySplitDesign, revision_strategy must be exactly one of: initial, add_category, "
                "modify_definition, change_dimension. Use change_dimension when replacing an invalid split "
                "dimension."
            )
        if model_type is TaxonomyLayerAudit:
            return (
                " For TaxonomyLayerAudit, approved=true requires action=approve or an omitted action and empty "
                "remediation lists. When approved=false, choose exactly one action: reassign_items requires "
                "item_ids_needing_reassignment and matching item_reassignments with item_id and category_id only; revise_categories requires "
                "category_ids_needing_revision only; revise_dimension or stop_split requires all remediation lists empty."
            )
        return ""

    def _trace(self, tree: TaxonomyTreeKind, stage: str, item: str, content: str) -> None:
        if self.trace_dir is None:
            return
        path = self.trace_dir / tree.value / stage
        path.mkdir(parents=True, exist_ok=True)
        (path / f"{item}_{len(list(path.glob('*.txt'))):04d}.txt").write_text(content, encoding="utf-8")

    def _emit(self, event: str, payload: dict[str, object]) -> None:
        if self.progress_callback:
            self.progress_callback(event, payload)
