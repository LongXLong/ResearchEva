"""Persistence and integrity checks for reusable taxonomy spaces."""

from __future__ import annotations

from pathlib import Path

from novelty_eva.schemas.taxonomy import (
    TaxonomyAuditLedgerDocument,
    ContributionEdge,
    ContributionEdgeDocument,
    TaxonomyBuildState,
    TaxonomyReconciliationState,
    TaxonomyNode,
    TaxonomyNodeKind,
    TaxonomyTreeDocument,
    TaxonomyTreeKind,
)
from novelty_eva.storage.atomic_json import AtomicJsonStore


class TaxonomySpaceRepository:
    """Read and write the two trees and their evidence-backed relations."""

    def __init__(self, space_dir: Path):
        self.space_dir = Path(space_dir)
        self._problem = AtomicJsonStore(
            self.space_dir / "problem_taxonomy.json",
            TaxonomyTreeDocument,
            lambda: TaxonomyTreeDocument(tree=TaxonomyTreeKind.PROBLEM),
        )
        self._solution = AtomicJsonStore(
            self.space_dir / "solution_taxonomy.json",
            TaxonomyTreeDocument,
            lambda: TaxonomyTreeDocument(tree=TaxonomyTreeKind.SOLUTION),
        )
        self._edges = AtomicJsonStore(
            self.space_dir / "contribution_edges.json",
            ContributionEdgeDocument,
            ContributionEdgeDocument,
        )
        self._build_state = AtomicJsonStore(
            self.space_dir / "taxonomy_build_state.json",
            TaxonomyBuildState,
            TaxonomyBuildState,
        )
        self._audit_ledger = AtomicJsonStore(
            self.space_dir / "taxonomy_audits.json",
            TaxonomyAuditLedgerDocument,
            TaxonomyAuditLedgerDocument,
        )

    def initialize(self) -> None:
        self._problem.initialize()
        self._solution.initialize()
        self._edges.initialize()
        self._build_state.initialize()
        self._audit_ledger.initialize()

    def reset(self) -> None:
        """Replace derived taxonomy artifacts while retaining corpus artifacts."""
        self.space_dir.mkdir(parents=True, exist_ok=True)
        self._problem.write(TaxonomyTreeDocument(tree=TaxonomyTreeKind.PROBLEM))
        self._solution.write(TaxonomyTreeDocument(tree=TaxonomyTreeKind.SOLUTION))
        self._edges.write(ContributionEdgeDocument())
        self._build_state.write(TaxonomyBuildState())
        self._audit_ledger.write(TaxonomyAuditLedgerDocument())

    def tree(self, kind: TaxonomyTreeKind) -> TaxonomyTreeDocument:
        return self._problem.read() if kind == TaxonomyTreeKind.PROBLEM else self._solution.read()

    def write_tree(self, tree: TaxonomyTreeDocument) -> None:
        if tree.tree == TaxonomyTreeKind.PROBLEM:
            self._problem.write(tree)
        else:
            self._solution.write(tree)

    def edges(self) -> ContributionEdgeDocument:
        return self._edges.read()

    def write_edges(self, edges: ContributionEdgeDocument) -> None:
        self._edges.write(edges)

    def build_state(self) -> TaxonomyBuildState:
        return self._build_state.read()

    def write_build_state(self, state: TaxonomyBuildState) -> None:
        self._build_state.write(state)

    def reconciliation_state(self) -> TaxonomyReconciliationState:
        """Read resumable post-construction reconciliation progress."""
        return self._build_state.read().reconciliation

    def write_reconciliation_state(self, reconciliation: TaxonomyReconciliationState) -> None:
        """Persist reconciliation progress while retaining branch-build checkpoints."""
        state = self._build_state.read()
        self._build_state.write(state.model_copy(update={"reconciliation": reconciliation}))

    def audit_records(self) -> list[dict[str, object]]:
        """Return persisted semantic-audit findings in append order."""
        return list(self._audit_ledger.read().records)

    def append_audit_record(self, record: dict[str, object]) -> None:
        """Persist one verifiable semantic-audit finding before later mutations."""
        ledger = self._audit_ledger.read()
        self._audit_ledger.write(ledger.model_copy(update={
            "records": [*ledger.records, dict(record)],
        }))

    def remove_contributions(self, contributions: set[tuple[str, str]]) -> dict[str, int]:
        """Remove complete contribution pairs and prune categories left empty by that removal.

        A paper contribution is the atomic unit shared by the problem tree,
        solution tree, and their edge.  Removing only one side would violate
        the space invariant, so this operation always removes both leaves and
        the corresponding relation together.
        """
        if not contributions:
            return {"problem_leaf_count": 0, "solution_leaf_count": 0, "edge_count": 0, "category_count": 0}
        removed: dict[str, int] = {"problem_leaf_count": 0, "solution_leaf_count": 0, "edge_count": 0, "category_count": 0}
        for tree_kind, key in ((TaxonomyTreeKind.PROBLEM, "problem_leaf_count"), (TaxonomyTreeKind.SOLUTION, "solution_leaf_count")):
            document = self.tree(tree_kind)
            retained = [
                node
                for node in document.nodes
                if not (
                    node.node_kind == TaxonomyNodeKind.PAPER_LEAF
                    and (node.paper_id, node.contribution_id) in contributions
                )
            ]
            removed[key] = len(document.nodes) - len(retained)
            pruned, pruned_categories = self._prune_empty_categories(retained)
            removed["category_count"] += pruned_categories
            self.write_tree(document.model_copy(update={"nodes": pruned}))
        edges = self.edges()
        retained_edges = [
            edge for edge in edges.edges
            if (edge.paper_id, edge.contribution_id) not in contributions
        ]
        removed["edge_count"] = len(edges.edges) - len(retained_edges)
        self.write_edges(edges.model_copy(update={"edges": retained_edges}))
        return removed

    @staticmethod
    def _prune_empty_categories(nodes: list[TaxonomyNode]) -> tuple[list[TaxonomyNode], int]:
        """Remove non-root categories that no longer contain a descendant leaf."""
        retained = list(nodes)
        removed = 0
        changed = True
        while changed:
            changed = False
            child_counts: dict[str, int] = {}
            for node in retained:
                if node.parent_id:
                    child_counts[node.parent_id] = child_counts.get(node.parent_id, 0) + 1
            empty_ids = {
                node.node_id
                for node in retained
                if node.node_kind == TaxonomyNodeKind.CATEGORY
                and node.parent_id is not None
                and child_counts.get(node.node_id, 0) == 0
            }
            if empty_ids:
                retained = [node for node in retained if node.node_id not in empty_ids]
                removed += len(empty_ids)
                changed = True
        return retained, removed


class TaxonomyIntegrityChecker:
    """Validate tree shape and the invariant that every leaf has a relation."""

    def check(self, repository: TaxonomySpaceRepository) -> dict[str, object]:
        repository.initialize()
        trees = [repository.tree(TaxonomyTreeKind.PROBLEM), repository.tree(TaxonomyTreeKind.SOLUTION)]
        edges = repository.edges().edges
        errors: list[str] = []
        warnings: list[str] = []
        node_by_id: dict[str, TaxonomyNode] = {}
        for tree in trees:
            node_by_id.update({node.node_id: node for node in tree.nodes})
            errors.extend(self._tree_errors(tree))
        problem_leaves = {node.node_id for node in node_by_id.values() if node.tree == TaxonomyTreeKind.PROBLEM and node.node_kind == TaxonomyNodeKind.PAPER_LEAF}
        solution_leaves = {node.node_id for node in node_by_id.values() if node.tree == TaxonomyTreeKind.SOLUTION and node.node_kind == TaxonomyNodeKind.PAPER_LEAF}
        linked_problem: set[str] = set()
        linked_solution: set[str] = set()
        contribution_pairs: set[tuple[str, str]] = set()
        for edge in edges:
            pair = (edge.paper_id, edge.contribution_id)
            if pair in contribution_pairs:
                errors.append(f"duplicate contribution edge for {edge.paper_id}/{edge.contribution_id}")
            contribution_pairs.add(pair)
            if edge.problem_leaf_id in linked_problem:
                errors.append(f"multiple contribution edges reference problem leaf {edge.problem_leaf_id}")
            if edge.solution_leaf_id in linked_solution:
                errors.append(f"multiple contribution edges reference solution leaf {edge.solution_leaf_id}")
            problem = node_by_id.get(edge.problem_leaf_id)
            solution = node_by_id.get(edge.solution_leaf_id)
            if problem is None or problem.node_kind != TaxonomyNodeKind.PAPER_LEAF or problem.tree != TaxonomyTreeKind.PROBLEM:
                errors.append(f"edge {edge.edge_id} has an invalid problem leaf")
            if solution is None or solution.node_kind != TaxonomyNodeKind.PAPER_LEAF or solution.tree != TaxonomyTreeKind.SOLUTION:
                errors.append(f"edge {edge.edge_id} has an invalid solution leaf")
            if problem and problem.paper_id != edge.paper_id:
                errors.append(f"edge {edge.edge_id} paper_id differs from its problem leaf")
            if solution and solution.paper_id != edge.paper_id:
                errors.append(f"edge {edge.edge_id} paper_id differs from its solution leaf")
            linked_problem.add(edge.problem_leaf_id)
            linked_solution.add(edge.solution_leaf_id)
        for node_id in sorted(problem_leaves - linked_problem):
            errors.append(f"problem leaf {node_id} has no contribution edge")
        for node_id in sorted(solution_leaves - linked_solution):
            errors.append(f"solution leaf {node_id} has no contribution edge")
        if len(problem_leaves) != len(solution_leaves):
            errors.append("problem and solution trees contain different leaf counts")
        if len(problem_leaves) != len(edges):
            errors.append("each retained contribution requires exactly one cross-tree edge")
        if not problem_leaves:
            warnings.append("problem taxonomy has no paper leaves")
        if not solution_leaves:
            warnings.append("solution taxonomy has no paper leaves")
        return {
            "valid": not errors,
            "errors": errors,
            "warnings": warnings,
            "problem_leaf_count": len(problem_leaves),
            "solution_leaf_count": len(solution_leaves),
            "contribution_edge_count": len(edges),
        }

    @staticmethod
    def _tree_errors(tree: TaxonomyTreeDocument) -> list[str]:
        errors: list[str] = []
        by_id = {node.node_id: node for node in tree.nodes}
        roots = [node for node in tree.nodes if node.parent_id is None]
        if len(roots) != 1:
            errors.append(f"{tree.tree.value} taxonomy requires exactly one root")
        for node in tree.nodes:
            if node.parent_id and node.parent_id not in by_id:
                errors.append(f"taxonomy node {node.node_id} references a missing parent")
            if node.parent_id == node.node_id:
                errors.append(f"taxonomy node {node.node_id} cannot parent itself")
            current = node
            seen: set[str] = set()
            while current.parent_id:
                if current.node_id in seen:
                    errors.append(f"taxonomy cycle detected at {node.node_id}")
                    break
                seen.add(current.node_id)
                parent = by_id.get(current.parent_id)
                if parent is None:
                    break
                current = parent
        return errors
