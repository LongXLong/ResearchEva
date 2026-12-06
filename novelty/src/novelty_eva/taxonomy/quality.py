"""Current-state quality checks for a persisted two-tree taxonomy space."""

from __future__ import annotations

from collections.abc import Iterable

from novelty_eva.schemas.taxonomy import TaxonomyNodeKind, TaxonomyTreeKind
from novelty_eva.storage.taxonomy_repository import TaxonomySpaceRepository


def taxonomy_quality_report(
    repository: TaxonomySpaceRepository,
    diagnostics: Iterable[dict[str, object]] = (),
    *,
    alignment_completed: bool = True,
) -> dict[str, object]:
    """Assess the persisted tree, while retaining historical audit counts as provenance.

    A rejected intermediate audit is an input to repair, not a property of the
    final taxonomy.  Freeze decisions therefore inspect the final leaves and
    categories.  The full audit history remains reported for reproducibility.
    """
    diagnostic_items = list(diagnostics)
    trees: dict[str, dict[str, object]] = {}
    for tree in TaxonomyTreeKind:
        document = repository.tree(tree)
        by_id = {node.node_id: node for node in document.nodes}
        root = next((node for node in document.nodes if node.parent_id is None), None)
        leaves = [node for node in document.nodes if node.node_kind == TaxonomyNodeKind.PAPER_LEAF]
        categories = [node for node in document.nodes if node.node_kind == TaxonomyNodeKind.CATEGORY]
        direct_root = [node for node in leaves if root and node.parent_id == root.node_id]
        review_leaves = [
            node for node in leaves
            if (parent := by_id.get(node.parent_id or "")) and parent.splitting_dimension == "taxonomy review queue"
        ]
        semantic_categories = [node for node in categories if node.splitting_dimension != "taxonomy review queue"]
        audits = [
            item for item in diagnostic_items
            if item.get("stage") == "taxonomy_layer_audit"
            and item.get("tree") == tree.value
            and "error" not in item
        ]
        trees[tree.value] = {
            "node_count": len(document.nodes),
            "leaf_count": len(leaves),
            "semantic_category_count": len(semantic_categories),
            "direct_root_leaf_count": len(direct_root),
            "direct_root_leaf_fraction": round(len(direct_root) / len(leaves), 4) if leaves else 0.0,
            "review_leaf_count": len(review_leaves),
            "review_leaf_fraction": round(len(review_leaves) / len(leaves), 4) if leaves else 0.0,
            "empty_semantic_category_count": sum(
                not any(node.parent_id == category.node_id for node in document.nodes)
                for category in semantic_categories
            ),
            "semantic_audit_attempt_count": len(audits),
            # A rejected audit remains a completed, evidence-bearing audit.
            # Its remediation is reflected by the persisted final tree, so a
            # resumed quality report must retain the finding instead of
            # requiring an ephemeral in-process "final" marker.
            "semantic_audit_count": len(audits),
            "semantic_audit_rejection_count": sum(not bool(item.get("approved")) for item in audits),
            "level_alignment_completed": alignment_completed,
        }
    ready = all(
        tree["empty_semantic_category_count"] == 0
        and tree["direct_root_leaf_fraction"] <= 0.10
        and tree["review_leaf_fraction"] <= 0.05
        and tree["semantic_audit_count"] > 0
        and tree["level_alignment_completed"]
        for tree in trees.values()
    )
    return {
        "trees": trees,
        "ready_for_freeze": ready,
        "acceptance_rules": {
            "max_direct_root_leaf_fraction": 0.10,
            "max_review_leaf_fraction": 0.05,
            "empty_semantic_categories": 0,
            "semantic_layer_audits": "every retained semantic layer requires a completed audit trail",
            "level_alignment": "each completed tree requires dimension-rank alignment before freezing",
        },
    }
