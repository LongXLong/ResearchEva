"""Working memory schema for the structured plan."""

from __future__ import annotations

from typing import Any

COLLECTION_DEFINITIONS: dict[str, dict[str, Any]] = {
    # ── Phase 0: to_plan output ─────────────────────────────────────
    "evaluation_plan": {
        "name": "evaluation_plan",
        "key_field": "plan_version",
        "required": ["plan_version", "proposal_text", "claims", "metrics", "main_experiments"],
        "description": "Evaluation plan generated from research proposal. Stored once as a singleton with plan_version as key.",
        "produced_by": "phase0_to_plan",
        "fields": {
            "plan_version": "Schema version string, e.g. 'proposal-evaluation-plan-v1'",
            "proposal_text": "Raw proposal text input",
            "claims": "List of research claims extracted from proposal",
            "research_questions": "List of research questions",
            "metrics": "List of {name, canonical_key, category, reason} metric definitions",
            "baselines": "List of baseline methods to compare against",
            "main_experiments": "List of main experiment descriptions",
            "auxiliary_experiments": "List of auxiliary experiment descriptions",
            "ablation_experiments": "List of ablation experiment descriptions",
            "experiment_interface": "List of {experiment_id, claim_ids, research_question_ids, expected_metrics, parameter_sweep} beside the experiments",
            "execution_requirements": "List of execution environment requirements",
            "selected_dimensions": "List of selected evaluation dimensions",
            "missing_information": "List of missing information flags",
            "domain_routing": "Domain routing result: {domain_id, domain_path, confidence, routing_mode}",
            "long_term_memory": "LTM provenance: {taxonomy, layer_1_claim_memory, layer_2_evaluation_schema}",
            "generated_plan_markdown": "Rendered evaluation plan markdown",
        },
    },

}


class WMSchema:
    """Read-only view over COLLECTION_DEFINITIONS with validation helpers."""

    def __init__(self) -> None:
        self._defs = COLLECTION_DEFINITIONS

    @property
    def collection_names(self) -> list[str]:
        return list(self._defs.keys())

    def get_def(self, name: str) -> dict | None:
        return self._defs.get(name)

    def key_field(self, name: str) -> str:
        return self._defs[name]["key_field"]

    def required_fields(self, name: str) -> list[str]:
        return self._defs[name].get("required", [])

    def validate_node(self, collection: str, data: dict) -> list[str]:
        """Validate a node against schema. Returns list of missing required fields."""
        required = self.required_fields(collection)
        return [f for f in required if f not in data or data[f] is None]

    def summary(self) -> str:
        lines = [f"{'Collection':<26s} {'Key':<24s} {'Phase':<30s}", "-" * 80]
        for name, defn in self._defs.items():
            lines.append(f"{name:<26s} {defn['key_field']:<24s} {defn['produced_by']:<30s}")
        return "\n".join(lines)
