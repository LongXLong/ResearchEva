"""Shared, closed contracts for research understanding and experiment design."""

from copy import deepcopy
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

NonBlankText = Annotated[str, Field(min_length=1, pattern=r"\S")]


class ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IdeaEvidence(ClosedModel):
    paragraph_id: NonBlankText
    quote: NonBlankText


class ResearchFact(ClosedModel):
    text: NonBlankText
    evidence: list[IdeaEvidence] = Field(min_length=1)


class ResearchIdea(ClosedModel):
    research_problem: ResearchFact
    objectives: list[ResearchFact] = Field(min_length=1)
    core_claims: list[ResearchFact] = Field(min_length=1)
    proposed_method: ResearchFact
    key_method_details: list[ResearchFact]
    scope_and_assumptions: list[ResearchFact]
    missing_information: list[NonBlankText]


class DomainRoute(ClosedModel):
    domain_id: NonBlankText
    reason: NonBlankText
    confidence: float = Field(ge=0, le=1)


class ClaimMemoryChoice(ClosedModel):
    claim_id: NonBlankText
    reason: NonBlankText


class ClaimMemorySelection(ClosedModel):
    selected: list[ClaimMemoryChoice]
    rationale: NonBlankText


class NamedCondition(ClosedModel):
    name: NonBlankText
    value: NonBlankText


class ExperimentFactors(ClosedModel):
    datasets: list[NonBlankText]
    task_setting: NonBlankText
    metrics: list[NonBlankText]
    subjects: list[NonBlankText]
    controls: list[NonBlankText]
    additional_conditions: list[NamedCondition] = Field(default_factory=list)


class Metric(ClosedModel):
    name: NonBlankText
    canonical_key: NonBlankText
    category: Literal["accuracy", "performance", "generalization", "robustness", "ablation", "cost", "other"]
    reason: NonBlankText


class ParameterSweep(ClosedModel):
    parameter: NonBlankText
    values: list[NonBlankText] = Field(min_length=1)


# Evaluation dimensions a plan may select; layer-2 memory schemas use the same pairs.
EVALUATION_DIMENSIONS = (
    ("functional", "task_success"), ("functional", "correctness"),
    ("functional", "case_study"), ("functional", "characterization"),
    ("non_functional", "accuracy"), ("non_functional", "performance"), ("non_functional", "cost"),
    ("non_functional", "robustness"), ("non_functional", "generalization"), ("non_functional", "scalability"),
    ("non_functional", "usability"), ("non_functional", "security_privacy"), ("non_functional", "data_quality"),
    ("ablation", "module_contribution"), ("ablation", "parameter_sensitivity"),
)


class PlanDimension(ClosedModel):
    dimension_type: Literal[tuple(dict.fromkeys(kind for kind, _ in EVALUATION_DIMENSIONS))]
    dimension_subtype: Literal[tuple(subtype for _, subtype in EVALUATION_DIMENSIONS)]
    priority: Literal["required", "recommended", "optional"]
    reason: NonBlankText


class DesignFactors(ClosedModel):
    datasets: list[NonBlankText]
    task_setting: NonBlankText
    metrics: list[NonBlankText]
    subjects: list[NonBlankText]
    controls: list[NonBlankText]
    additional_conditions: list[NonBlankText]


class DesignExperiment(ClosedModel):
    experiment_id: NonBlankText
    name: NonBlankText
    description: NonBlankText
    factors: DesignFactors
    procedure: list[NonBlankText]
    expected_evidence: list[NonBlankText]


class ExperimentInterface(ClosedModel):
    """What one experiment tests, the metric keys it collects and its parameter sweeps, kept beside the experiment."""
    experiment_id: NonBlankText
    claim_ids: list[NonBlankText] = Field(min_length=1)
    research_question_ids: list[NonBlankText] = Field(min_length=1)
    expected_metrics: list[NonBlankText] = Field(min_length=1)
    parameter_sweep: list[ParameterSweep]


class GeneratedPlan(ClosedModel):
    claims: list[NonBlankText] = Field(min_length=1)
    research_questions: list[NonBlankText] = Field(min_length=1)
    metrics: list[Metric] = Field(min_length=1)
    baselines: list[NonBlankText]
    execution_requirements: list[NonBlankText] = Field(min_length=1)
    main_experiments: list[DesignExperiment] = Field(min_length=1)
    auxiliary_experiments: list[DesignExperiment]
    ablation_experiments: list[DesignExperiment]
    experiment_interface: list[ExperimentInterface] = Field(min_length=1)
    selected_dimensions: list[PlanDimension] = Field(min_length=1)
    missing_information: list[NonBlankText]


class DesignPlan(ClosedModel):
    """The experiment design as the planner writes it; GeneratedPlan's interface fields are annotated afterwards."""
    claims: list[NonBlankText]
    research_questions: list[NonBlankText]
    main_experiments: list[DesignExperiment]
    auxiliary_experiments: list[DesignExperiment]
    ablation_experiments: list[DesignExperiment]




def strict_schema(schema: dict) -> dict:
    """Close objects while preserving the validation contract sent to the model."""
    result = deepcopy(schema)
    def visit(node):
        if isinstance(node, list):
            for child in node:
                visit(child)
        elif isinstance(node, dict):
            for key in ("default", "title"):
                node.pop(key, None)
            if node.get("type") == "object":
                if "properties" not in node:
                    raise ValueError("Strict output requires explicit object properties")
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for child in node.values():
                visit(child)
    visit(result)
    return result


WIRE_ENUM_VALUES = 50  # gpt-6-luna on the relay fails on single enums of about 200 values; since 2026-10-20
# also on the 96-value claim-memory enum beside its long candidate list (validated locally instead)


def api_schema(schema: dict) -> dict:
    """Bound wire enums to Structured Outputs limits; local validation stays exact.

    https://developers.openai.com/api/docs/guides/structured-outputs
    Source IDs are also present in task input. Oversized enums keep their typed
    field on the wire and their complete membership constraint locally. Some
    providers accept far less than the documented limits, so any single enum
    above WIRE_ENUM_VALUES is validated locally only.
    Decoders read patterns differently: JSON Schema searches, Bailian's Qwen matches
    the whole string, so the non-blank pattern \\S cut every text to one character.
    Only fully anchored patterns go on the wire.
    """
    result = deepcopy(schema)
    enums = []
    def collect(node):
        if isinstance(node, dict):
            if "enum" in node:
                enums.append(node)
            pattern = node.get("pattern")
            if isinstance(pattern, str) and not (pattern.startswith("^") and pattern.endswith("$")):
                node.pop("pattern")
            for value in node.values():
                collect(value)
        elif isinstance(node, list):
            for value in node:
                collect(value)
    collect(result)
    count = 0
    for node in sorted(enums, key=lambda item: len(item["enum"])):
        values = node["enum"]
        string_size = sum(len(value) for value in values if isinstance(value, str))
        if (len(values) > WIRE_ENUM_VALUES or count + len(values) > 1000
                or (len(values) > 250 and string_size > 15000)):
            if "type" not in node:
                raise ValueError("Oversized enum requires an explicit wire type")
            node.pop("enum")
            node["description"] = (node.get("description", "") +
                " Use the choices supplied in task input; complete membership is validated locally.").strip()
        else:
            count += len(values)
    return result


def field_repair_schema() -> dict:
    return {"type": "object", "properties": {"replacements": {
        "type": "array", "items": {"type": "object", "properties": {
            "path": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
            "value": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
        }, "required": ["path", "value"], "additionalProperties": False}}},
        "required": ["replacements"], "additionalProperties": False}
