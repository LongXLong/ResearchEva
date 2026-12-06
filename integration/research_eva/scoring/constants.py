"""Versioned constants for the composite score.

Changing any of these values makes old records non-reusable and produces a new
score record instead of silently changing the meaning of an existing one.
"""
from __future__ import annotations

RULE_VERSION = "composite-scoring-1.6.0"
SCALE_VERSION = "novelty-scale-1.1.0"
PROMPT_VERSION = "novelty-judge-prompt-1.3.0"
FIDELITY_ADAPTER_VERSION = "fidelity-v5-authoritative-blocks-1.5.0"
EFFECTIVENESS_ADAPTER_VERSION = "effectiveness-four-criteria-explicit-zero-1.3.0"
NOVELTY_ADAPTER_VERSION = "novelty-evaluation-json-typed-relations-1.4.0"

STATUS_SCORED = "scored"
STATUS_PROVISIONAL = "provisional"
STATUS_UNSCORABLE = "unscorable"
STATUS_FAILED = "failed"
MODULE_STATUSES = (STATUS_SCORED, STATUS_PROVISIONAL, STATUS_UNSCORABLE, STATUS_FAILED)

DEFAULT_WEIGHTS = {"fidelity": 1 / 3, "effectiveness": 1 / 3, "novelty": 1 / 3}
WEIGHT_TOLERANCE = 1e-9

NOVELTY_DIMENSIONS = {
    "P": {"label": "Problem novelty", "weight": 0.20},
    "M": {"label": "Method novelty", "weight": 0.50},
    "R": {"label": "Contribution relation novelty", "weight": 0.30},
}
NOVELTY_TIERS = (0, 25, 50, 75, 100)
EFFECTIVENESS_DIMENSIONS = ("claim", "objective", "factors", "procedure")
EFFECTIVENESS_DIMENSION_LABELS = {
    "claim": "Claim coverage",
    "objective": "Objective coverage",
    "factors": "Key factor coverage",
    "procedure": "Evidence-producing procedure coverage",
}

# Values that the effectiveness module may use when it explicitly separates
# baseline applicability from "author did not perform the experiment".
INAPPLICABLE_VALUES = {"not_applicable", "inapplicable", "baseline_not_applicable", "not-applicable"}
