"""Independent composite scoring over completed fidelity/effectiveness/novelty runs.

This package only reads published artifacts.  It never rewrites module results
and never re-runs the three evaluation workflows.
"""
from .constants import RULE_VERSION, SCALE_VERSION, PROMPT_VERSION

__all__ = ["RULE_VERSION", "SCALE_VERSION", "PROMPT_VERSION"]
