"""Inputs for generating an evaluation plan."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from effectiveness_eva.core.llm import LLMClient


@dataclass
class PipelineContext:
    proposal_path: Path
    output_dir: Path
    llm: LLMClient | None
    allow_plan_fallback: bool = False
    plan_max_tokens: int = 10000
