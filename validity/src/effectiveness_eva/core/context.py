"""Pipeline context — shared types for the 13-phase unified pipeline.

Separated from pipeline.py to avoid circular imports.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from effectiveness_eva.core.llm import LLMClient


@dataclass
class PipelineContext:
    """Immutable-ish context passed to every pipeline stage.

    Attributes:
        proposal_path: Path to the research proposal text file (primary input).
        code_root: Active root directory of the system code to evaluate. In
            isolated mode this points to the workspace copy, not the original repo.
        source_code_root: Original repository path supplied by the user.
        workspace_root: Directory that contains the isolated repository copy.
        data_roots: One or more dataset/baseline root directories.
        output_dir: Directory for per-phase outputs and WM files.
        llm: LLM client instance (None = deterministic-only mode).
        force: If True, re-run even if checkpoints indicate completion.
        resume_existing_state: Load existing WM before running selected phases.
            This is useful for forced mid-pipeline reruns.
        sandbox_type: Execution isolation level ('subprocess' or 'docker').
        max_retries: Maximum script repair attempts (default 3).
        timeout_seconds: Default timeout per script execution.
    """

    proposal_path: Path
    code_root: Path | None = None
    source_code_root: Path | None = None
    workspace_root: Path | None = None
    isolate_workspace: bool = True
    data_roots: list[Path] = field(default_factory=list)
    output_dir: Path = Path("output")
    llm: LLMClient | None = None
    force: bool = False
    resume_existing_state: bool = False
    sandbox_type: str = "subprocess"
    max_retries: int = 3
    timeout_seconds: int = 300
    allow_plan_fallback: bool = True
    plan_max_tokens: int = 10000


def load_proposal(path: Path) -> str:
    """Load a research proposal from a text or JSON file."""
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(raw)
        for key in ("proposal_text", "proposal", "description", "raw_proposal", "text"):
            if key in data:
                return str(data[key])
        return json.dumps(data, ensure_ascii=False, indent=2)
    return raw
