"""Pipeline orchestrator — runs the 13-phase unified evaluation pipeline.

Phases:
  0: to_plan              — Proposal → Evaluation Plan (LLM)
  1: exploration_plan     — Extract info needs from blueprint (LLM)
  2: code_survey          — Full codebase scan (deterministic)
  3: code_skeleton        — AST-level structure extraction (deterministic)
  4: code_deep_dive       — Deep function/config/extension analysis
  5: dataset_analysis     — Dataset discovery and profiling
  6: wm_integration       — Cross-reference and arch.json export
  7: script_planning      — Experiment → code call plan (LLM)
  8: script_generation    — Generate evaluation scripts (LLM)
  9: script_execution     — Run scripts in sandbox
  10: error_diagnosis     — Diagnose failures (LLM)
  11: script_repair       — Auto-fix and re-run
  12: results_extraction  — Extract structured results
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext
from effectiveness_eva.core.health import write_health_report

logger = logging.getLogger(__name__)


class Pipeline:
    """Orchestrates the 13-phase unified evaluation pipeline."""

    def __init__(self, ctx: PipelineContext) -> None:
        self.ctx = ctx
        self.wm = WorkingMemory()

    def run(
        self,
        stage_order: list[tuple[str, object]] | None = None,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> WorkingMemory:
        """Run all phases in order. Returns the populated WorkingMemory.

        Args:
            stage_order: Override default stage order (for testing).
        """
        if stage_order is None:
            from effectiveness_eva.stages import STAGE_ORDER

            stage_order = STAGE_ORDER

        ctx = self.ctx
        ctx.output_dir.mkdir(parents=True, exist_ok=True)

        # Try loading existing state for resume
        wm_path = ctx.output_dir / "wm_state.json"
        if wm_path.exists() and (not ctx.force or ctx.resume_existing_state):
            logger.info("[pipeline] loading existing WM state from %s", wm_path)
            self.wm.load(wm_path)

        total_phases = len(stage_order)
        for phase_index, (phase_name, runner_fn) in enumerate(stage_order, start=1):
            if self.wm.is_phase_completed(phase_name) and not ctx.force:
                logger.info("[pipeline] skipping %s (already completed)", phase_name)
                continue

            logger.info("[pipeline] === starting %s ===", phase_name)
            if progress_callback is not None:
                progress_callback(phase_name, phase_index, total_phases)
            phase_output_dir = ctx.output_dir / phase_name
            phase_output_dir.mkdir(parents=True, exist_ok=True)

            self.wm.start_phase(phase_name)

            try:
                runner_fn(
                    wm=self.wm,
                    ctx=ctx,
                    output_dir=phase_output_dir,
                )
            except Exception:
                logger.exception("[pipeline] %s FAILED", phase_name)
                self.wm.mark_checkpoint(phase_name, status="failed")
                self.wm.save(wm_path)
                raise

            self.wm.mark_checkpoint(phase_name, status="completed")
            self.wm.save(wm_path)
            logger.info(
                "[pipeline] %s complete — WM: %s", phase_name, self._wm_brief()
            )

        self.wm.save(wm_path)
        write_health_report(self.wm, ctx.output_dir)
        logger.info(
            "[pipeline] all phases complete — final WM:\n%s", self.wm.summary()
        )
        return self.wm

    def _wm_brief(self) -> str:
        sizes = {n: self.wm.collection_size(n) for n in self.wm.collection_names}
        return ", ".join(f"{n}={s}" for n, s in sizes.items())
