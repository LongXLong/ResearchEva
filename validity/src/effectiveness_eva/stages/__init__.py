"""Unified stage registry for the 13-phase pipeline.

STAGE_ORDER is consumed by Pipeline.run(). Each entry is (phase_name, runner_fn).
Phases 0-12 build the Working Memory progressively, from proposal to results.
"""

# ── Phase 0: Proposal → Evaluation Plan ──
from effectiveness_eva.stages.phase0_to_plan.runner import run_to_plan

# ── Phase 1: Information Needs Extraction ──
from effectiveness_eva.stages.phase1_exploration_plan.runner import run_exploration_plan

# ── Phase 2: Code Survey ──
from effectiveness_eva.stages.phase2_code_survey.runner import run_code_survey

# ── Phase 3: AST Skeleton Extraction ──
from effectiveness_eva.stages.phase3_code_skeleton.runner import run_code_skeleton

# ── Phase 4: Deep Code Analysis ──
from effectiveness_eva.stages.phase4_code_deep_dive.runner import run_code_deep_dive

# ── Phase 5: Dataset Discovery ──
from effectiveness_eva.stages.phase5_dataset_analysis.runner import run_dataset_analysis

# ── Phase 6: Cross-Reference Integration ──
from effectiveness_eva.stages.phase6_wm_integration.runner import run_wm_integration

# ── Phase 7: Script Planning ──
from effectiveness_eva.stages.phase7_script_planning.runner import run_script_planning

# ── Phase 8: Script Generation ──
from effectiveness_eva.stages.phase8_script_generation.runner import run_script_generation

# ── Phase 9: Sandbox Execution ──
from effectiveness_eva.stages.phase9_script_execution.runner import run_script_execution

# ── Phase 10: Error Diagnosis ──
from effectiveness_eva.stages.phase10_error_diagnosis.runner import run_error_diagnosis

# ── Phase 11: Script Repair ──
from effectiveness_eva.stages.phase11_script_repair.runner import run_script_repair

# ── Phase 12: Results Extraction ──
from effectiveness_eva.stages.phase12_results_extraction.runner import run_results_extraction


STAGE_ORDER: list[tuple[str, object]] = [
    # ── Module 1: To Plan (1 phase) ─────────────────────────────
    ("to_plan", run_to_plan),
    # ── Module 2: Read Code (6 phases) ──────────────────────────
    ("exploration_plan", run_exploration_plan),
    ("code_survey", run_code_survey),
    ("code_skeleton", run_code_skeleton),
    ("code_deep_dive", run_code_deep_dive),
    ("dataset_analysis", run_dataset_analysis),
    ("wm_integration", run_wm_integration),
    # ── Module 3: Write Scripts (6 phases) ──────────────────────
    ("script_planning", run_script_planning),
    ("script_generation", run_script_generation),
    ("script_execution", run_script_execution),
    ("error_diagnosis", run_error_diagnosis),
    ("script_repair", run_script_repair),
    ("results_extraction", run_results_extraction),
]

__all__ = ["STAGE_ORDER"]
