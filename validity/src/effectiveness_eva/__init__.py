"""effectiveness_eva — Unified Automated Research Evaluation Pipeline.

13-phase pipeline:
  Phase 0:  to_plan              — Proposal → Evaluation Plan (LLM)
  Phase 1:  exploration_plan     — Extract info needs from blueprint (LLM)
  Phase 2:  code_survey          — Full codebase scan (deterministic)
  Phase 3:  code_skeleton        — AST-level structure extraction (deterministic)
  Phase 4:  code_deep_dive       — Deep function/config/extension analysis
  Phase 5:  dataset_analysis     — Dataset discovery and profiling
  Phase 6:  wm_integration       — Cross-reference and arch.json export
  Phase 7:  script_planning      — Experiment → code call plan (LLM)
  Phase 8:  script_generation    — Generate evaluation scripts (LLM)
  Phase 9:  script_execution     — Run scripts in sandbox
  Phase 10: error_diagnosis      — Diagnose failures (LLM)
  Phase 11: script_repair        — Auto-fix and re-run
  Phase 12: results_extraction   — Extract structured results

Output: Unified Working Memory (16 collections) + results.json
"""

__version__ = "0.1.0"
