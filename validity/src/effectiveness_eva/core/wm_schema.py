"""Unified WM Schema — 16 collections across all 13 phases.

Collections 0-9  (Phase 0-6):   plan and code understanding
Collections 10-15 (Phase 7-12): script planning, execution, repair, and results

Each collection has a defined key field, required fields, and field schema.
"""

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

    # ── Phase 1: exploration_plan (read_code) ───────────────────────
    "exploration_items": {
        "name": "exploration_items",
        "key_field": "id",
        "required": ["id", "category", "description", "priority", "status"],
        "description": "Information needs extracted from evaluation blueprint. Guide the pipeline on what to look for in code.",
        "produced_by": "phase1_exploration_plan",
        "fields": {
            "id": "Unique identifier, e.g. 'IN001'",
            "category": "Category of information need",
            "description": "Natural language what needs to be understood",
            "search_keywords": "List of code search keywords",
            "priority": "critical | high | medium | low",
            "blueprint_ref": "Reference to one or more evaluation blueprint components",
            "target_files_patterns": "Glob patterns for likely target files",
            "matched_functions": "List of matched function qnames",
            "matched_datasets": "List of matched dataset IDs",
            "matched_configs": "List of matched config parameter IDs",
            "status": "pending | matched | deep_dived | complete",
        },
    },

    # ── Phase 2: code_survey ────────────────────────────────────────
    "code_modules": {
        "name": "code_modules",
        "key_field": "path",
        "required": ["path", "name", "role", "line_count"],
        "description": "Per-file module metadata: role, framework signals, import relationships, topology.",
        "produced_by": "phase2_code_survey",
        "fields": {
            "path": "Relative file path from project root",
            "name": "File name",
            "role": "entry_point | core | utility | config | test | leaf | data | training | evaluation | unknown",
            "role_confidence": "Confidence for role classification, 0.0-1.0",
            "role_reason": "Short explanation for role classification",
            "line_count": "Total line count",
            "framework_signals": "Detected frameworks",
            "imports": "List of {module, names, internal} import dicts",
            "imported_by": "List of module paths importing this module",
            "topology_bucket": "edge | mid | leaf | isolated",
            "directory_semantics": "Semantic label for parent directory",
        },
    },

    # ── Phase 3: code_skeleton ──────────────────────────────────────
    "code_functions": {
        "name": "code_functions",
        "key_field": "qname",
        "required": ["qname", "name", "module"],
        "description": "Per-function: signature, body, data flow, config deps, exceptions. Enriched across phases 3-5.",
        "produced_by": "phase3_code_skeleton → phase4_code_deep_dive",
        "fields": {
            "qname": "Qualified name: 'path:function_name'",
            "name": "Bare function name",
            "module": "File path",
            "parameters": "List of {name, type, default}",
            "return_type": "Return type annotation",
            "decorators": "List of decorator names",
            "docstring_preview": "First docstring line",
            "body_line_range": "[start, end] (0-indexed)",
            "body_line_count": "Number of body lines",
            "blueprint_relevance": "List of {info_need_id, priority}",
            "priority": "critical | high | medium | low",
            "body": "Full function source (deep dive)",
            "data_flow": "{inputs: [...], outputs: [...], calls: [...], called_by: [...]}",
            "config_deps": "List of {key, source_type, source_file}",
            "extension_points": "List of detected extension patterns",
            "raises": "List of {exc_type, trigger, message_pattern}",
            "exploration_status": "skeleton | deep_dived | skipped",
        },
    },

    "code_classes": {
        "name": "code_classes",
        "key_field": "qname",
        "required": ["qname", "name", "module"],
        "description": "Per-class structure: inheritance, methods, attributes.",
        "produced_by": "phase3_code_skeleton",
        "fields": {
            "qname": "Qualified name: 'path:ClassName'",
            "name": "Bare class name",
            "module": "File path",
            "base_classes": "List of base class names",
            "decorators": "List of decorator names",
            "docstring_preview": "First docstring line",
            "methods": "List of method qnames",
            "attributes": "List of {name, type}",
            "blueprint_relevance": "List of {info_need_id, priority}",
        },
    },

    # ── Phase 4: code_deep_dive ─────────────────────────────────────
    "experiment_hooks": {
        "name": "experiment_hooks",
        "key_field": "id",
        "required": ["id", "type", "name", "location"],
        "description": "Extension points for experiments: registries, factories, abstract methods, etc.",
        "produced_by": "phase4_code_deep_dive",
        "fields": {
            "id": "Unique hook ID, e.g. 'HOOK_0001'",
            "type": "registry | factory | config_switch | hardcoded | abstract_method | decorator",
            "name": "Human-readable hook name",
            "location": "Code location: 'file:line'",
            "description": "How to use this hook",
            "access_pattern": "Code snippet showing how to hook in",
            "related_blueprint": "List of info_need IDs",
        },
    },

    "config_parameters": {
        "name": "config_parameters",
        "key_field": "id",
        "required": ["id", "key", "source_file"],
        "description": "Configurable parameters: argparse, hydra, env vars, class attributes.",
        "produced_by": "phase4_code_deep_dive",
        "fields": {
            "id": "Unique ID, e.g. 'cfg_0001'",
            "key": "Parameter key/path",
            "source_type": "argparse | hydra | yaml | class_attr | env | hardcoded",
            "source_file": "Defining file",
            "source_line": "Defining line number",
            "default_value": "Default value if any",
            "choices": "Legal enum values if discoverable from CLI/config metadata",
            "required": "Whether a CLI/config value is required without default",
            "flags": "CLI flags such as ['--batch-size']",
            "type": "Expected type",
            "used_by": "List of consuming function qnames",
            "impact_scope": "What changes when modified",
            "related_blueprint": "List of info_need IDs",
        },
    },

    "entry_points": {
        "name": "entry_points",
        "key_field": "path",
        "required": ["path", "entry_type"],
        "description": "Entry scripts (train, eval, inference) with call chains.",
        "produced_by": "phase4_code_deep_dive",
        "fields": {
            "path": "Relative file path",
            "entry_type": "main_fn | if_name_main | cli_script | decorated | makefile",
            "role": "train | eval | inference | data_prep | general",
            "function_qname": "qname of main function",
            "parameters": "List of CLI parameter names",
            "required_parameters": "CLI parameters that require user/planner values",
            "required_runtime_inputs": "Runtime inputs that cannot be inferred automatically",
            "runnability": "self_contained | requires_inputs | framework_cli | test_fixture | support_module",
            "runnability_reason": "Reason for runnability classification",
            "result_capability": "produces_metrics | produces_artifacts | post_hoc_analyzer | demo_or_logging | test_fixture | utility_module | unknown",
            "result_signals": "Static signals indicating metric/artifact output support",
            "required_artifacts": "Input artifacts needed before running",
            "output_artifacts": "Likely output artifacts",
            "execution_requirements": "External env vars/services needed by this entry point",
            "call_chain": "Ordered list of function calls",
            "description": "What this entry point does",
        },
    },

    # ── Phase 5: dataset_analysis ───────────────────────────────────
    "dataset_specs": {
        "name": "dataset_specs",
        "key_field": "id",
        "required": ["id", "location", "format"],
        "description": "Dataset specifications: format, schema, statistics.",
        "produced_by": "phase5_dataset_analysis",
        "fields": {
            "id": "Unique dataset ID",
            "location": "Filesystem path",
            "format": "csv | jsonl | parquet | image_directory | ...",
            "schema_": "Column names and types",
            "stats": "{num_samples, num_classes, splits, ...}",
            "splits": "{train: N, val: M, test: K}",
            "loader_function": "qname of DataLoader class",
            "preprocessing": "{transforms, defined_in}",
            "related_functions": "List of related function qnames",
            "discovery_method": "code_trace | directory_scan | user_provided",
        },
    },

    # ── Phase 6: wm_integration ─────────────────────────────────────
    "bp_code_map": {
        "name": "bp_code_map",
        "key_field": "blueprint_element",
        "required": ["blueprint_element"],
        "description": "Blueprint-to-code mapping: each blueprint element maps to code locations.",
        "produced_by": "phase6_wm_integration",
        "fields": {
            "blueprint_element": "Blueprint component reference",
            "info_need": "What this maps to",
            "matched_functions": "List of {qname, signature, relevance_priority}",
            "matched_datasets": "List of dataset IDs",
            "matched_hooks": "List of hook IDs",
            "matched_configs": "List of config parameter IDs",
            "matched_entry_points": "List of executable entry point paths selected as fallbacks or primary drivers",
            "executable_candidates": "Ranked list of real scripts/modules that can drive the experiment",
            "feasibility_report": "Per-blueprint executable strategy feasibility summary",
            "code_locations": "All code references",
        },
    },

    # ── Phase 7: script_planning (write_scripts) ────────────────────
    "script_plans": {
        "name": "script_plans",
        "key_field": "plan_id",
        "required": ["plan_id", "experiment_ref", "call_sequence"],
        "description": "Execution plan for each evaluation experiment: what code to call, in what order.",
        "produced_by": "phase7_script_planning",
        "fields": {
            "plan_id": "Unique plan ID, e.g. 'PLAN_001'",
            "experiment_ref": "Reference to evaluation plan experiment",
            "experiment_type": "main | auxiliary | ablation",
            "description": "What this script should do",
            "call_sequence": "Ordered list of {step, action, target, params} actions",
            "required_modules": "List of system modules to import",
            "required_hooks": "List of hook IDs to use",
            "required_configs": "List of config IDs to set",
            "required_datasets": "List of dataset IDs to load",
            "expected_metrics": "List of metric canonical_keys to collect",
            "entry_strategy": "direct_call | fork_entry | standalone",
            "feasibility": "{status, selected_candidates, blocked_reasons}",
            "execution_signature": "Stable signature used to detect duplicate executions",
            "status": "draft | reviewed | implemented | blocked",
        },
    },

    # ── Phase 8: script_generation ──────────────────────────────────
    "evaluation_scripts": {
        "name": "evaluation_scripts",
        "key_field": "script_id",
        "required": ["script_id", "plan_id", "source_code", "language"],
        "description": "Generated evaluation scripts with source code and dependencies.",
        "produced_by": "phase8_script_generation",
        "fields": {
            "script_id": "Unique script ID, e.g. 'SCRIPT_001'",
            "plan_id": "FK → script_plans.plan_id",
            "experiment_ref": "Which experiment this script implements",
            "script_type": "main | auxiliary | ablation",
            "source_code": "Complete script source",
            "language": "python 3.10",
            "entry_point": "Main function name within script",
            "line_count": "Number of lines",
            "dependencies": "{system_modules, external_packages, datasets, config_files}",
            "expected_output": "{format, schema, output_file}",
            "version": "Script version number",
            "previous_version": "Previous version ID",
            "change_log": "What changed from previous version",
            "status": "draft | generated | running | success | failed | fixed",
            "generation_info": "{model, tokens_used, attempts}",
        },
    },

    # ── Phase 9: script_execution ───────────────────────────────────
    "run_records": {
        "name": "run_records",
        "key_field": "run_id",
        "required": ["run_id", "script_id", "exit_code"],
        "description": "Execution records for each script run attempt.",
        "produced_by": "phase9_script_execution → phase11_script_repair",
        "fields": {
            "run_id": "Unique run ID, e.g. 'RUN_001'",
            "script_id": "FK → evaluation_scripts.script_id",
            "script_version": "Which version was run",
            "attempt_number": "Attempt counter",
            "timestamp": "ISO 8601 execution time",
            "runtime_seconds": "Wall clock duration",
            "exit_code": "Process exit code",
            "timeout": "Was the run terminated by timeout?",
            "stdout": "Captured stdout (truncated)",
            "stderr": "Captured stderr (truncated)",
            "stdout_file": "Path to full stdout",
            "stderr_file": "Path to full stderr",
            "output_files": "List of generated output files",
            "status": "success | failed | timeout | killed",
            "error_summary": "{error_type, error_message, error_line, traceback}",
        },
    },

    # ── Phase 10: error_diagnosis ───────────────────────────────────
    "error_diagnoses": {
        "name": "error_diagnoses",
        "key_field": "diagnosis_id",
        "required": ["diagnosis_id", "run_id", "error_type", "fix_strategy"],
        "description": "Error diagnosis results: root cause analysis and fix suggestions.",
        "produced_by": "phase10_error_diagnosis",
        "fields": {
            "diagnosis_id": "Unique diagnosis ID, e.g. 'DIAG_001'",
            "run_id": "FK → run_records.run_id",
            "script_id": "FK → evaluation_scripts.script_id",
            "error_type": "ImportError | SyntaxError | RuntimeError | ConfigError | DataError | Timeout",
            "error_category": "path_error | api_mismatch | config_missing | data_not_found | type_error | dependency_missing | logic_error | timeout",
            "root_cause": "One-line root cause explanation",
            "fix_strategy": "replace_import | add_sys_path | fix_api_call | add_config | fix_data_path | pip_install | rewrite_logic | increase_timeout",
            "fix_description": "Natural language fix explanation",
            "fixed_code_snippet": "The corrected code to apply",
            "target_file": "Repository file to patch when failure is inside evaluated source code",
            "target_line": "1-based line number to patch when known",
            "error_traceback": "Structured traceback propagated from run_records",
            "repair_skipped_reason": "Why a diagnosis was not applied",
            "confidence": "0.0-1.0 confidence score",
            "alternative_fixes": "List of alternative fix dicts",
            "applied": "Was this fix applied?",
            "fixed_script_version": "Version after applying fix",
        },
    },

    # ── Phase 12: results_extraction ────────────────────────────────
    "experiment_results": {
        "name": "experiment_results",
        "key_field": "result_id",
        "required": ["result_id", "experiment_ref", "metrics", "status"],
        "description": "Final structured experiment results extracted from successful script runs.",
        "produced_by": "phase12_results_extraction",
        "fields": {
            "result_id": "Unique result ID, e.g. 'RESULT_001'",
            "experiment_ref": "Which experiment this result corresponds to",
            "plan_id": "FK → script_plans.plan_id",
            "script_id": "FK → evaluation_scripts.script_id",
            "final_run_id": "FK → run_records.run_id (the successful run)",
            "metrics": "List of {metric_name, canonical_key, category, value, confidence_interval}",
            "result_files": "List of generated output file paths",
            "status": "final | partial | needs_review | failed | blocked",
            "validated": "Were the results validated?",
            "failed_reasons": "Failure summaries when no final result exists",
            "blocked_reasons": "Planning or feasibility blockers when no final result exists",
        },
    },

    # ── Phase 9: run_environment (singleton) ────────────────────────
    "run_environment": {
        "name": "run_environment",
        "key_field": "env_id",
        "required": ["env_id", "python_version", "code_root"],
        "description": "Runtime environment configuration for script execution. Singleton.",
        "produced_by": "phase9_script_execution (auto-detected)",
        "fields": {
            "env_id": "Singleton ID: 'ENV_001'",
            "python_version": "Python version string",
            "python_executable": "Path to Python executable",
            "code_root": "Root directory of system code",
            "data_roots": "List of dataset root paths",
            "venv_path": "Virtual environment path",
            "installed_packages": "List of installed packages",
            "sandbox_type": "subprocess | docker",
            "timeout_seconds": "Default timeout per script",
            "max_memory_mb": "Memory limit",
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
