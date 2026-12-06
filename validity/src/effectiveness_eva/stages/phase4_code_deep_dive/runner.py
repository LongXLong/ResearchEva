"""Phase 4 — code_deep_dive: deep analysis of critical functions.

Pipeline (deterministic + LLM for critical functions):
  1. Select critical/high-priority functions from code_functions.
  2. For each critical function: read full source, run deterministic extractors
     (config, dataflow, extensions), and optionally use LLM for deeper analysis.
  3. Analyze entry point scripts — call chains, CLI parameters, roles.
  4. Write experiment_hooks, config_parameters, entry_points to WM.
  5. Update code_functions with data_flow, config_deps, extension_points, raises.

Input:  code_functions, code_modules (from Phase 3/2), exploration_items (from Phase 1)
Output: experiment_hooks, config_parameters, entry_points in WM + augmented code_functions
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext
from effectiveness_eva.core.cli_params import extract_cli_parameters, required_without_defaults

from .config_extractor import extract_config_params
from .dataflow import trace_dataflow
from .extensions import detect_extension_points
from .prompts import (
    DEEP_DIVE_FUNCTION_SYSTEM,
    DEEP_DIVE_FUNCTION_USER,
    ENTRY_POINT_SYSTEM,
    ENTRY_POINT_USER,
)

# Maximum number of functions to send to LLM for deep analysis per batch
MAX_LLM_FUNCTIONS = 10
# Maximum characters of function source to send to LLM
MAX_FUNC_SOURCE_CHARS = 4000


def run_code_deep_dive(
    *,
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Run deep-dive analysis on critical functions."""
    code_functions = wm.get_collection("code_functions")
    code_modules = wm.get_collection("code_modules")
    exploration_items = wm.get_collection("exploration_items")

    # ── 1. Select critical/high-priority functions ──
    priority_funcs: list[tuple[str, dict]] = []
    for qname, func in code_functions.items():
        priority = func.get("priority", "low")
        status = func.get("exploration_status", "skeleton")
        if status == "skeleton" and priority in ("critical", "high"):
            priority_funcs.append((qname, func))
    priority_funcs.sort(key=lambda x: (
        0 if x[1].get("priority") == "critical" else 1,
        x[0],
    ))

    # ── 2. Deterministic extraction for all selected functions ──
    all_config_params: list[dict] = []
    all_extensions: list[dict] = []
    hook_counter = 0
    config_counter = 0

    for qname, func in priority_funcs:
        module_path = func["module"]
        if module_path not in code_modules:
            continue

        full_path = ctx.code_root / module_path
        if not full_path.exists():
            continue

        source = full_path.read_text(encoding="utf-8", errors="replace")
        func_name = qname.split(":")[-1]

        # Extract function source (needed for dataflow)
        func_source = _extract_func_source(source, func_name)
        if not func_source:
            continue

        # Config extraction
        config_params = extract_config_params(source, module_path)
        for cp in config_params:
            config_counter += 1
            cp_id = f"cfg_{config_counter:04d}"
            cp["id"] = cp_id
            cp["used_by"] = [qname]
            cp["impact_scope"] = cp.get("key", "")
            cp["related_blueprint"] = _find_related_blueprint(func, exploration_items)
            all_config_params.append(cp)

        # Data flow
        data_flow = trace_dataflow(func_source, qname, code_modules, code_functions)

        # Extension points
        ext_points = detect_extension_points(source, module_path)
        for ep in ext_points:
            hook_counter += 1
            ep["id"] = f"HOOK_{hook_counter:04d}"
            ep["related_blueprint"] = _find_related_blueprint(func, exploration_items)
            all_extensions.append(ep)

        # Update function with deterministic data
        wm.upsert("code_functions", qname, {
            "body": func_source[:MAX_FUNC_SOURCE_CHARS],
            "data_flow": data_flow,
            "config_deps": [
                {"key": cp["key"], "source_type": cp["source_type"], "source_file": cp["source_file"]}
                for cp in config_params
            ],
            "extension_points": [
                {"type": ep["type"], "description": ep["description"]}
                for ep in ext_points
            ],
            "exploration_status": "deep_dived",
        }, step="code_deep_dive", merge_strategy="recurse")

    # ── 3. LLM-based deep analysis for top critical functions ──
    llm = ctx.llm
    if llm is not None and priority_funcs:
        top_funcs = [f for f in priority_funcs if f[1].get("priority") == "critical"][:MAX_LLM_FUNCTIONS]
        if top_funcs:
            _run_llm_deep_analysis(llm, wm, top_funcs, ctx)

    # ── 4. Entry point analysis ──
    entry_points = _analyze_entry_points(wm, code_modules, ctx)
    for ep in entry_points:
        for param in ep.get("parameters", []) or []:
            if not isinstance(param, dict):
                continue
            config_counter += 1
            all_config_params.append({
                "id": f"cfg_{config_counter:04d}",
                "key": param.get("dest") or param.get("key"),
                "source_type": param.get("source_type", "argparse"),
                "source_file": ep.get("path", ""),
                "source_line": param.get("source_line", 0),
                "default_value": param.get("default"),
                "type": param.get("type", ""),
                "choices": param.get("choices", []),
                "required": param.get("required", False),
                "flags": param.get("flags", []),
                "used_by": [ep.get("function_qname") or ep.get("path", "")],
                "impact_scope": f"CLI parameter for {ep.get('path', '')}",
                "related_blueprint": [],
            })

    # ── 5. Write to WM ──
    for ep in all_extensions:
        wm.upsert("experiment_hooks", ep["id"], ep, step="code_deep_dive")

    for cp in all_config_params:
        wm.upsert("config_parameters", cp["id"], cp, step="code_deep_dive")

    for ep in entry_points:
        wm.upsert("entry_points", ep["path"], ep, step="code_deep_dive")

    # Update exploration items
    for item_id, item in exploration_items.items():
        matched_configs = []
        for cp in all_config_params:
            for rel in cp.get("related_blueprint", []):
                if rel == item_id:
                    matched_configs.append(cp["id"])
        if matched_configs:
            wm.upsert("exploration_items", item_id, {
                "matched_configs": matched_configs,
                "status": "deep_dived",
            }, step="code_deep_dive", merge_strategy="recurse")

    # Save output files
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "extensions.json").write_text(
        json.dumps(all_extensions, indent=2, ensure_ascii=False))
    (output_dir / "config_params.json").write_text(
        json.dumps(all_config_params, indent=2, ensure_ascii=False))
    (output_dir / "entry_points.json").write_text(
        json.dumps(entry_points, indent=2, ensure_ascii=False))

    # Save deep dive text for LLM consumption
    _save_deep_dive_text(output_dir, priority_funcs, all_extensions, all_config_params, entry_points)


def _extract_func_source(source: str, func_name: str) -> str:
    """Extract the source code of a function by name using AST."""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            return ast.unparse(node)
    return ""


def _run_llm_deep_analysis(
    llm,
    wm: WorkingMemory,
    top_funcs: list[tuple[str, dict]],
    ctx: PipelineContext,
) -> None:
    """Use LLM to deeply analyze critical functions."""

    # Build function text for prompt
    functions_text_parts = []
    for qname, func in top_funcs:
        body = func.get("body", "")
        if not body:
            continue
        # Truncate very long functions
        if len(body) > MAX_FUNC_SOURCE_CHARS:
            body = body[:MAX_FUNC_SOURCE_CHARS] + "\n# ... (truncated)"
        functions_text_parts.append(f"--- {qname} ---\n{body}\n")

    if not functions_text_parts:
        return

    functions_text = "\n".join(functions_text_parts)
    blueprint = _get_project_context(wm, ctx)
    project_name = blueprint.get("project_name", "Unknown")
    blueprint_goal = blueprint.get("intent", {}).get("one_liner", "")

    user_prompt = DEEP_DIVE_FUNCTION_USER.format(
        project_name=project_name,
        blueprint_goal=blueprint_goal,
        functions_text=functions_text,
    )

    llm.set_step("deep_dive_functions")
    try:
        response = llm.generate_json(
            system_prompt=DEEP_DIVE_FUNCTION_SYSTEM,
            user_prompt=user_prompt,
            temperature=0.2,
        )
    except Exception:
        return  # LLM failure is non-fatal for this phase

    analyses = response.get("analyses", [])
    for analysis in analyses:
        qname = analysis.get("qname", "")
        if qname and wm.get_node("code_functions", qname):
            wm.upsert("code_functions", qname, {
                "data_flow": analysis.get("data_flow", {}),
                "config_deps": analysis.get("config_deps", []),
                "extension_points": analysis.get("extension_points", []),
                "raises": analysis.get("raises", []),
            }, step="code_deep_dive_llm", merge_strategy="recurse")


def _analyze_entry_points(
    wm: WorkingMemory,
    code_modules: dict[str, dict],
    ctx: PipelineContext,
) -> list[dict]:
    """Analyze entry point scripts."""
    entry_points: list[dict] = []

    for mod_path, mod_info in code_modules.items():
        if mod_info.get("role") != "entry_point":
            continue

        full_path = ctx.code_root / mod_path
        if not full_path.exists():
            continue

        source = full_path.read_text(encoding="utf-8", errors="replace")

        params = extract_cli_parameters(full_path, source)
        required_params = required_without_defaults(params)
        required_runtime_inputs = _extract_required_runtime_inputs(source)
        runnability, runnability_reason = _classify_entry_runnability(
            mod_path, source, params, required_params, required_runtime_inputs
        )
        result_profile = _classify_entry_result_profile(mod_path, source)
        external_requirements = _detect_external_requirements(source)

        ep: dict = {
            "path": mod_path,
            "entry_type": _detect_entry_type(source),
            "role": _detect_entry_role(mod_path, source),
            "function_qname": _find_main_function(source, mod_path),
            "parameters": params,
            "required_parameters": required_params,
            "required_runtime_inputs": required_runtime_inputs,
            "runnability": runnability,
            "runnability_reason": runnability_reason,
            "result_capability": result_profile["capability"],
            "result_signals": result_profile["signals"],
            "result_signal_score": result_profile["score"],
            "required_artifacts": result_profile["required_artifacts"],
            "output_artifacts": result_profile["output_artifacts"],
            "execution_requirements": external_requirements,
            "call_chain": [],
            "description": f"Entry point: {mod_path}",
        }
        entry_points.append(ep)

    # Use LLM for deeper entry point analysis if available
    llm = ctx.llm
    if llm is not None and entry_points:
        _run_llm_entry_analysis(llm, entry_points, wm, ctx)

    return entry_points


def _detect_entry_type(source: str) -> str:
    """Detect the type of entry point."""
    if "if __name__" in source:
        return "if_name_main"
    if "@hydra.main" in source:
        return "decorated"
    if "def main" in source:
        return "main_fn"
    if "argparse" in source or "click" in source:
        return "cli_script"
    return "cli_script"


def _detect_entry_role(path: str, source: str) -> str:
    """Detect the role of an entry point."""
    path_lower = path.lower()
    source_lower = source.lower()

    if any(kw in path_lower for kw in ["train"]):
        return "train"
    if any(kw in path_lower for kw in ["eval", "test", "benchmark"]):
        return "eval"
    if any(kw in path_lower for kw in ["inference", "predict", "serve"]):
        return "inference"
    if any(kw in path_lower for kw in ["data", "preprocess", "prepare"]):
        return "data_prep"
    return "general"


def _find_main_function(source: str, module_path: str) -> str | None:
    """Find the main function in an entry point script."""
    import ast
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("main", "run", "train", "evaluate"):
            return f"{module_path}:{node.name}"
    return None


def _extract_cli_params(source: str) -> list[str]:
    """Extract CLI parameter names from argparse/click code."""
    import re
    params: list[str] = []
    # argparse: add_argument("--name", ...)
    for m in re.finditer(r'add_argument\(["\'](--?[A-Za-z0-9_-]+)["\']', source):
        params.append(m.group(1))
    # click: @click.option("--name")
    for m in re.finditer(r'@click\.\w+\(["\'](--?[A-Za-z0-9_-]+)["\']', source):
        params.append(m.group(1))
    return sorted(set(params))


def _extract_required_cli_params(source: str) -> list[str]:
    """Extract CLI parameters that appear to be required at runtime."""
    import re

    required: set[str] = set()

    for match in re.finditer(r"add_argument\((.*?)\)", source, flags=re.DOTALL):
        call = match.group(1)
        arg_match = re.search(r"['\"]([^'\"]+)['\"]", call)
        if not arg_match:
            continue
        arg_name = arg_match.group(1)
        is_option = arg_name.startswith("-")
        if "required=True" in call:
            required.add(arg_name)
        elif not is_option:
            nargs_match = re.search(r"nargs\s*=\s*['\"]([^'\"]+)['\"]", call)
            nargs = nargs_match.group(1) if nargs_match else None
            if nargs not in {"?", "*"} and "default=" not in call:
                required.add(arg_name)

    for match in re.finditer(r"@click\.(?:option|argument)\((.*?)\)", source, flags=re.DOTALL):
        call = match.group(1)
        arg_match = re.search(r"['\"]([^'\"]+)['\"]", call)
        if not arg_match:
            continue
        arg_name = arg_match.group(1)
        if "@click.argument" in match.group(0) or "required=True" in call:
            required.add(arg_name)

    return sorted(required)


def _classify_entry_runnability(
    path: str,
    source: str,
    params: list[str],
    required_params: list[str],
    required_runtime_inputs: list[str] | None = None,
) -> tuple[str, str]:
    """Classify whether an entry point can be run without external setup."""
    path_lower = path.lower()
    name = Path(path_lower).name
    source_lower = source.lower()
    required_runtime_inputs = required_runtime_inputs or []

    if _is_test_fixture_entry(path, source):
        return "test_fixture", "test or fixture file, not an experiment runner"
    if required_runtime_inputs:
        return "requires_inputs", "required runtime inputs/configuration detected"
    if required_params:
        return "requires_inputs", "required CLI parameters detected"
    if name in {"__main__.py", "cli.py"}:
        return "framework_cli", "package command dispatcher"
    if any(token in path_lower for token in ["server", "service", "daemon"]):
        return "requires_inputs", "long-running service entry point"
    if params and not any(token in path_lower for token in ["train", "eval", "test", "benchmark", "predict"]):
        return "self_contained", "CLI parameters have defaults or are optional"
    return "self_contained", "no required CLI parameters detected"


def _is_test_fixture_entry(path: str, source: str) -> bool:
    """Return true for tests, fixtures, and sample failure scripts.

    Test files can be useful evidence, but they are not experiment runners.
    Letting them into executable_candidates causes the pipeline to validate a
    unit test instead of running the paper evaluation.
    """
    path_lower = path.replace("\\", "/").lower()
    name = Path(path_lower).name
    source_lower = source.lower()

    if path_lower.startswith(("tests/", "test/")) or "/tests/" in path_lower or "/test/" in path_lower:
        return True
    if name == "conftest.py" or name.startswith("test_") or name.endswith("_test.py"):
        return True
    if any(token in path_lower for token in ("/fixtures/", "/fixture/", "/test_data/", "/tests_data/")):
        return True
    test_signals = (
        "import pytest",
        "from pytest",
        "import unittest",
        "unittest.testcase",
        "def test_",
        "@pytest.",
    )
    return any(signal in source_lower for signal in test_signals)


def _extract_required_runtime_inputs(source: str) -> list[str]:
    """Detect non-argparse runtime inputs required by modern config CLIs."""
    import re

    required: set[str] = set()
    source_lower = source.lower()

    # Pydantic/BaseSettings command-line apps often expose required fields
    # through ConfigHelper/BasicCLI instead of argparse.add_argument.
    if "basesettings" in source_lower or "basiccli(" in source_lower:
        for match in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:[^=\n]+Field\(", source, flags=re.MULTILINE):
            field_name = match.group(1)
            line = source[match.start(): source.find("\n", match.start())]
            if "default=" not in line and "default_factory=" not in line:
                required.add(field_name)
        for known in ("agent", "instances", "problem_statement", "env.repo", "model.name"):
            if known in source_lower:
                required.add(known)

    if "load_dataset(" in source and any(token in source_lower for token in ("dataset_name", "split", "subset")):
        required.add("dataset")

    if "docker" in source_lower and any(token in source_lower for token in ("image", "deployment", "container")):
        required.add("docker_runtime")

    if any(token in source_lower for token in ("api_key", "agent.model.name", "openai", "anthropic", "litellm")):
        required.add("llm_api_config")

    return sorted(required)


def _has_cli_arguments(source: str) -> bool:
    return "argparse" in source or "click" in source or "parse_args" in source or "arg_parser" in source


def _classify_entry_result_profile(path: str, source: str) -> dict:
    """Detect whether an entry point is likely to produce evaluation results.

    Runnable scripts are not always evaluation drivers. UI demos, progress-bar
    checks, interactive fixtures, and smoke tests can exit successfully without
    producing metrics. Downstream planning should prefer scripts that either
    emit metric-like JSON/text or write result artifacts.
    """
    path_lower = path.lower()
    source_lower = source.lower()
    signals: list[str] = []
    required_artifacts: list[str] = []
    output_artifacts: list[str] = []
    score = 0

    if _is_test_fixture_entry(path, source):
        return {
            "capability": "test_fixture",
            "signals": ["test_fixture"],
            "score": -12,
            "required_artifacts": [],
            "output_artifacts": [],
        }

    metric_terms = (
        "metric",
        "metrics",
        "accuracy",
        "acc",
        "loss",
        "f1",
        "auc",
        "precision",
        "recall",
        "resolve_rate",
        "pass_rate",
        "success_rate",
        "avg_time",
        "runtime",
        "cost",
        "score",
        "summary",
        "stats",
    )
    artifact_terms = (
        "json.dump",
        "json.dumps",
        ".to_json",
        ".to_csv",
        "write_text",
        "csv.writer",
        "dump(",
        "save(",
    )
    result_files = (
        "metrics.json",
        "results.json",
        "result.json",
        "summary.json",
        "stats.json",
        "preds.json",
        ".csv",
        ".jsonl",
    )
    posthoc_terms = (
        ".traj",
        "*.traj",
        ".pred",
        "preds.json",
        "trajectory",
        "trajectories",
        "existing results",
    )
    demo_terms = (
        "rich_test",
        "demo",
        "progress",
        "live",
        "spinner",
        "interactive",
        "_dummy",
        "example",
        "fixture",
        "smoke",
        "visual",
    )

    metric_hits = [term for term in metric_terms if term in source_lower or term in path_lower]
    if metric_hits:
        signals.append("metric_terms:" + ",".join(metric_hits[:5]))
        score += min(len(metric_hits), 6)

    artifact_hits = [term for term in artifact_terms if term in source_lower]
    if artifact_hits:
        signals.append("artifact_writes:" + ",".join(artifact_hits[:5]))
        score += min(len(artifact_hits), 4)

    file_hits = [term for term in result_files if term in source_lower]
    if file_hits:
        signals.append("result_files:" + ",".join(file_hits[:5]))
        score += min(len(file_hits) * 2, 6)
        output_artifacts.extend(file_hits[:5])

    posthoc_hits = [term for term in posthoc_terms if term in source_lower]
    if posthoc_hits:
        signals.append("post_hoc_inputs:" + ",".join(posthoc_hits[:5]))
        score -= 4
        if ".traj" in source_lower or "*.traj" in source_lower:
            required_artifacts.append("*.traj")
        if ".pred" in source_lower or "preds.json" in source_lower:
            required_artifacts.append("*.pred/preds.json")

    if any(term in path_lower for term in ("eval", "evaluate", "benchmark", "quick_stats")):
        signals.append("result_like_path")
        score += 2

    demo_hits = [term for term in demo_terms if term in path_lower or term in source_lower]
    if demo_hits:
        signals.append("demo_or_logging:" + ",".join(demo_hits[:5]))
        score -= min(len(demo_hits) * 2, 8)

    if "rich." in source_lower or "from rich" in source_lower or "rich import" in source_lower:
        signals.append("rich_logging_ui")
        score -= 3

    has_cli = _has_cli_arguments(source)
    is_self_contained = not required_artifacts and not any(
        term in source_lower for term in ("required_artifacts", "requires_inputs")
    )

    if required_artifacts:
        capability = "post_hoc_analyzer"
    elif score >= 4:
        capability = "produces_metrics"
    elif score >= 1:
        capability = "produces_artifacts"
    elif has_cli and is_self_contained:
        capability = "produces_artifacts"
        signals.append("standalone_cli_entry")
        score = max(score, 1)
    elif score <= -3:
        capability = "demo_or_logging"
    else:
        capability = "unknown"

    return {
        "capability": capability,
        "signals": signals,
        "score": score,
        "required_artifacts": sorted(set(required_artifacts)),
        "output_artifacts": sorted(set(output_artifacts)),
    }


def _detect_external_requirements(source: str) -> dict:
    """Detect common external prerequisites needed by an entry point."""
    import re

    source_lower = source.lower()
    self_provided_env = set(
        match.group(1)
        for match in re.finditer(r"os\.environ\[['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\]\s*=", source)
    )
    required_env = sorted(set(
        match.group(1)
        for match in re.finditer(r"os\.environ\[['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\]", source)
    ) - self_provided_env)
    optional_env = sorted(set(
        match.group(1)
        for match in re.finditer(r"os\.environ\.get\(['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]", source)
    ))
    missing_env = [name for name in required_env if not os.environ.get(name)]

    services: list[str] = []
    if any(term in source_lower for term in ("openai", "anthropic", "litellm", "api_key", "api key")):
        services.append("llm_api")
    if any(term in source_lower for term in ("requests.", "httpx.", "aiohttp", "urllib.request")):
        services.append("network")
    if "docker" in source_lower:
        services.append("docker")
    if any(term in source_lower for term in ("cuda", "gpu", "torch.device")):
        services.append("accelerator")
    if any(term in source_lower for term in ("subprocess.run", "subprocess.call", "popen(")):
        services.append("subprocess")

    return {
        "required_env_vars": required_env,
        "optional_env_vars": optional_env,
        "missing_required_env_vars": missing_env,
        "external_services": sorted(set(services)),
    }


def _run_llm_entry_analysis(
    llm,
    entry_points: list[dict],
    wm: WorkingMemory,
    ctx: PipelineContext,
) -> None:
    """Use LLM to analyze entry points (call chains, roles)."""
    blueprint = _get_project_context(wm, ctx)
    project_name = blueprint.get("project_name", "Unknown")
    blueprint_goal = blueprint.get("intent", {}).get("one_liner", "")

    entry_text_parts = []
    for ep in entry_points[:5]:  # Limit to 5
        ep_path = ep["path"]
        full_path = ctx.code_root / ep_path
        if not full_path.exists():
            continue
        source = full_path.read_text(encoding="utf-8", errors="replace")
        # Truncate if too long
        if len(source) > 3000:
            source = source[:3000] + "\n# ... (truncated)"
        entry_text_parts.append(f"--- {ep_path} ---\n{source}\n")

    if not entry_text_parts:
        return

    user_prompt = ENTRY_POINT_USER.format(
        project_name=project_name,
        blueprint_goal=blueprint_goal,
        entry_points_text="\n".join(entry_text_parts),
    )

    llm.set_step("deep_dive_entries")
    try:
        response = llm.generate_json(
            system_prompt=ENTRY_POINT_SYSTEM,
            user_prompt=user_prompt,
            temperature=0.2,
            max_tokens=4096,
        )
    except Exception:
        return

    # Merge LLM results back
    llm_entries = response.get("entry_points", [])
    for le in llm_entries:
        le_path = le.get("path", "")
        for ep in entry_points:
            if ep["path"] == le_path:
                ep["entry_type"] = le.get("entry_type", ep["entry_type"])
                ep["role"] = le.get("role", ep["role"])
                ep["function_qname"] = le.get("function_qname", ep["function_qname"])
                ep["call_chain"] = le.get("call_chain", [])
                ep["description"] = le.get("description", ep["description"])
                break


def _find_related_blueprint(func: dict, exploration_items: dict) -> list[str]:
    """Find blueprint item IDs that this function relates to."""
    related = []
    for rel in func.get("blueprint_relevance", []):
        related.append(rel.get("info_need_id", ""))
    return [r for r in related if r]


def _get_project_context(wm: WorkingMemory, ctx: PipelineContext) -> dict:
    """Build project context dict from WM evaluation_plan (replaces reading blueprint file)."""
    eval_plan = wm.get_node("evaluation_plan", "proposal-evaluation-plan-v1") or {}
    return {
        "project_name": ctx.code_root.name,
        "intent": {
            "one_liner": eval_plan.get("proposal_text", "")[:200],
        },
    }


def _save_deep_dive_text(
    output_dir: Path,
    priority_funcs: list,
    extensions: list[dict],
    config_params: list[dict],
    entry_points: list[dict],
) -> None:
    """Save a human-readable deep dive summary for LLM consumption."""
    lines: list[str] = []
    lines.append("=" * 70)
    lines.append("CODE DEEP DIVE SUMMARY")
    lines.append("=" * 70)

    lines.append(f"\n## Critical Functions Analyzed: {len(priority_funcs)}")
    for qname, func in priority_funcs[:20]:
        bp_rel = func.get("blueprint_relevance", [])
        bp_ids = [r.get("info_need_id", "") for r in bp_rel]
        lines.append(f"  - {qname}  [Blueprint: {', '.join(bp_ids) if bp_ids else 'none'}]")

    lines.append(f"\n## Extension Points Detected: {len(extensions)}")
    for ep in extensions[:20]:
        lines.append(f"  [{ep['type']}] {ep['name']} @ {ep['location']}")
        lines.append(f"    {ep['description']}")

    lines.append(f"\n## Config Parameters Detected: {len(config_params)}")
    for cp in config_params[:20]:
        lines.append(f"  [{cp['source_type']}] {cp['key']} = {cp.get('default_value', '?')}")

    lines.append(f"\n## Entry Points: {len(entry_points)}")
    for ep in entry_points:
        lines.append(f"  [{ep['role']}] {ep['path']} ({ep['entry_type']})")

    (output_dir / "deep_dive_summary.txt").write_text("\n".join(lines), encoding="utf-8")
