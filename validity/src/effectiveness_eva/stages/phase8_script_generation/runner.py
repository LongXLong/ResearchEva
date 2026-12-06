"""Phase 8: Script generation — generate evaluation scripts (LLM).

Converts each script_plan into executable Python source code.

Input:  script_plans, bp_code_map, experiment_hooks, config_parameters, entry_points
Output: evaluation_scripts in WM + .py files on disk
"""

from __future__ import annotations

import json
import logging
import re
import shlex
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext
from effectiveness_eva.core.execution_filter import is_safe_experiment_entry_path
from effectiveness_eva.core.script_contract import validate_generated_script
from effectiveness_eva.core.cli_params import extract_cli_parameters
from effectiveness_eva.core.metrics import EMBEDDED_METRIC_PARSER_SOURCE

logger = logging.getLogger(__name__)


def run_script_generation(
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Generate evaluation scripts from execution plans."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plans = wm.get_collection("script_plans")
    if not plans:
        logger.warning("[phase8_script_generation] no script plans found")
        return

    scripts_generated = 0

    for plan_id, plan in sorted(plans.items()):
        if plan.get("status") in {"implemented", "deferred"}:
            continue
        if plan.get("status") == "blocked" or plan.get("entry_strategy") == "blocked":
            logger.info(
                "[phase8_script_generation] skipping blocked plan %s: %s",
                plan_id,
                plan.get("feasibility", {}),
            )
            continue

        unsafe_reason = _unsafe_plan_reason(wm, plan)
        if unsafe_reason:
            logger.info(
                "[phase8_script_generation] blocking unsafe plan %s before generation: %s",
                plan_id,
                unsafe_reason,
            )
            wm.upsert(
                "script_plans",
                plan_id,
                {
                    "status": "blocked",
                    "entry_strategy": "blocked",
                    "feasibility": {
                        "status": "blocked",
                        "selected_candidates": [],
                        "blocked_reasons": [{"reason": unsafe_reason, "candidate": {}}],
                    },
                },
                step="script_generation",
            )
            continue

        script_id = f"SCRIPT_{plan_id.replace('PLAN_', '')}"

        generation_model = "deterministic"
        if _should_use_deterministic_harness(plan):
            source_code = _generate_deterministic(wm, ctx, plan)
        elif plan.get("entry_strategy") == "custom_entry":
            source_code, generation_model = _generate_custom_experiment(wm, ctx, plan)
        elif ctx.llm is not None:
            ctx.llm.set_step(f"phase8_{plan_id}")
            source_code = _generate_with_llm(wm, ctx, plan)
            generation_model = ctx.llm.model
        else:
            source_code = _generate_deterministic(wm, ctx, plan)

        if not source_code:
            logger.warning("[phase8_script_generation] failed to generate script for %s", plan_id)
            continue
        source_code = _auto_fix_contract(source_code)
        contract_issues = validate_generated_script(source_code, plan)
        if contract_issues:
            logger.info(
                "[phase8_script_generation] script for %s failed final contract check: %s",
                plan_id,
                "; ".join(contract_issues),
            )
            continue

        # Write script to disk
        script_path = output_dir / f"{script_id.lower()}.py"
        script_path.write_text(source_code, encoding="utf-8")

        # Determine entry point function name
        entry_point = _find_entry_point(source_code)

        script_node = {
            "script_id": script_id,
            "plan_id": plan_id,
            "experiment_ref": plan.get("experiment_ref", ""),
            "script_type": plan.get("experiment_type", "main"),
            "source_code": source_code,
            "language": "python 3.10",
            "entry_point": entry_point,
            "line_count": len(source_code.splitlines()),
            "dependencies": {
                "system_modules": plan.get("required_modules", []),
                "external_packages": [],
                "datasets": plan.get("required_datasets", []),
                "config_files": [],
            },
            "expected_output": {"format": "json", "schema": "metrics", "output_file": f"{script_id.lower()}_output.json"},
            "version": "1",
            "previous_version": "",
            "change_log": "Initial generation",
            "status": "generated",
            "generation_info": {
                "model": generation_model,
                "tokens_used": 0,
                "attempts": 1,
            },
        }

        wm.upsert("evaluation_scripts", script_id, script_node, step="script_generation")
        scripts_generated += 1

        # Mark plan as implemented
        wm.upsert("script_plans", plan_id, {"status": "implemented"}, step="script_generation")

    (output_dir / "evaluation_scripts.json").write_text(
        json.dumps(list(wm.get_collection("evaluation_scripts").values()), indent=2, ensure_ascii=False, default=str),
    )

    logger.info("[phase8_script_generation] generated %d scripts", scripts_generated)


def _unsafe_plan_reason(wm: WorkingMemory, plan: dict) -> str:
    """Reject plans that try to fork non-entry/support targets before script generation."""
    if plan.get("entry_strategy") not in {"fork_entry", "custom_entry"}:
        return ""
    entry_points = wm.get_collection("entry_points")
    has_run_entry = False
    for step in plan.get("call_sequence", []) or []:
        if step.get("action") not in {"run_entry_point", "run_custom_experiment"}:
            continue
        has_run_entry = True
        target = str(step.get("target", ""))
        if target not in entry_points:
            return f"run_entry_point target is not a discovered entry point: {target}"
        if not is_safe_experiment_entry_path(target):
            return f"run_entry_point target is support/library code: {target}"
        ep = entry_points.get(target, {}) or {}
        if ep.get("runnability") != "self_contained":
            return f"entry point is not self-contained: {target}"
        bound = _bound_cli_names_for_plan(plan)
        required = [param for param in (ep.get("required_parameters") or []) if _compact(param) not in bound]
        if required or ep.get("required_runtime_inputs") or ep.get("required_artifacts"):
            return f"entry point requires unavailable inputs/artifacts: {target}"
        missing_env = (ep.get("execution_requirements", {}) or {}).get("missing_required_env_vars", []) or []
        if missing_env:
            return f"entry point is missing required environment variables: {target}"
        if ep.get("result_capability") not in {"produces_metrics", "produces_artifacts"}:
            return f"entry point cannot produce evaluation results: {target}"
    if not has_run_entry:
        return "fork_entry plan has no run_entry_point action"
    return ""


def _bound_cli_names_for_plan(plan: dict) -> set[str]:
    bound: set[str] = set()
    for step in plan.get("call_sequence", []) or []:
        params = step.get("params", {}) if isinstance(step.get("params", {}), dict) else {}
        for key in (params.get("parameter_bindings", {}) or {}):
            bound.add(_compact(key))
        args = params.get("args", []) or []
        for idx, arg in enumerate(args):
            if isinstance(arg, str) and arg.startswith("-"):
                bound.add(_compact(arg))
                if idx + 1 < len(args):
                    bound.add(_compact(arg.lstrip("-")))
    return bound


def _compact(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _should_use_deterministic_harness(plan: dict) -> bool:
    """Use the shared entry-point wrapper for plans that fork existing runners.

    LLM-generated fork-entry scripts repeatedly drift into custom metric
    parsers, hard-coded output phrases, or incomplete subprocess handling. For
    this class of plan the task is not creative code generation; it is a
    stable execution harness around an already-discovered entry point.
    """
    if plan.get("entry_strategy") == "fork_entry":
        return True
    return any(
        step.get("action") == "run_entry_point"
        for step in plan.get("call_sequence", []) or []
    )


def _generate_custom_experiment(wm: WorkingMemory, ctx: PipelineContext, plan: dict) -> tuple[str, str]:
    """Generate a parameter-aware wrapper when no CLI can carry plan bindings."""
    deterministic = _auto_fix_contract(_generate_custom_deterministic(wm, ctx, plan))
    if deterministic and not validate_generated_script(deterministic, plan):
        return deterministic, "deterministic_custom"
    if ctx.llm is not None:
        source = _generate_custom_with_llm(wm, ctx, plan)
        source = _auto_fix_contract(source)
        if source and not validate_generated_script(source, plan):
            return source, ctx.llm.model
    return deterministic, "deterministic_custom"


def _generate_custom_with_llm(wm: WorkingMemory, ctx: PipelineContext, plan: dict) -> str:
    """Ask the LLM for a direct API wrapper using only discovered repository code."""
    custom_step = _custom_step(plan)
    target = custom_step.get("target", "")
    target_path = ctx.code_root / target
    source_excerpt = ""
    if target_path.exists() and target_path.is_file():
        source_excerpt = target_path.read_text(encoding="utf-8", errors="replace")[:6000]
    code_functions = wm.get_collection("code_functions")
    target_functions = [
        {"qname": qname, "parameters": func.get("parameters", []), "module": func.get("module", "")}
        for qname, func in code_functions.items()
        if func.get("module") == target
    ][:20]
    matched_functions = (custom_step.get("params", {}) or {}).get("matched_functions", []) or []
    bindings = (custom_step.get("params", {}) or {}).get("parameter_bindings", {}) or plan.get("parameter_bindings", {})

    system_prompt = (
        "You generate robust Python evaluation wrappers for existing repositories. "
        "Use discovered functions and parameters. Do not invent project APIs. "
        "Return only complete Python source code."
    )
    user_prompt = f"""Generate a Python script for this parameterized experiment.

The repository has an executable/example file, but the experiment parameters cannot be passed through CLI args.
Build a direct API wrapper around functions in the target module or matched functions.

Plan:
{json.dumps(plan, indent=2, ensure_ascii=False)}

Target module path: {target}
Parameter bindings that MUST affect execution if semantically possible:
{json.dumps(bindings, indent=2, ensure_ascii=False)}

Functions discovered in target module:
{json.dumps(target_functions, indent=2, ensure_ascii=False)}

Matched functions from code mapping:
{json.dumps(matched_functions, indent=2, ensure_ascii=False)}

Target source excerpt:
{source_excerpt}

Requirements:
- The script must define main() and call it.
- Add sys.path.insert(0, CODE_ROOT).
- Add os.chdir(str(CODE_ROOT / Path(TARGET).parent)) BEFORE calling any functions from the target module, so relative paths (like ../data/) resolve correctly.
- Prefer importlib.util.spec_from_file_location to load target .py files.
- Do not run the target script as a subprocess unless no direct function path exists.
- Use parameter bindings to choose functions, arguments, loop counts, seeds, dimensions, model/acquisition choices, or other available knobs.
- Print one final JSON object with status, experiment, metrics, and optional details.
- Metrics must be real numeric values from function returns, printed output parsing, or computed comparisons; do not fabricate zero or placeholder metrics.
- If only partial metrics are possible, report status="partial_success".
- On failure, print JSON status="error" and exit non-zero.
- Do NOT use colorama, termcolor, rich, tqdm, or ANY library that produces ANSI color codes. All printed output must be plain text.
- Do NOT print progress bars, colored headers, or decorative console output — only print the final JSON result.
- Code root: {ctx.code_root}
"""
    try:
        ctx.llm.set_step(f"phase8_custom_{plan.get('plan_id', '')}")
        return _clean_source(ctx.llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=5000,
        ))
    except Exception as exc:
        logger.warning("[phase8_script_generation] custom LLM generation failed: %s", exc)
        return ""


def _generate_custom_deterministic(wm: WorkingMemory, ctx: PipelineContext, plan: dict) -> str:
    """Generic dynamic function-calling harness for custom_entry plans."""
    custom_step = _custom_step(plan)
    target = custom_step.get("target", "")
    params = custom_step.get("params", {}) or {}
    bindings = params.get("parameter_bindings", {}) or plan.get("parameter_bindings", {}) or {}
    matched_functions = params.get("matched_functions", []) or []
    function_names = _custom_function_names(wm, target, matched_functions)
    metrics = [str(metric) for metric in plan.get("expected_metrics", []) if str(metric).strip()]
    return f'''"""Auto-generated parameterized evaluation script."""
import contextlib
import importlib.util
import inspect
import io
import json
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, r"{ctx.code_root}")
CODE_ROOT = Path(r"{ctx.code_root}")
TARGET = {json.dumps(target)}
os.chdir(str(CODE_ROOT / Path(TARGET).parent))

_PRELOAD = "import runpy, sys\\ntry:\\n import torch\\n _o=torch.load\\n def _pl(*a,**kw):\\n  kw.setdefault('weights_only',False)\\n  return _o(*a,**kw)\\n torch.load=_pl\\nexcept ImportError:\\n pass\\n_target=sys.argv.pop(1)\\nrunpy.run_path(_target, run_name='__main__')"

def _subprocess_env():
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONWARNINGS", "ignore")
    env.setdefault("MPLBACKEND", "Agg")
    existing = env.get("PYTHONPATH", "")
    paths = [str(CODE_ROOT)]
    for p in sys.path:
        if p and p not in ("", ".") and str(CODE_ROOT) not in (p, str(Path(p).resolve())):
            paths.append(p)
    if existing:
        for part in existing.split(os.pathsep):
            if part and part not in paths:
                paths.append(part)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env
FUNCTION_NAMES = {json.dumps(function_names, ensure_ascii=False)}
PARAMETER_BINDINGS = {json.dumps(bindings, ensure_ascii=False)}
EXPECTED_METRICS = {json.dumps(metrics, ensure_ascii=False)}

{EMBEDDED_METRIC_PARSER_SOURCE}

def _compact(value):
    return re.sub(r"[\\W_]+", "", str(value or "").casefold(), flags=re.UNICODE)

def _coerce(value):
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {{"true", "false"}}:
            return text.lower() == "true"
        try:
            return int(text)
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return value
    return value

def _load_module(path):
    module_path = CODE_ROOT / path
    module_name = "eval_target_" + _compact(path)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load target module {{path}}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

def _maybe_data(module):
    if hasattr(module, "get_data") and callable(module.get_data):
        return module.get_data()
    return None

def _binding_for(name):
    wanted = _compact(name)
    if not wanted:
        return None, False
    for key, value in PARAMETER_BINDINGS.items():
        candidate = _compact(key)
        if not candidate:
            continue
        if candidate == wanted:
            return _coerce(value), True
        if min(len(wanted), len(candidate)) >= 3 and (wanted in candidate or candidate in wanted):
            return _coerce(value), True
    return None, False

def _build_kwargs(fn, data):
    signature = inspect.signature(fn)
    kwargs = {{}}
    for name, param in signature.parameters.items():
        value, found = _binding_for(name)
        if found:
            kwargs[name] = value
            continue
        lname = name.lower()
        if data is not None and isinstance(data, tuple) and len(data) >= 2:
            if lname in {{"data", "x", "features", "inputs"}}:
                kwargs[name] = data[0]
                continue
            if lname in {{"targets", "target", "y", "labels"}}:
                kwargs[name] = data[1]
                continue
        if param.default is not inspect._empty:
            continue
        return None
    return kwargs

def _numeric_metrics(name, value):
    if isinstance(value, bool):
        return {{}}
    if isinstance(value, (int, float)):
        return {{name + "_result": float(value)}}
    if isinstance(value, dict):
        parsed = {{}}
        for key, item in value.items():
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                parsed[str(key)] = float(item)
        return parsed
    return {{}}

def _json_safe(value):
    if isinstance(value, dict):
        return {{str(key): _json_safe(item) for key, item in value.items()}}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    return repr(value)

def main():
    results = {{"status": "success", "experiment": {json.dumps(plan.get("experiment_ref", ""))}, "metrics": {{}}, "parameter_bindings": PARAMETER_BINDINGS}}
    try:
        module = _load_module(TARGET)
        data = _maybe_data(module)
        traces = []
        for name in FUNCTION_NAMES:
            fn = getattr(module, name, None)
            if not callable(fn):
                continue
            kwargs = _build_kwargs(fn, data)
            if kwargs is None:
                continue
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                value = fn(**kwargs)
            text = stdout.getvalue() + "\\n" + stderr.getvalue()
            parsed = _parse_metrics(text, EXPECTED_METRICS)
            parsed.update({{k: v for k, v in _numeric_metrics(name, value).items() if k not in parsed}})
            traces.append({{"function": name, "kwargs": kwargs, "parsed": parsed, "stdout_tail": text[-1000:]}})
            if parsed:
                results["metrics"].update(parsed)
        if not results["metrics"]:
            cmd = [sys.executable, "-c", _PRELOAD, str(CODE_ROOT / TARGET)]
            completed = subprocess.run(cmd, cwd=str(Path(CODE_ROOT / TARGET).parent), env=_subprocess_env(), text=True, capture_output=True, timeout=300)
            text = (completed.stdout or "") + "\\n" + (completed.stderr or "")
            fallback_parsed = _parse_metrics(text, EXPECTED_METRICS)
            if fallback_parsed:
                results["metrics"].update(fallback_parsed)
                results.setdefault("fallback", "subprocess")
                if completed.returncode != 0:
                    results["status"] = "partial_success"
                    results["warning"] = f"Subprocess exited with code {{completed.returncode}}"
                results["stdout_tail"] = text[-4000:]
                results["stderr_tail"] = (completed.stderr or "")[-4000:]
        if not results["metrics"]:
            results["status"] = "error"
            results["error"] = "No satisfiable target function produced metrics"
            results["traces"] = traces[-5:]
            print(json.dumps(_json_safe(results), ensure_ascii=False))
            sys.exit(1)
        results["traces"] = traces[-5:]
        print(json.dumps(_json_safe(results), ensure_ascii=False))
    except Exception as exc:
        results["status"] = "error"
        results["error"] = str(exc)
        results["traceback"] = traceback.format_exc()[-3000:]
        print(json.dumps(_json_safe(results), ensure_ascii=False))
        sys.exit(1)

if __name__ == "__main__":
    main()
'''


def _custom_step(plan: dict) -> dict:
    for step in plan.get("call_sequence", []) or []:
        if step.get("action") == "run_custom_experiment":
            return step
    return {}


def _custom_function_names(wm: WorkingMemory, target: str, matched_functions: list[dict]) -> list[str]:
    names: list[str] = []
    for item in matched_functions or []:
        qname = str(item.get("qname", ""))
        if ":" in qname and qname.split(":", 1)[0] == target:
            names.append(qname.rsplit(":", 1)[-1])
    for qname, func in wm.get_collection("code_functions").items():
        if func.get("module") == target:
            names.append(str(func.get("name") or qname.rsplit(":", 1)[-1]))
    preferred = []
    for name in names:
        lowered = name.lower()
        rank = 0
        if any(token in lowered for token in ("run", "main", "optimize", "train", "eval", "test", "benchmark", "maximize", "minimize", "fit", "predict", "forward", "suggest", "probe")):
            rank += 3
        if lowered == "__init__":
            rank += 4
        elif lowered.startswith("_"):
            rank -= 2
        preferred.append((rank, name))
    preferred.sort(reverse=True)
    deduped = []
    for _, name in preferred:
        if name and name not in deduped:
            deduped.append(name)
    return deduped[:12]


def _auto_fix_contract(source: str) -> str:
    if not source:
        return source
    # Keep this intentionally narrow. Regex cannot safely rewrite nested Python
    # calls such as subprocess.run([... str(CODE_ROOT) ...]).
    return re.sub(r",?\s*check\s*=\s*True", "", source)


def _generate_with_llm(wm: WorkingMemory, ctx: PipelineContext, plan: dict) -> str:
    """Use LLM to generate evaluation script source code."""
    hooks = wm.get_collection("experiment_hooks")
    configs = wm.get_collection("config_parameters")
    datasets = wm.get_collection("dataset_specs")
    entry_points = wm.get_collection("entry_points")
    code_modules = wm.get_collection("code_modules")

    # Gather context for relevant hooks
    hook_context = []
    for h_id in plan.get("required_hooks", [])[:10]:
        hook = hooks.get(h_id, {})
        if hook:
            hook_context.append({
                "id": h_id,
                "type": hook.get("type", "?"),
                "location": hook.get("location", "?"),
                "access_pattern": hook.get("access_pattern", "")[:300],
            })

    # Gather relevant configs
    config_context = []
    for c_id in plan.get("required_configs", [])[:10]:
        cfg = configs.get(c_id, {})
        if cfg:
            config_context.append({
                "id": c_id,
                "key": cfg.get("key", "?"),
                "source_type": cfg.get("source_type", "?"),
                "default_value": cfg.get("default_value", "?"),
            })

    entry_context = []
    for step in plan.get("call_sequence", []) or []:
        if step.get("action") != "run_entry_point":
            continue
        path = step.get("target", "")
        if not path or path not in entry_points:
            continue
        ep = entry_points[path]
        params_detail = []
        for p in ep.get("parameters", []) or []:
            params_detail.append({
                "flags": p.get("flags", []),
                "dest": p.get("dest", ""),
                "type": p.get("type", ""),
                "choices": p.get("choices", []) or [],
                "default": p.get("default"),
                "required": p.get("required", False),
            })
        entry_context.append({
            "path": path,
            "parameters": params_detail,
            "working_dir": str(_recommended_entry_cwd(ctx.code_root, path)),
            "description": ep.get("description", "")[:200],
            "result_capability": ep.get("result_capability", ""),
        })

    system_prompt = (
        "You are a Python expert generating evaluation scripts. "
        "These scripts call EXISTING code APIs — they do NOT implement new algorithms. "
        "Generate clean, executable Python code. Return ONLY the source code, no markdown. "
        "Never invent project modules or APIs that are not listed in the plan context."
    )

    hook_text = ""
    if hook_context:
        hook_text = f"\nAVAILABLE HOOKS:\n{json.dumps(hook_context, indent=2)}\n"

    config_text = ""
    if config_context:
        config_text = f"\nCONFIGURABLE PARAMETERS:\n{json.dumps(config_context, indent=2)}\n"

    user_prompt = f"""Generate a Python evaluation script based on this execution plan.

PLAN:
- Description: {plan.get('description', '')}
- Experiment type: {plan.get('experiment_type', 'main')}
- Entry strategy: {plan.get('entry_strategy', 'standalone')}

CALL SEQUENCE:
{json.dumps(plan.get('call_sequence', []), indent=2)}

ENTRY POINT TO EXECUTE:
{json.dumps(entry_context, indent=2)}

EXPECTED METRICS: {json.dumps(plan.get('expected_metrics', []))}
{hook_text}{config_text}

REQUIREMENTS:
1. The script must be self-contained and executable as: python <script>.py
2. Add 'import sys; sys.path.insert(0, "{{code_root}}")' at the top
3. For entry_strategy="fork_entry", execute only the listed run_entry_point target via subprocess — do not import project modules.
4. Execute the call sequence in order.
   - For run_entry_point actions, use subprocess.run([sys.executable, str(code_root / target), ...], cwd=working_dir), where working_dir is the listed entry point working_dir.
   - Pass env=os.environ.copy() with PYTHONPATH prefixed by code_root so child processes can import local repository packages.
   - If the repository has pyproject.toml, setup.py, or setup.cfg, install it in editable mode before running example/entry scripts.
   - For call_function actions, import the real module/function named by the qname target.
8. Collect and print metrics as JSON at the end
9. On errors, print JSON with {{"status": "error", "error": str(e)}} and exit with non-zero status.
10. Use a 'def main():' entry point with 'if __name__ == "__main__": main()'
11. Code root: {ctx.code_root}
12. Do not import or call collect_results/evaluate/experiment modules unless they are explicit call_function targets.
13. Every subprocess.run call must use capture_output=True and text=True; do not use check=True. Store the result, inspect returncode explicitly, preserve stdout/stderr in the final JSON, and exit non-zero only after metric parsing has failed.
14. If a metric cannot be parsed, report status="error"; never fill missing metrics with 0.0.
15. Do NOT use colorama, termcolor, rich, tqdm, or ANY library that produces ANSI color codes. All printed output must be plain text. Do not print progress bars or colored console decorations.
"""

    try:
        source = ctx.llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=4096,
        )
        source = _clean_source(source)
        source = _normalize_cli_values(source, ctx, plan)
        if (
            source
            and _is_valid_python(source)
            and _uses_known_project_imports(source, ctx, plan, code_modules)
            and _does_not_import_unneeded_project_modules(source, plan)
            and _passes_script_contract(source, plan)
        ):
            return source
    except Exception as e:
        logger.warning("[phase8_script_generation] LLM generation failed: %s", e)

    return _generate_deterministic(wm, ctx, plan)


def _generate_deterministic(wm: WorkingMemory, ctx: PipelineContext, plan: dict) -> str:
    """Generate a conservative script deterministically from the plan.

    The fallback must execute real entry points when available. It must not
    report success with empty metrics, because that masks planning/generation
    failures as experimental results.
    """
    modules = plan.get("required_modules", [])[:10]
    call_sequence = plan.get("call_sequence", [])
    metrics = [str(metric) for metric in plan.get("expected_metrics", []) if str(metric).strip()]
    entry_cwds = _entry_cwds_for_plan(ctx, call_sequence)

    lines = [
        '"""Auto-generated evaluation script."""',
        'import os',
        'import sys',
        'import json',
        'import logging',
        'import re',
        'import subprocess',
        'from pathlib import Path',
        f'sys.path.insert(0, r"{ctx.code_root}")',
        '',
        f'CODE_ROOT = Path(r"{ctx.code_root}")',
        f'ENTRY_CWDS = {json.dumps(entry_cwds, ensure_ascii=False)}',
        f'EXPECTED_METRICS = {json.dumps(metrics, ensure_ascii=False)}',
        '',
        '_PRELOAD = "import runpy, sys\\ntry:\\n import torch\\n _o=torch.load\\n def _pl(*a,**kw):\\n  kw.setdefault(\'weights_only\',False)\\n  return _o(*a,**kw)\\n torch.load=_pl\\nexcept ImportError:\\n pass\\n_target=sys.argv.pop(1)\\nrunpy.run_path(_target, run_name=\'__main__\')"',
        '',
        'def _subprocess_env():',
        '    env = os.environ.copy()',
        '    env.setdefault("PYTHONIOENCODING", "utf-8")',
        '    env.setdefault("PYTHONWARNINGS", "ignore")',
        '    env.setdefault("MPLBACKEND", "Agg")',
        '    existing = env.get("PYTHONPATH", "")',
        '    paths = [str(CODE_ROOT)]',
        '    for p in sys.path:',
        '        if p and p not in ("", ".") and str(CODE_ROOT) not in (p, str(Path(p).resolve())):',
        '            paths.append(p)',
        '    if existing:',
        '        for part in existing.split(os.pathsep):',
        '            if part and part not in paths:',
        '                paths.append(part)',
        '    env["PYTHONPATH"] = os.pathsep.join(paths)',
        '    return env',
        '',
        'def _ensure_local_project_install():',
        '    if os.environ.get("EVALUATION_V1_SCRIPT_INSTALL") != "1":',
        '        return',
        '    markers = ["pyproject.toml", "setup.py", "setup.cfg"]',
        '    if not any((CODE_ROOT / marker).exists() for marker in markers):',
        '        return',
        '    completed = subprocess.run(',
        '        [sys.executable, "-m", "pip", "install", "-e", str(CODE_ROOT)],',
        '        cwd=str(CODE_ROOT),',
        '        env=_subprocess_env(),',
        '        text=True,',
        '        capture_output=True,',
        '        timeout=300,',
        '    )',
        '    if completed.returncode != 0:',
        '        print(json.dumps({',
        '            "status": "error",',
        '            "error": "Failed to install local project in editable mode",',
        '            "stdout_tail": completed.stdout[-2000:],',
        '            "stderr_tail": completed.stderr[-2000:],',
        '        }, ensure_ascii=False))',
        '        sys.exit(completed.returncode)',
        '',
        'logger = logging.getLogger(__name__)',
        'logging.basicConfig(level=logging.INFO)',
        '',
        'def _last_json_object(text):',
        '    for idx in [m.start() for m in re.finditer(r"\\{", text or "")][::-1]:',
        '        try:',
        '            obj = json.loads(text[idx:].strip())',
        '            if isinstance(obj, dict):',
        '                return obj',
        '        except json.JSONDecodeError:',
        '            continue',
        '    return None',
        '',
        'def _last_match(patterns, text):',
        '    for pattern in patterns:',
        '        matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)',
        '        if matches:',
        '            value = matches[-1][0] if isinstance(matches[-1], tuple) else matches[-1]',
        '            try:',
        '                return float(value)',
        '            except (TypeError, ValueError):',
        '                continue',
        '    return None',
        '',
        'def _first_match(patterns, text):',
        '    for pattern in patterns:',
        '        matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)',
        '        if matches:',
        '            value = matches[0][0] if isinstance(matches[0], tuple) else matches[0]',
        '            try:',
        '                return float(value)',
        '            except (TypeError, ValueError):',
        '                continue',
        '    return None',
        '',
        'def _parse_metrics(text, expected_metrics):',
        '    text = text or ""',
        '    payload = _last_json_object(text)',
        '    if isinstance(payload, dict):',
        '        metric_data = payload.get("metrics", payload.get("results", payload))',
        '        if isinstance(metric_data, dict):',
        '            parsed = {str(k): v for k, v in metric_data.items() if isinstance(v, (int, float))}',
        '            if parsed:',
        '                return parsed',
        '    parsed = {}',
        '    keys = expected_metrics or ["test_accuracy", "val_accuracy", "training_time", "training_loss", "test_loss"]',
        '    for key in keys:',
        '        lower = key.lower()',
        '        value = None',
        '        if "acc" in lower or "accuracy" in lower:',
        '            if "test" in lower:',
        '                value = _first_match([r"Test set results:.*?accuracy=\\s*([0-9.]+)", r"test[_\\s-]*(?:acc|accuracy)\\s*[=:]\\s*([0-9.]+)"], text)',
        '            elif "val" in lower or "valid" in lower:',
        '                value = _last_match([r"(?:acc_val|val_acc|val_accuracy|valid_acc|validation_accuracy)\\s*[=:]\\s*([0-9.]+)", r"(?:validation|valid|val).*?(?:acc|accuracy)\\s*[=:]\\s*([0-9.]+)"], text)',
        '            elif "train" in lower:',
        '                value = _last_match([r"(?:acc_train|train_acc|train_accuracy)\\s*[=:]\\s*([0-9.]+)", r"(?:training|train).*?(?:acc|accuracy)\\s*[=:]\\s*([0-9.]+)"], text)',
        '            else:',
        '                value = _first_match([r"Test set results:.*?accuracy=\\s*([0-9.]+)"], text) or _last_match([r"(?:accuracy|acc)\\s*[=:]\\s*([0-9.]+)"], text)',
        '        elif "loss" in lower:',
        '            if "test" in lower:',
        '                value = _first_match([r"Test set results:.*?loss=\\s*([0-9.]+)", r"test[_\\s-]*loss\\s*[=:]\\s*([0-9.]+)"], text)',
        '            elif "val" in lower or "valid" in lower:',
        '                value = _last_match([r"(?:loss_val|val_loss|validation_loss|valid_loss)\\s*[=:]\\s*([0-9.]+)", r"(?:validation|valid|val).*?loss\\s*[=:]\\s*([0-9.]+)"], text)',
        '            elif "train" in lower:',
        '                value = _last_match([r"(?:loss_train|train_loss|training_loss)\\s*[=:]\\s*([0-9.]+)", r"(?:training|train).*?loss\\s*[=:]\\s*([0-9.]+)"], text)',
        '            else:',
        '                value = _last_match([r"loss\\s*[=:]\\s*([0-9.]+)"], text)',
        '        elif "time" in lower or "runtime" in lower or "latency" in lower:',
        '            value = _first_match([r"Total time elapsed:\\s*([0-9.]+)s", r"total[_\\s-]*(?:time|runtime)\\s*[=:]\\s*([0-9.]+)", r"runtime\\s*[=:]\\s*([0-9.]+)", r"latency\\s*[=:]\\s*([0-9.]+)"], text)',
        '        elif "f1" in lower:',
        '            value = _last_match([r"f1[_\\s-]*(?:macro|score)?\\s*[=:]\\s*([0-9.]+)", r"macro avg\\s+[0-9.]+\\s+[0-9.]+\\s+([0-9.]+)"], text)',
        '        elif "regret" in lower:',
        '            value = _last_match([r"(?:simple[_\\s-]*regret|cumulative[_\\s-]*regret|regret)\\s*[=:]\\s*([-+0-9.eE]+)"], text)',
        '        elif "convergence" in lower or "iteration" in lower or "n_iter" in lower:',
        '            value = _last_match([r"(?:best[_\\s-]*)?(?:iteration|iter|n_iter|step)\\s*[=:]\\s*([0-9]+)"], text)',
        '        elif "sampling" in lower or "sample_efficiency" in lower:',
        '            value = _last_match([r"(?:samples?|queries|evaluations?|function[_\\s-]*evals?)\\s*(?:to[_\\s-]*threshold)?\\s*[=:]\\s*([0-9]+)"], text)',
        '        elif any(word in lower for word in ["target", "objective", "best", "value", "regret"]):',
        '            value = _last_match([',
        '                r"Final result:.*?[\\\'\\\"]target[\\\'\\\"]\\s*:\\s*(?:np\\.float64\\()?([-+0-9.eE]+)",',
        '                r"(?:best[_\\s-]*(?:target|objective|value)|best|target|objective)\\s*[=:]\\s*([-+0-9.eE]+)",',
        '                r"\\|\\s*([-+0-9.eE]+)\\s*\\|\\s*\\{",',
        '            ], text)',
        '        if value is not None:',
        '            parsed[key] = value',
        '    return parsed',
        '',
        '',
    ]

    lines.extend(EMBEDDED_METRIC_PARSER_SOURCE.strip().splitlines())
    lines.append("")

    for mod in modules:
        mod_name = mod[:-3].replace("/", ".").replace("\\", ".") if mod.endswith(".py") else mod
        lines.append(f"# TODO: import {mod_name}")

    lines.extend([
        '',
        '',
        'def main():',
        '    """Execute the evaluation plan."""',
        '    results = {',
        '        "status": "success",',
        f'        "experiment": {json.dumps(plan.get("experiment_ref", ""))},',
        '        "metrics": {},',
        '    }',
        '    last_output = ""',
        '',
        '    try:',
        '        _ensure_local_project_install()',
    ])

    for step in call_sequence:
        step_num = step.get("step", 0)
        action = step.get("action", "")
        target = step.get("target", "")
        params = step.get("params", {})

        lines.append(f"        # Step {step_num}: {action} {target}")
        if action == "set_config":
            lines.append(f"        logger.info('Setting config: {target}')")
        elif action == "load_dataset":
            lines.append(f"        logger.info('Loading dataset: {target}')")
        elif action == "call_function":
            lines.append(f"        logger.info('Planning direct call target: {target}')")
        elif action == "collect_results":
            lines.append("        logger.info('Collecting results')")
            lines.append("        if not last_output.strip():")
            lines.append("            logger.info('No execution output available yet; deferring result collection')")
            lines.append("            parsed = {}")
            lines.append("        else:")
            lines.append("            parsed = _parse_metrics(last_output, EXPECTED_METRICS)")
            lines.append("            if not parsed:")
            lines.append('                results["status"] = "error"')
            lines.append('                results["error"] = "No parseable metrics found in executed output"')
            lines.append("                print(json.dumps(results, indent=2, ensure_ascii=False))")
            lines.append("                sys.exit(1)")
            lines.append('            results["metrics"].update(parsed)')
        elif action == "run_entry_point":
            args = _default_entry_args(target, params)
            lines.append(f"        logger.info('Running entry point: {target}')")
            lines.append(f"        target = {json.dumps(target)}")
            lines.append(f"        cmd = [sys.executable, '-c', _PRELOAD, str(CODE_ROOT / target)] + {json.dumps(args)}")
            lines.append("        entry_cwd = Path(ENTRY_CWDS.get(target, str(CODE_ROOT)))")
            lines.append("        completed = subprocess.run(cmd, cwd=str(entry_cwd), env=_subprocess_env(), text=True, capture_output=True, timeout=300)")
            lines.append('        last_output = (completed.stdout or "") + "\\n" + (completed.stderr or "")')
            lines.append('        results["stdout_tail"] = completed.stdout[-4000:]')
            lines.append('        results["stderr_tail"] = completed.stderr[-4000:]')
            lines.append('        results["exit_code"] = completed.returncode')
            lines.append("        if completed.returncode != 0:")
            lines.append("            parsed = _parse_metrics(last_output, EXPECTED_METRICS)")
            lines.append("            if parsed:")
            lines.append('                results["status"] = "partial_success"')
            lines.append('                results["metrics"].update(parsed)')
            lines.append('                results["warning"] = "Entry point exited non-zero after producing parseable metrics"')
            lines.append('                results["error"] = completed.stderr[-1000:] or completed.stdout[-1000:]')
            lines.append("                print(json.dumps(results, indent=2, ensure_ascii=False))")
            lines.append("                sys.exit(completed.returncode or 1)")
            lines.append('            results["status"] = "error"')
            lines.append('            results["error"] = completed.stderr[-1000:] or completed.stdout[-1000:]')
            lines.append("            print(json.dumps(results, indent=2, ensure_ascii=False))")
            lines.append("            sys.exit(completed.returncode)")
            lines.append("        results[\"metrics\"].update(_parse_metrics(last_output, EXPECTED_METRICS))")

    lines.extend([
        '',
        '        if not results.get("metrics"):',
        '            results["status"] = "error"',
        '            results["error"] = "Script completed but produced no metrics"',
        '            print(json.dumps(results, indent=2, ensure_ascii=False))',
        '            sys.exit(1)',
        '',
        '    except Exception as e:',
        '        results["status"] = "error"',
        '        results["error"] = str(e)',
        "        logger.exception('Script failed')",
        '        print(json.dumps(results, indent=2, ensure_ascii=False))',
        '        sys.exit(1)',
        '',
        '    print(json.dumps(results, indent=2, ensure_ascii=False))',
        '',
        '',
        'if __name__ == "__main__":',
        '    main()',
    ])

    return "\n".join(lines)


def _entry_cwds_for_plan(ctx: PipelineContext, call_sequence: list[dict]) -> dict[str, str]:
    """Infer the working directory for each runnable entry point in a plan."""
    mapping: dict[str, str] = {}
    for step in call_sequence or []:
        if step.get("action") != "run_entry_point":
            continue
        target = str(step.get("target", "")).strip()
        if target:
            mapping[target] = str(_recommended_entry_cwd(ctx.code_root, target))
    return mapping


def _recommended_entry_cwd(code_root: Path, target: str) -> Path:
    """Choose a stable cwd for executing an entry script.

    Many research repositories use relative paths from the script package rather
    than from the repository root. We infer the safest cwd from relative path
    literals found in the entry script and nearby package files, then fall back
    to code_root when no evidence exists.
    """
    target_path = code_root / target
    if not target_path.exists():
        return code_root

    candidates = _candidate_entry_cwds(code_root, target_path)
    refs = _relative_path_refs_for_entry(target_path)
    if any(ref.startswith(("./", "../")) for ref in refs):
        return target_path.parent
    scored: list[tuple[int, int, str, Path]] = []
    for index, candidate in enumerate(candidates):
        score = 0
        for ref in refs:
            resolved = (candidate / ref).resolve()
            if resolved.exists():
                score += 4
            elif resolved.parent.exists():
                score += 2
        if _nearby_data_dir(candidate):
            score += 2
        if candidate == target_path.parent and candidate != code_root:
            score += 1
        scored.append((score, -index, str(candidate), candidate))

    scored.sort(reverse=True)
    best_score, _, _, best = scored[0]
    return best if best_score > 0 else code_root


def _candidate_entry_cwds(code_root: Path, target_path: Path) -> list[Path]:
    """Return likely cwd candidates, preserving deterministic priority."""
    candidates: list[Path] = []
    for candidate in [target_path.parent, target_path.parent.parent, code_root]:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved not in candidates:
            candidates.append(resolved)
    return candidates


def _relative_path_refs_for_entry(target_path: Path) -> set[str]:
    """Extract relative filesystem references from an entry script package."""
    refs: set[str] = set()
    files = [target_path]
    if target_path.parent.exists():
        files.extend(sorted(target_path.parent.glob("*.py"))[:20])

    pattern = re.compile(r"""[\"']((?:\.\.?/|data/|datasets/|dataset/)[^\"']+)[\"']""")
    for file in files:
        try:
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in pattern.finditer(text):
            ref = match.group(1).strip()
            if not ref or "{" in ref or "}" in ref:
                continue
            refs.add(ref)
    return refs


def _nearby_data_dir(candidate: Path) -> bool:
    """Detect common data locations relative to an execution cwd."""
    for ref in ("data", "dataset", "datasets", "../data", "../dataset", "../datasets"):
        try:
            if (candidate / ref).resolve().exists():
                return True
        except OSError:
            continue
    return False

def _default_entry_args(target: str, params: dict) -> list[str]:
    """Build conservative CLI args for an entry point.

    The pipeline should not invent dataset-specific settings here; it only uses
    explicit params already present in the plan. This keeps fallback scripts
    executable while leaving detailed experiment choices to LLM/planning.
    """
    explicit_args = params.get("args") if isinstance(params, dict) else None
    if isinstance(explicit_args, list):
        return [str(arg) for arg in explicit_args]
    command = params.get("command") if isinstance(params, dict) else None
    if isinstance(command, str) and command.strip():
        return shlex.split(command)
    return []


def _clean_source(source: str) -> str:
    """Strip markdown fences from generated source."""
    text = source.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    return text


def _is_valid_python(source: str) -> bool:
    """Check if source is syntactically valid Python."""
    try:
        compile(source, "<generated>", "exec")
        return True
    except SyntaxError:
        return False


def _passes_script_contract(source: str, plan: dict) -> bool:
    """Validate generated source against the experiment-runner contract."""
    issues = validate_generated_script(source, plan)
    if issues:
        logger.info("[phase8_script_generation] rejected script contract violations: %s", "; ".join(issues))
        return False
    return True


def _normalize_cli_values(source: str, ctx: PipelineContext, plan: dict) -> str:
    """Normalize generated CLI option values against target argparse choices.

    LLMs often lowercase enum-like CLI values such as ReLU/MNIST/SGD. The
    target scripts are usually case-sensitive, so we recover the canonical
    spelling from argparse help/defaults before validating the script.
    """
    choices = _entry_arg_choices(ctx, plan)
    if not choices:
        return source

    normalized = source
    for option, option_choices in choices.items():
        if not option_choices:
            continue
        value_map = {choice.lower(): choice for choice in option_choices}

        def replace_mapping(match: re.Match) -> str:
            prefix, value, suffix = match.groups()
            return prefix + value_map.get(value.lower(), value) + suffix

        escaped = re.escape(option)
        normalized = re.sub(
            rf"([\"']{escaped}[\"']\s*:\s*[\"'])([^\"']+)([\"'])",
            replace_mapping,
            normalized,
        )
        normalized = re.sub(
            rf"([\"']{escaped}[\"']\s*,\s*[\"'])([^\"']+)([\"'])",
            replace_mapping,
            normalized,
        )

    return normalized


def _entry_arg_choices(ctx: PipelineContext, plan: dict) -> dict[str, list[str]]:
    """Collect likely argparse choices for entry points in a plan."""
    merged: dict[str, list[str]] = {}
    targets = {
        str(step.get("target", ""))
        for step in plan.get("call_sequence", []) or []
        if step.get("action") == "run_entry_point" and step.get("target")
    }
    for target in targets:
        path = ctx.code_root / target
        if not path.exists():
            continue
        for option, choices in _parse_argparse_choices(path).items():
            current = merged.setdefault(option, [])
            for choice in choices:
                if choice not in current:
                    current.append(choice)
    return merged


def _parse_argparse_choices(path: Path) -> dict[str, list[str]]:
    """Parse simple argparse add_argument choices/defaults from a script."""
    parsed: dict[str, list[str]] = {}
    for param in extract_cli_parameters(path):
        choices = [str(choice) for choice in param.get("choices", []) or []]
        default = param.get("default")
        if default not in (None, ""):
            choices.append(str(default))
        cleaned = _clean_choices(choices)
        if cleaned:
            for flag in param.get("flags", []) or []:
                if str(flag).startswith("--"):
                    parsed[str(flag)] = cleaned
            if not any(str(flag).startswith("--") for flag in param.get("flags", []) or []):
                parsed["--" + str(param.get("dest", "")).replace("_", "-")] = cleaned
    if parsed:
        return parsed

    text = path.read_text(encoding="utf-8", errors="replace")

    for block in re.finditer(r"add_argument\((.*?)\)", text, flags=re.DOTALL):
        body = block.group(1)
        option_match = re.search(r"[\"'](--[A-Za-z0-9_-]+)[\"']", body)
        if not option_match:
            continue
        option = option_match.group(1)
        choices: list[str] = []

        choices_match = re.search(r"choices\s*=\s*\[([^\]]+)\]", body, flags=re.DOTALL)
        if choices_match:
            choices.extend(re.findall(r"[\"']([^\"']+)[\"']", choices_match.group(1)))

        help_match = re.search(r"help\s*=\s*[\"']([^\"']+)[\"']", body, flags=re.DOTALL)
        if help_match:
            choices.extend(_choices_from_help(help_match.group(1)))

        default_match = re.search(r"default\s*=\s*[\"']([^\"']+)[\"']", body)
        if default_match:
            choices.append(default_match.group(1))

        cleaned = _clean_choices(choices)
        if cleaned:
            parsed[option] = cleaned

    return parsed


def _choices_from_help(help_text: str) -> list[str]:
    """Extract enum-like options from argparse help text."""
    match = re.search(r"options (?:are|include)\s+(.+)", help_text, flags=re.IGNORECASE)
    if not match:
        return []
    text = match.group(1)
    text = re.split(r"\bwhere\b|\.", text, maxsplit=1, flags=re.IGNORECASE)[0]
    text = text.replace(" and ", ", ")
    return [
        token.strip()
        for token in re.split(r",|/", text)
        if token.strip()
    ]


def _clean_choices(values: list[str]) -> list[str]:
    """Keep plausible CLI enum values while preserving order."""
    cleaned: list[str] = []
    for value in values:
        token = re.sub(r"[^A-Za-z0-9_+-]", "", value.strip())
        if not token or len(token) > 40:
            continue
        if token.lower() in {"options", "include", "are"}:
            continue
        if token not in cleaned:
            cleaned.append(token)
    return cleaned


def _uses_known_project_imports(
    source: str,
    ctx: PipelineContext,
    plan: dict,
    code_modules: dict,
) -> bool:
    """Reject generated scripts that invent missing project-local modules."""
    import ast
    import importlib.util
    import sys

    allowed_local = set(code_modules)
    allowed_local.update(str(path) for path in plan.get("required_modules", []) or [])
    allowed_roots = {_module_root(path) for path in allowed_local}
    allowed_roots.discard("")
    allowed_repo_import_roots = _repo_import_roots(code_modules)

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)

        for module in modules:
            root = module.split(".")[0]
            if root in sys.stdlib_module_names:
                continue
            if (
                root in allowed_roots
                or root in allowed_repo_import_roots
                or _module_exists_in_code_root(module, ctx.code_root)
            ):
                continue
            if importlib.util.find_spec(root) is not None:
                continue
            logger.info("[phase8_script_generation] rejected unknown import: %s", module)
            return False
    return True


def _does_not_import_unneeded_project_modules(source: str, plan: dict) -> bool:
    """Reject scripts that import related modules not required by call_sequence.

    The generated script should execute the plan, not import every module that
    appeared in working memory. Unneeded imports create artificial dependency
    failures and hide the real feasibility status.
    """
    import ast
    import sys

    allowed_modules = _allowed_project_import_modules(plan)
    if plan.get("entry_strategy") == "fork_entry":
        allowed_modules = set()

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)

        for module in modules:
            root = module.split(".")[0]
            if root in sys.stdlib_module_names:
                continue
            if module in allowed_modules or any(module.startswith(prefix + ".") for prefix in allowed_modules):
                continue
            if _looks_like_project_import(module, plan):
                logger.info("[phase8_script_generation] rejected unneeded project import: %s", module)
                return False
    return True


def _allowed_project_import_modules(plan: dict) -> set[str]:
    allowed: set[str] = set()
    for step in plan.get("call_sequence", []) or []:
        if step.get("action") != "call_function":
            continue
        target = str(step.get("target", ""))
        if ":" in target:
            module_path = target.split(":", 1)[0]
            if module_path.endswith(".py"):
                allowed.add(module_path[:-3].replace("/", ".").replace("\\", "."))
            else:
                allowed.add(module_path.replace("/", ".").replace("\\", "."))
    return allowed


def _looks_like_project_import(module: str, plan: dict) -> bool:
    roots = {
        _module_root(path)
        for path in plan.get("required_modules", []) or []
        if _module_root(path)
    }
    roots.update({
        _module_root(str(step.get("target", "")))
        for step in plan.get("call_sequence", []) or []
        if step.get("target")
    })
    root = module.split(".")[0]
    return root in roots or root in {"tests", "docs", "tools"}


def _module_root(path_or_module: str) -> str:
    """Convert a file path or module path to its top-level import root."""
    text = str(path_or_module or "").strip()
    if not text:
        return ""
    if text.endswith(".py"):
        text = text[:-3]
    text = text.replace("\\", "/").strip("/")
    return text.split("/")[0].split(".")[0]


def _module_exists_in_code_root(module: str, code_root: Path) -> bool:
    """Check whether an import module is backed by a file/package under code_root."""
    rel = Path(*module.split("."))
    return (
        (code_root / f"{rel}.py").exists()
        or (code_root / rel / "__init__.py").exists()
    )


def _repo_import_roots(code_modules: dict) -> set[str]:
    """Return top-level import names already used by the target repository."""
    roots: set[str] = set()
    for module in code_modules.values():
        for item in module.get("imports", []) or []:
            imported = str(item.get("module", "") if isinstance(item, dict) else item)
            root = imported.split(".")[0]
            if root:
                roots.add(root)
    return roots


def _find_entry_point(source: str) -> str:
    """Find the main function name in the source."""
    import ast
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == "main":
                    return "main"
        # Return first top-level function
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
    except SyntaxError:
        pass
    return "main"
