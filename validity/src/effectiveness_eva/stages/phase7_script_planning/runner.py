"""Phase 7: Script planning — experiment → code call plan (LLM).

Bridges "understanding code" and "writing scripts". For each experiment in the
evaluation plan, plans what code to call, in what order, with what parameters.

Input:  evaluation_plan, bp_code_map, experiment_hooks, config_parameters,
        entry_points, dataset_specs, exploration_items
Output: script_plans in WM
"""

from __future__ import annotations

import itertools
import json
import logging
import re
from pathlib import Path

from effectiveness_eva.core.execution_filter import is_safe_experiment_entry_path, is_support_or_library_path
from effectiveness_eva.core.cli_params import cli_args_for_bindings, find_cli_param
from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext
from effectiveness_eva.stages.phase0_to_plan.runner import experiments_with_interface

logger = logging.getLogger(__name__)


def run_script_planning(
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Generate execution plans for each evaluation experiment."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load evaluation plan
    eval_plan = wm.get_node("evaluation_plan", "proposal-evaluation-plan-v1")
    if not eval_plan:
        logger.warning("[phase7_script_planning] no evaluation plan in WM, trying deterministic fallback")
        plans = _plan_from_blueprint(wm, ctx)
    elif ctx.llm is None:
        logger.info("[phase7_script_planning] no LLM, using deterministic planning")
        plans = _plan_from_blueprint(wm, ctx)
    else:
        ctx.llm.set_step("phase7_script_planning")
        plans = _plan_with_llm(wm, ctx, eval_plan)

    # LLM plans may retain a discovered entry point while omitting its static
    # feasibility record. Rebuild that record from the verified entry-point
    # inventory before execution selection consumes the plan.
    plans = _hydrate_plan_feasibility(plans, wm)
    plans = _enforce_distinct_execution_plans(plans)

    # Store plans in WM
    for plan in plans:
        plan_id = plan["plan_id"]
        wm.upsert("script_plans", plan_id, plan, step="script_planning")

    # Export plans
    (output_dir / "script_plans.json").write_text(
        json.dumps(plans, indent=2, ensure_ascii=False))

    logger.info("[phase7_script_planning] generated %d script plans", len(plans))


def _plan_from_blueprint(wm: WorkingMemory, ctx: PipelineContext) -> list[dict]:
    """Deterministic planning based on bp_code_map and entry points."""
    bp_code_map = wm.get_collection("bp_code_map")
    entry_points = wm.get_collection("entry_points")
    hooks = wm.get_collection("experiment_hooks")
    configs = wm.get_collection("config_parameters")
    datasets = wm.get_collection("dataset_specs")
    eval_plan = wm.get_node("evaluation_plan", "proposal-evaluation-plan-v1") or {}

    plans = []
    plan_counter = 0
    experiments = _experiment_records(eval_plan)

    if experiments:
        mappings = list(bp_code_map.items())
        for exp in experiments:
            plan_counter += 1
            bp_ref, mapping = _select_mapping_for_experiment(exp, mappings)
            matched_funcs = mapping.get("matched_functions", []) if mapping else []
            matched_hooks = mapping.get("matched_hooks", []) if mapping else []
            matched_configs = mapping.get("matched_configs", []) if mapping else []
            matched_datasets = mapping.get("matched_datasets", []) if mapping else []
            executable_candidates = mapping.get("executable_candidates", []) if mapping else []
            if not executable_candidates:
                executable_candidates = _entry_point_candidates(entry_points)
            safe_executable_candidates = _rank_executable_candidates(
                _safe_executable_candidates_for_experiment(executable_candidates, exp),
                exp,
            )
            selected_candidate = safe_executable_candidates[0] if safe_executable_candidates else {}
            bindings = _parameter_bindings_for_experiment(exp, selected_candidate, configs)
            cli_args = _cli_args_for_candidate(selected_candidate, bindings)
            feasibility = _plan_feasibility(safe_executable_candidates, executable_candidates)
            if bindings:
                feasibility["parameter_bindings"] = bindings
            if cli_args:
                feasibility["cli_args"] = cli_args

            entry_strategy = "fork_entry" if selected_candidate else "standalone"
            plan_status = "draft"
            if executable_candidates and not selected_candidate:
                entry_strategy = "blocked"
                plan_status = "blocked"
            elif not selected_candidate and any(m.get("relevance_priority") == "critical" for m in matched_funcs):
                entry_strategy = "direct_call"
            elif selected_candidate and not cli_args and _needs_custom_entry(exp, selected_candidate, bindings):
                entry_strategy = "custom_entry"

            call_sequence = _build_call_sequence(
                matched_funcs, matched_hooks, matched_configs, matched_datasets,
                entry_points, entry_strategy, safe_executable_candidates,
                parameter_bindings=bindings, cli_args=cli_args
            )

            expected_metrics = exp.get("expected_metrics") or _infer_expected_metrics(bp_ref or exp.get("name", ""), eval_plan)
            plans.append({
                "plan_id": f"PLAN_{plan_counter:03d}",
                "experiment_ref": exp.get("name") or bp_ref or f"experiment_{plan_counter}",
                "experiment_type": exp.get("experiment_type", "main"),
                "description": exp.get("description", ""),
                "call_sequence": call_sequence,
                "required_modules": _collect_modules(matched_funcs, safe_executable_candidates),
                "required_hooks": matched_hooks[:10],
                "required_configs": matched_configs[:10],
                "required_datasets": matched_datasets[:5],
                "expected_metrics": expected_metrics[:5],
                "entry_strategy": entry_strategy,
                "feasibility": feasibility,
                "parameter_bindings": bindings,
                "status": plan_status,
            })
        return plans

    # For each blueprint element with code matches, create a plan
    for bp_ref, mapping in bp_code_map.items():
        plan_counter += 1
        matched_funcs = mapping.get("matched_functions", [])
        matched_hooks = mapping.get("matched_hooks", [])
        matched_configs = mapping.get("matched_configs", [])
        matched_datasets = mapping.get("matched_datasets", [])
        executable_candidates = mapping.get("executable_candidates", [])
        safe_executable_candidates = _safe_executable_candidates(executable_candidates)
        feasibility = _plan_feasibility(safe_executable_candidates, executable_candidates)

        # Determine entry strategy
        entry_strategy = "standalone"
        plan_status = "draft"
        if safe_executable_candidates:
            entry_strategy = "fork_entry"
        elif executable_candidates:
            entry_strategy = "blocked"
            plan_status = "blocked"
        elif any(m.get("relevance_priority") == "critical" for m in matched_funcs):
            entry_strategy = "direct_call"

        # Build call sequence
        call_sequence = _build_call_sequence(
            matched_funcs, matched_hooks, matched_configs, matched_datasets,
            entry_points, entry_strategy, safe_executable_candidates
        )

        experiment_type = "main"
        for main_exp in eval_plan.get("main_experiments", []):
            if isinstance(main_exp, dict) and main_exp.get("name", "") in bp_ref:
                experiment_type = "main"
                break
        else:
            if "ablation" in bp_ref.lower():
                experiment_type = "ablation"
            elif "auxiliary" in bp_ref.lower():
                experiment_type = "auxiliary"

        plans.append({
            "plan_id": f"PLAN_{plan_counter:03d}",
            "experiment_ref": bp_ref,
            "experiment_type": experiment_type,
            "description": f"Execute {bp_ref}: {mapping.get('info_need', '')[:100]}",
            "call_sequence": call_sequence,
            "required_modules": _collect_modules(matched_funcs, safe_executable_candidates),
            "required_hooks": matched_hooks[:10],
            "required_configs": matched_configs[:10],
            "required_datasets": matched_datasets[:5],
            "expected_metrics": _infer_expected_metrics(bp_ref, eval_plan),
            "entry_strategy": entry_strategy,
            "feasibility": feasibility,
            "status": plan_status,
        })

    # If no bp_code_map, create generic plans from entry_points
    if not plans and entry_points:
        runnable_entries = [
            (ep_path, ep)
            for ep_path, ep in entry_points.items()
            if _is_safe_candidate({**ep, "path": ep_path, "candidate_type": "entry_point"})
        ]
        for ep_path, ep in runnable_entries[:3]:
            plan_counter += 1
            plans.append({
                "plan_id": f"PLAN_{plan_counter:03d}",
                "experiment_ref": f"entry:{ep_path}",
                "experiment_type": "main",
                "description": f"Run entry point: {ep.get('description', ep_path)}",
                "call_sequence": [{
                    "step": 1,
                    "action": "run_entry_point",
                    "target": ep_path,
                    "params": {},
                }],
                "required_modules": [ep_path],
                "required_hooks": [],
                "required_configs": [],
                "required_datasets": [],
                "expected_metrics": ["task_success"],
                "entry_strategy": "standalone",
                "status": "draft",
            })

    return plans


def _enforce_distinct_execution_plans(plans: list[dict]) -> list[dict]:
    """Block repeated, unparameterized execution plans.

    Different evaluation experiments must not collapse into the same command.
    Reusing one entry point is valid only when the plan binds distinct CLI args,
    config values, env overrides, datasets, or function calls. Otherwise later
    phases would generate duplicate scripts and misleading duplicate results.
    """
    seen: dict[str, str] = {}
    for plan in plans:
        signature = _execution_signature(plan)
        if signature:
            plan["execution_signature"] = signature
        if not signature or plan.get("status") == "blocked" or plan.get("entry_strategy") == "blocked":
            continue
        previous_plan_id = seen.get(signature)
        if previous_plan_id:
            _block_duplicate_plan(plan, previous_plan_id)
            continue
        seen.setdefault(signature, str(plan.get("plan_id", "")))
    return plans


def _execution_signature(plan: dict) -> str:
    """Build a stable signature for the concrete execution a plan will run."""
    steps = []
    for step in plan.get("call_sequence", []) or []:
        action = str(step.get("action", ""))
        if action not in {"run_entry_point", "run_custom_experiment", "call_function", "set_config", "load_dataset"}:
            continue
        target = str(step.get("target", ""))
        params = step.get("params", {}) if isinstance(step.get("params", {}), dict) else {}
        kept_params = {
            str(key): value
            for key, value in params.items()
            if str(key) in {"args", "command", "env", "value", "parameters", "dataset", "config", "parameter_bindings", "experiment_ref", "experiment_type"}
            and value not in (None, "", [], {}, "<default>")
        }
        steps.append({"action": action, "target": target, "params": kept_params})
    if not steps:
        return ""
    return json.dumps(steps, sort_keys=True, ensure_ascii=False, default=str)


def _block_duplicate_plan(plan: dict, previous_plan_id: str) -> None:
    """Mark a duplicate plan as blocked before scripts are generated."""
    reason = (
        "same executable target and parameters as "
        f"{previous_plan_id}; requires experiment-specific arguments, config, "
        "dataset selection, direct API calls, or a generated runner"
    )
    plan["status"] = "blocked"
    plan["entry_strategy"] = "blocked"
    feasibility = plan.setdefault("feasibility", {})
    feasibility["status"] = "blocked"
    feasibility.setdefault("selected_candidates", [])
    blocked = feasibility.setdefault("blocked_reasons", [])
    blocked.append({"reason": reason, "candidate": {}})


def _build_call_sequence(
    matched_funcs: list[dict],
    matched_hooks: list[str],
    matched_configs: list[str],
    matched_datasets: list[str],
    entry_points: dict,
    entry_strategy: str,
    executable_candidates: list[dict] | None = None,
    parameter_bindings: dict | None = None,
    cli_args: list[str] | None = None,
) -> list[dict]:
    """Build an ordered call sequence from matched functions."""
    sequence = []
    step = 0
    executable_candidates = executable_candidates or []
    parameter_bindings = parameter_bindings or {}
    cli_args = cli_args or []

    # 1. Setup configs
    for cfg_id in matched_configs[:5]:
        step += 1
        sequence.append({
            "step": step,
            "action": "set_config",
            "target": cfg_id,
            "params": {"value": parameter_bindings.get(cfg_id, "<default>")},
        })

    # 2. Load datasets
    for ds_id in matched_datasets[:3]:
        step += 1
        sequence.append({
            "step": step,
            "action": "load_dataset",
            "target": ds_id,
            "params": {},
        })

    # 3. Prefer concrete entry scripts when direct function calls are not enough
    if entry_strategy in {"fork_entry", "custom_entry"} and executable_candidates:
        candidate = executable_candidates[0]
        step += 1
        sequence.append({
            "step": step,
            "action": "run_custom_experiment" if entry_strategy == "custom_entry" else "run_entry_point",
            "target": candidate.get("path", ""),
            "params": {
                "role": candidate.get("role", "general"),
                "entry_type": candidate.get("entry_type", ""),
                "parameters": candidate.get("parameters", []),
                "parameter_bindings": parameter_bindings,
                "args": cli_args,
                "experiment_ref": parameter_bindings.get("experiment_ref", ""),
                "matched_functions": matched_funcs[:8],
            },
        })
    else:
        for mf in matched_funcs[:5]:
            qname = mf.get("qname", "")
            step += 1
            sequence.append({
                "step": step,
                "action": "call_function",
                "target": qname,
                "params": {},
            })

    # 4. Collect results
    step += 1
    sequence.append({
        "step": step,
        "action": "collect_results",
        "target": "metrics",
        "params": {"format": "json"},
    })

    return sequence


def _collect_modules(matched_funcs: list[dict], executable_candidates: list[dict] | None = None) -> list[str]:
    """Extract unique module paths from matched functions."""
    modules = set()
    for mf in matched_funcs:
        qname = mf.get("qname", "")
        if ":" in qname:
            modules.add(qname.split(":")[0])
    for candidate in executable_candidates or []:
        path = candidate.get("path", "")
        if path:
            modules.add(path)
    return sorted(modules)


def _infer_expected_metrics(bp_ref: str, eval_plan: dict) -> list[str]:
    """Infer which metrics to expect from this experiment."""
    metrics = eval_plan.get("metrics", [])
    return [m.get("canonical_key", "") for m in metrics if isinstance(m, dict)][:5]


def _experiment_records(eval_plan: dict) -> list[dict]:
    """Flatten structured Phase 0 experiments with type labels."""
    records: list[dict] = []
    for key, exp_type in (("main_experiments", "main"), ("auxiliary_experiments", "auxiliary"), ("ablation_experiments", "ablation")):
        for index, exp in enumerate(experiments_with_interface(eval_plan, key), start=1):
            if isinstance(exp, dict):
                records.extend(_expand_sweep_record({
                    "name": str(exp.get("name") or f"{exp_type}_{index}"),
                    "description": str(exp.get("description") or exp.get("summary") or exp.get("name") or ""),
                    "parameter_sweep": exp.get("parameter_sweep", []) or [],
                    "expected_metrics": exp.get("expected_metrics", []) or [],
                    "experiment_type": exp_type,
                }))
            else:
                records.append({
                    "name": f"{exp_type}_{index}",
                    "description": str(exp),
                    "parameter_sweep": [],
                    "expected_metrics": [],
                    "experiment_type": exp_type,
                })
    return records


def _expand_sweep_record(record: dict) -> list[dict]:
    """Expand parameter sweeps into concrete per-value experiment records."""
    dimensions: list[tuple[str, list[object]]] = []
    for sweep in record.get("parameter_sweep", []) or []:
        if not isinstance(sweep, dict):
            continue
        parameter = str(sweep.get("parameter") or sweep.get("name") or sweep.get("key") or "").strip()
        values = sweep.get("values", sweep.get("value", []))
        if not isinstance(values, list):
            values = [values]
        values = [value for value in values if value not in (None, "")]
        if parameter and values:
            dimensions.append((parameter, values))
    if not dimensions:
        return [record]

    variants: list[dict] = []
    for combo in itertools.islice(itertools.product(*(values for _, values in dimensions)), 12):
        suffix_parts = []
        sweeps = []
        for (parameter, _values), value in zip(dimensions, combo):
            suffix_parts.append(f"{parameter}={value}")
            sweeps.append({"parameter": parameter, "values": [value]})
        variant = dict(record)
        variant["parameter_sweep"] = sweeps
        variant["sweep_variant"] = {sweep["parameter"]: sweep["values"][0] for sweep in sweeps}
        variant["name"] = f"{record.get('name', 'experiment')} ({', '.join(suffix_parts)})"
        variants.append(variant)
    return variants


def _select_mapping_for_experiment(exp: dict, mappings: list[tuple[str, dict]]) -> tuple[str, dict]:
    """Pick the closest bp_code_map entry for an experiment."""
    if not mappings:
        return "", {}
    query = _tokens(" ".join([str(exp.get("name", "")), str(exp.get("description", "")), str(exp.get("experiment_type", ""))]))
    best_ref, best_mapping, best_score = "", {}, 0
    for bp_ref, mapping in mappings:
        text = " ".join([bp_ref, mapping.get("info_need", ""), " ".join(mapping.get("info_needs", []) or [])])
        score = len(query & _tokens(text))
        if exp.get("experiment_type") and str(exp.get("experiment_type")).lower() in bp_ref.lower():
            score += 2
        if score > best_score:
            best_ref, best_mapping, best_score = bp_ref, mapping, score
    if best_score <= 0:
        return "", {}
    return best_ref, best_mapping


def _parameter_bindings_for_experiment(exp: dict, candidate: dict, configs: dict) -> dict:
    bindings: dict[str, object] = {}
    candidate_params = candidate.get("parameters", []) if candidate else []

    for sweep in exp.get("parameter_sweep", []) or []:
        if not isinstance(sweep, dict):
            continue
        parameter = str(sweep.get("parameter") or sweep.get("name") or sweep.get("key") or "").strip()
        values = sweep.get("values", sweep.get("value", []))
        if not isinstance(values, list):
            values = [values]
        if not parameter or not values:
            continue
        value = values[0]
        cli_param = find_cli_param(candidate_params, parameter) if isinstance(candidate_params, list) else None
        if cli_param:
            bindings[str(cli_param.get("dest") or parameter)] = value
            continue
        cfg_id = _matching_config_id(parameter, configs)
        bindings[cfg_id or parameter] = value

    exp_text = " ".join([
        str(exp.get("name", "")),
        str(exp.get("description", "")),
    ]).lower()
    exp_text_normalized = re.sub(r"[-_]+", "", exp_text)

    if isinstance(candidate_params, list) and exp_text:
        for param in candidate_params:
            if not isinstance(param, dict):
                continue
            dest = str(param.get("dest") or "")
            if not dest or dest in bindings:
                continue
            choices = param.get("choices", []) or []
            if not isinstance(choices, list) or not choices:
                continue
            best_choice = ""
            best_len = 0
            for choice in choices:
                choice_str = str(choice).lower()
                choice_norm = re.sub(r"[-_]+", "", choice_str)
                if not choice_str or len(choice_norm) < 3:
                    continue
                if choice_str in exp_text or choice_norm in exp_text_normalized:
                    match_len = len(choice_norm)
                    if match_len > best_len:
                        best_choice = str(choice)
                        best_len = match_len
            if best_choice:
                bindings[dest] = best_choice

    if isinstance(candidate_params, list):
        for param in candidate_params:
            if not isinstance(param, dict):
                continue
            dest = str(param.get("dest") or "")
            if not dest or dest in bindings:
                continue
            default = param.get("default")
            if default is not None and default != "":
                bindings[dest] = default
                continue
            flags = param.get("flags", []) or []
            choices = param.get("choices", []) or []
            if isinstance(choices, list) and choices and not (flags and flags[0].startswith("-")):
                bindings[dest] = str(choices[0])

    return bindings


def _matching_config_id(parameter: str, configs: dict) -> str:
    wanted = _compact(parameter)
    for cfg_id, cfg in configs.items():
        aliases = [cfg_id, cfg.get("key", ""), *(cfg.get("flags", []) or [])]
        if any(_compact(alias) == wanted for alias in aliases):
            return cfg_id
    return ""


def _cli_args_for_candidate(candidate: dict, bindings: dict) -> list[str]:
    params = candidate.get("parameters", []) if candidate else []
    if not isinstance(params, list) or not bindings:
        return []
    return cli_args_for_bindings(bindings, [param for param in params if isinstance(param, dict)])


def _needs_custom_entry(exp: dict, candidate: dict, bindings: dict) -> bool:
    """Use a generated wrapper when experiment knobs cannot be expressed as CLI."""
    if not bindings:
        return False
    params = candidate.get("parameters", []) if candidate else []
    if not params:
        return True
    bound_args = _cli_args_for_candidate(candidate, bindings)
    return not bound_args


def _safe_executable_candidates_for_experiment(candidates: list[dict], exp: dict) -> list[dict]:
    safe: list[dict] = []
    sweep_params = {
        _compact(sweep.get("parameter") or sweep.get("name") or sweep.get("key"))
        for sweep in exp.get("parameter_sweep", []) or []
        if isinstance(sweep, dict)
    }
    for candidate in candidates or []:
        if _is_safe_candidate(candidate):
            safe.append(candidate)
            continue
        required = candidate.get("required_parameters", []) or []
        if required and all(_compact(param) in sweep_params for param in required):
            relaxed = dict(candidate)
            relaxed["required_parameters"] = []
            relaxed["runnability"] = "self_contained"
            safe.append(relaxed)
    return safe


def _entry_point_candidates(entry_points: dict) -> list[dict]:
    candidates: list[dict] = []
    for path, entry in entry_points.items():
        candidate = dict(entry)
        candidate.setdefault("path", path)
        candidate.setdefault("candidate_type", "entry_point")
        candidates.append(candidate)
    return candidates


def _rank_executable_candidates(candidates: list[dict], exp: dict) -> list[dict]:
    return sorted(candidates, key=lambda candidate: _candidate_experiment_score(candidate, exp), reverse=True)


def _candidate_experiment_score(candidate: dict, exp: dict) -> int:
    text = " ".join([
        str(candidate.get("path", "")),
        str(candidate.get("description", "")),
        str(candidate.get("role", "")),
        str(candidate.get("entry_type", "")),
    ])
    query = " ".join([str(exp.get("name", "")), str(exp.get("description", ""))])
    score = len(_tokens(text) & _tokens(query))
    params = candidate.get("parameters", []) or []
    if isinstance(params, list):
        for sweep in exp.get("parameter_sweep", []) or []:
            if not isinstance(sweep, dict):
                continue
            name = str(sweep.get("parameter") or sweep.get("name") or sweep.get("key") or "")
            if find_cli_param(params, name):
                score += 4
    if candidate.get("result_capability") in {"produces_metrics", "produces_artifacts"}:
        score += 2
    return score


def _tokens(value: str) -> set[str]:
    import re
    return {token for token in re.split(r"[^a-zA-Z0-9_]+", str(value).lower()) if len(token) >= 3}


def _compact(value: object) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _plan_with_llm(wm: WorkingMemory, ctx: PipelineContext, eval_plan: dict) -> list[dict]:
    """Use LLM to generate execution plans from evaluation plan + code knowledge."""
    deterministic_plans = _plan_from_blueprint(wm, ctx)

    # Gather code context from WM
    bp_code_map = wm.get_collection("bp_code_map")
    hooks = wm.get_collection("experiment_hooks")
    entry_points = wm.get_collection("entry_points")

    hooks_summary = []
    for h_id, h in list(hooks.items())[:20]:
        hooks_summary.append({
            "id": h_id,
            "type": h.get("type", "?"),
            "name": h.get("name", "?"),
        })

    ep_summary = []
    for ep_path, ep in entry_points.items():
        ep_summary.append({
            "path": ep_path,
            "role": ep.get("role", "?"),
            "runnability": ep.get("runnability", "unknown"),
            "required_parameters": ep.get("required_parameters", []),
            "result_capability": ep.get("result_capability", "unknown"),
            "required_artifacts": ep.get("required_artifacts", []),
            "description": ep.get("description", "")[:200],
            "parameters": [
                {"flags": p.get("flags",[]), "dest": p.get("dest",""), "choices": p.get("choices",[])[:10]}
                for p in (ep.get("parameters", []) or [])[:20]
                if isinstance(p, dict)
            ],
        })

    experiments = []
    for key in ("main_experiments", "auxiliary_experiments", "ablation_experiments"):
        exps = eval_plan.get(key, [])
        for i, exp in enumerate(exps):
            if isinstance(exp, dict):
                experiments.append({
                    "type": key.replace("_experiments", ""),
                    "name": exp.get("name", exp.get("title", f"{key}_{i}")),
                    "description": str(exp.get("description", exp.get("purpose", "")))[:300],
                })
            else:
                experiments.append({
                    "type": key.replace("_experiments", ""),
                    "name": f"{key}_{i}",
                    "description": str(exp)[:300],
                })

    system_prompt = (
        "You are an expert at planning software evaluation experiments. "
        "Your job is to create execution plans that map experiment descriptions to "
        "concrete code calls. Return only a JSON object with a 'plans' array."
    )

    user_prompt = f"""Create execution plans for each experiment listed below.

For each experiment, produce a script plan with:
- plan_id: "PLAN_NNN" (3-digit)
- experiment_ref: experiment name
- experiment_type: "main" | "auxiliary" | "ablation"
- description: what the script should do
- call_sequence: ordered list of {{step, action, target, params}} actions
- required_modules: list of module paths to import
- required_hooks: list of hook IDs to use
- required_configs: list of config IDs to set
- required_datasets: list of dataset IDs to load
- expected_metrics: list of metric canonical_keys
- entry_strategy: "direct_call" | "fork_entry" | "standalone"
- status: "draft"

Available hooks (extension points):
{json.dumps(hooks_summary, indent=2)}

Available entry points:
{json.dumps(ep_summary, indent=2)}

BP-to-code mappings:
{json.dumps(_summarize_bp_map(bp_code_map), indent=2)}

Allowed run_entry_point targets:
{json.dumps(sorted(entry_points.keys()), indent=2)}

Experiments to plan:
{json.dumps(experiments, indent=2)}

Expected metrics from evaluation plan:
{json.dumps(eval_plan.get('metrics', [])[:8], indent=2)}

Rules:
- Use only targets that appear in BP-to-code mappings or Available entry points.
- Prefer a real executable entry point only when it is listed in Available entry points, its path is not docs/tests/tools/hooks/utils/support code, its runnability is "self_contained", and its result_capability is "produces_metrics" or "produces_artifacts"; set entry_strategy="fork_entry" and include a run_entry_point action.
- Do not use run_entry_point for framework_cli or requires_inputs entries unless the required parameters are explicitly available in the BP-to-code mapping.
- Do not use run_entry_point for docs, tests, tools, hooks, utils, library modules, or demo_or_logging entries; they may run but cannot produce evaluation metrics.
- Do not use post_hoc_analyzer entries as main experiment runners unless their required_artifacts already exist and are listed in the plan.
- Do not use run_entry_point when execution_requirements.missing_required_env_vars is non-empty; record the missing prerequisite instead.
- Use entry_strategy="direct_call" only when no relevant executable entry point exists.
- Do not invent modules such as evaluate, experiment, collect_results, or ablation_experiments unless they are listed above.
- A standalone plan is allowed only when there are no functions and no entry points in the repository.

Return: {{"plans": [...]}}
"""

    try:
        result = ctx.llm.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.2,
            max_tokens=4096,
        )
        plans = result.get("plans", [])
        if plans:
            sanitized = _sanitize_llm_plans(plans, wm)
            if sanitized:
                deterministic_score = _plan_quality_score(deterministic_plans)
                llm_score = _plan_quality_score(sanitized)
                if llm_score >= deterministic_score:
                    return sanitized
                logger.info(
                    "[phase7_script_planning] deterministic plans retained over lower-quality LLM plans "
                    "(deterministic=%s, llm=%s)",
                    deterministic_score,
                    llm_score,
                )
                return deterministic_plans
    except Exception as e:
        logger.warning("[phase7_script_planning] LLM planning failed: %s, using deterministic", e)

    return deterministic_plans


def _plan_quality_score(plans: list[dict]) -> int:
    """Score executable coverage while preserving experiment-specific bindings."""
    score = 0
    seen_signatures: set[str] = set()
    for plan in plans or []:
        status = plan.get("status", "draft")
        strategy = plan.get("entry_strategy", "")
        if status == "blocked" or strategy == "blocked":
            score -= 20
            continue
        score += 10
        if strategy == "custom_entry":
            score += 6
        elif strategy == "fork_entry":
            score += 4
        elif strategy == "direct_call":
            score += 3

        bindings = plan.get("parameter_bindings", {}) or {}
        if bindings:
            score += 8 + min(len(bindings), 4)

        for step in plan.get("call_sequence", []) or []:
            params = step.get("params", {}) if isinstance(step.get("params", {}), dict) else {}
            if params.get("parameter_bindings"):
                score += 8
            if params.get("args"):
                score += 8
            if step.get("action") == "run_custom_experiment":
                score += 6

        signature = _execution_signature(plan)
        if signature in seen_signatures:
            score -= 12
        seen_signatures.add(signature)
    return score


def _sanitize_llm_plans(plans: list[dict], wm: WorkingMemory) -> list[dict]:
    """Keep legal LLM plan steps and record rejected parts."""
    known_functions = set(wm.get_collection("code_functions"))
    known_entry_points = set(wm.get_collection("entry_points"))
    known_modules = set(wm.get_collection("code_modules"))
    sanitized: list[dict] = []
    for plan in plans:
        rejection_reasons: list[str] = []
        kept_steps = []
        for step in plan.get("call_sequence", []) or []:
            action = step.get("action")
            target = str(step.get("target", ""))
            if action == "call_function" and target not in known_functions:
                rejection_reasons.append(f"unknown function target: {target}")
                continue
            if action == "run_entry_point" and target not in known_entry_points:
                rejection_reasons.append(f"unknown entry point target: {target}")
                continue
            if action == "run_entry_point" and not _is_safe_entry_target(target, wm):
                rejection_reasons.append(f"unsafe entry point target: {target}")
                continue
            if action not in {"call_function", "run_entry_point", "run_custom_experiment", "set_config", "load_dataset", "collect_results"}:
                rejection_reasons.append(f"unsupported action: {action}")
                continue
            kept_steps.append(step)
        modules = [
            module for module in plan.get("required_modules", []) or []
            if module in known_modules or module in known_entry_points
        ]
        if not kept_steps:
            continue
        next_plan = dict(plan)
        next_plan["call_sequence"] = kept_steps
        next_plan["required_modules"] = modules
        if rejection_reasons:
            feasibility = next_plan.setdefault("feasibility", {})
            feasibility.setdefault("llm_rejection_reasons", []).extend(rejection_reasons)
        sanitized.append(next_plan)
    return sanitized


def _hydrate_plan_feasibility(plans: list[dict], wm: WorkingMemory) -> list[dict]:
    """Attach verified runtime evidence to plans that call discovered entries.

    The LLM is allowed to choose among discovered targets, but it is not the
    authority for runtime safety. This restores the feasibility contract from
    the code survey for every retained ``run_entry_point`` plan.
    """
    entry_points = wm.get_collection("entry_points")
    for plan in plans:
        if plan.get("status") == "blocked" or plan.get("entry_strategy") == "blocked":
            continue
        candidates: list[dict] = []
        seen_targets: set[str] = set()
        for step in plan.get("call_sequence", []) or []:
            if step.get("action") not in {"run_entry_point", "run_custom_experiment"}:
                continue
            target = str(step.get("target", ""))
            if not target or target in seen_targets or not _is_safe_entry_target(target, wm):
                continue
            seen_targets.add(target)
            candidates.append({
                **(entry_points.get(target, {}) or {}),
                "path": target,
                "candidate_type": "entry_point",
            })
        if not candidates:
            continue
        previous = plan.get("feasibility", {}) if isinstance(plan.get("feasibility"), dict) else {}
        feasibility = _plan_feasibility(candidates, candidates)
        if previous.get("llm_rejection_reasons"):
            feasibility["llm_rejection_reasons"] = list(previous["llm_rejection_reasons"])
        plan["feasibility"] = feasibility
    return plans


def _summarize_bp_map(bp_code_map: dict) -> dict:
    summary = {}
    for key, value in bp_code_map.items():
        summary[key] = {
            "matched_functions": [
                {"qname": f.get("qname",""), "signature": f.get("signature","")}
                for f in (value.get("matched_functions", []) or [])[:8]
            ],
            "executable_candidates": [
                {"path": c.get("path",""), "role": c.get("role",""), "runnability": c.get("runnability",""), "result_capability": c.get("result_capability","")}
                for c in _safe_executable_candidates(value.get("executable_candidates", []))[:5]
            ],
        }
    return summary


def _plans_use_known_targets(plans: list[dict], wm: WorkingMemory) -> bool:
    """Reject LLM plans that invent targets or skip usable repository entries."""
    known_functions = set(wm.get_collection("code_functions"))
    known_entry_points = set(wm.get_collection("entry_points"))
    known_modules = set(wm.get_collection("code_modules"))
    allowed_targets = known_functions | known_entry_points | known_modules | {"metrics"}
    for plan in plans:
        modules = plan.get("required_modules", []) or []
        for module in modules:
            if module not in known_modules and module not in known_entry_points:
                return False
        for step in plan.get("call_sequence", []) or []:
            action = step.get("action")
            target = str(step.get("target", ""))
            if action == "call_function" and target not in known_functions:
                return False
            if action == "run_entry_point" and target not in known_entry_points:
                logger.info(
                    "[phase7_script_planning] rejected run_entry_point target that is not an entry point: %s",
                    target,
                )
                return False
            if action == "run_entry_point" and not _is_safe_entry_target(target, wm):
                logger.info(
                    "[phase7_script_planning] rejected non-self-contained entry point: %s",
                    target,
                )
                return False
        if plan.get("entry_strategy") == "standalone" and (known_entry_points or known_functions):
            return False
        if _plan_skips_relevant_entry_point(plan, wm):
            return False
    return True


def _plan_skips_relevant_entry_point(plan: dict, wm: WorkingMemory) -> bool:
    """Detect direct-call plans that bypass a known executable for the same code map."""
    steps = plan.get("call_sequence", []) or []
    if any(step.get("action") == "run_entry_point" for step in steps):
        return False

    direct_targets = {
        str(step.get("target", ""))
        for step in steps
        if step.get("action") == "call_function" and step.get("target")
    }
    if not direct_targets:
        return False

    for mapping in wm.get_collection("bp_code_map").values():
        executable_candidates = mapping.get("executable_candidates", []) or []
        if not _safe_executable_candidates(executable_candidates):
            continue
        mapped_functions = {
            str(item.get("qname", ""))
            for item in mapping.get("matched_functions", []) or []
            if isinstance(item, dict)
        }
        if direct_targets & mapped_functions:
            logger.info(
                "[phase7_script_planning] rejected plan that skips executable entry point: %s",
                plan.get("plan_id", "<unknown>"),
            )
            return True
    return False


def _safe_executable_candidates(candidates: list[dict]) -> list[dict]:
    """Keep only executable candidates that look runnable without hidden inputs."""
    return [candidate for candidate in (candidates or []) if _is_safe_candidate(candidate)]


def _is_safe_candidate(candidate: dict) -> bool:
    candidate_type = str(candidate.get("candidate_type", "entry_point"))
    path = str(candidate.get("path", ""))
    runnability = str(candidate.get("runnability", "unknown"))
    required = candidate.get("required_parameters", []) or []
    required_runtime_inputs = candidate.get("required_runtime_inputs", []) or []
    result_capability = str(candidate.get("result_capability", "unknown"))
    result_signal_score = int(candidate.get("result_signal_score", 0) or 0)
    required_artifacts = candidate.get("required_artifacts", []) or []
    execution_requirements = candidate.get("execution_requirements", {}) or {}
    missing_env = execution_requirements.get("missing_required_env_vars", []) or []
    if candidate_type != "entry_point":
        return False
    if path and not is_safe_experiment_entry_path(path):
        return False
    if required:
        return False
    if required_runtime_inputs:
        return False
    if required_artifacts:
        return False
    if missing_env:
        return False
    if runnability != "self_contained":
        return False
    if result_capability in {"demo_or_logging", "post_hoc_analyzer", "test_fixture", "utility_module"}:
        return False
    if result_capability not in {"produces_metrics", "produces_artifacts"} and result_signal_score < 2:
        return False
    return True


def _is_safe_entry_target(target: str, wm: WorkingMemory) -> bool:
    entry_points = wm.get_collection("entry_points")
    ep = entry_points.get(target)
    if not ep:
        return False
    return _is_safe_candidate({**ep, "path": target, "candidate_type": "entry_point"})


def _plan_feasibility(safe_candidates: list[dict], all_candidates: list[dict]) -> dict:
    """Create a machine-readable feasibility record before script generation."""
    if safe_candidates:
        return {
            "status": "runnable",
            "selected_candidates": [
                _candidate_brief(candidate) for candidate in safe_candidates[:3]
            ],
            "blocked_reasons": [],
        }

    reasons = []
    for candidate in (all_candidates or [])[:5]:
        reasons.append(_blocked_candidate_reason(candidate))

    return {
        "status": "blocked",
        "selected_candidates": [],
        "blocked_reasons": reasons or [{
            "reason": "no executable candidate found",
            "candidate": {},
        }],
    }


def _candidate_brief(candidate: dict) -> dict:
    return {
        "path": candidate.get("path", ""),
        "role": candidate.get("role", ""),
        "runnability": candidate.get("runnability", ""),
        "result_capability": candidate.get("result_capability", ""),
        "score": candidate.get("score", 0),
        "candidate_type": candidate.get("candidate_type", ""),
    }


def _blocked_candidate_reason(candidate: dict) -> dict:
    reasons = []
    if candidate.get("candidate_type") and candidate.get("candidate_type") != "entry_point":
        reasons.append("not a real repository entry point")
    path = str(candidate.get("path", ""))
    if path and is_support_or_library_path(path):
        reasons.append("support/library path cannot drive an experiment: " + path)
    if candidate.get("required_parameters"):
        reasons.append("requires CLI parameters: " + ", ".join(map(str, candidate.get("required_parameters", []))))
    if candidate.get("required_runtime_inputs"):
        reasons.append("requires runtime inputs/config: " + ", ".join(map(str, candidate.get("required_runtime_inputs", []))))
    if candidate.get("required_artifacts"):
        reasons.append("requires existing artifacts: " + ", ".join(map(str, candidate.get("required_artifacts", []))))
    missing_env = (candidate.get("execution_requirements", {}) or {}).get("missing_required_env_vars", []) or []
    if missing_env:
        reasons.append("missing required env vars: " + ", ".join(map(str, missing_env)))
    if candidate.get("runnability") != "self_contained":
        reasons.append("not self-contained: " + str(candidate.get("runnability_reason", candidate.get("runnability", ""))))
    if candidate.get("result_capability") in {"demo_or_logging", "post_hoc_analyzer", "test_fixture", "utility_module", "unknown"}:
        reasons.append("not a main metric-producing runner: " + str(candidate.get("result_capability", "")))
    return {
        "candidate": _candidate_brief(candidate),
        "reason": "; ".join(reason for reason in reasons if reason) or "candidate failed safety gate",
    }
