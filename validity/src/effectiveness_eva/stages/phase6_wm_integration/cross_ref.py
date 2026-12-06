"""Phase 6 — cross-reference builder.

Builds bidirectional mappings between blueprint elements and code artifacts:
  - bp_code_map: blueprint component → functions, datasets, hooks, configs
  - code_functions: add blueprint references
  - exploration_items: updated with all matched artifacts
"""

from __future__ import annotations

import re
from typing import Any

from effectiveness_eva.core.execution_filter import (
    is_plausible_experiment_module_path,
    is_safe_experiment_entry_path,
    is_support_or_library_path,
    is_test_path,
)
from effectiveness_eva.core.wm import WorkingMemory


EXECUTION_KEYWORDS = {
    "main": ["main", "train", "training", "fit", "run", "experiment", "evaluate", "eval", "test", "benchmark"],
    "auxiliary": ["analysis", "analyze", "predict", "inference", "visualize", "report", "inspect"],
    "ablation": ["ablation", "config", "dropout", "batch", "hidden", "layer", "variant", "sensitivity"],
}


def build_bp_code_map(wm: WorkingMemory) -> dict[str, dict[str, Any]]:
    """Build the blueprint-to-code mapping collection.

    For each exploration item (which references a blueprint component),
    collect all matched functions, datasets, hooks, and config parameters.

    Returns: {blueprint_element: {...}} for upsert into bp_code_map.
    """
    bp_map: dict[str, dict[str, Any]] = {}

    exploration_items = wm.get_collection("exploration_items")
    code_functions = wm.get_collection("code_functions")
    code_modules = wm.get_collection("code_modules")
    dataset_specs = wm.get_collection("dataset_specs")
    experiment_hooks = wm.get_collection("experiment_hooks")
    config_parameters = wm.get_collection("config_parameters")
    entry_points = wm.get_collection("entry_points")

    for item_id, item in exploration_items.items():
        bp_refs = _normalize_blueprint_refs(item.get("blueprint_ref"), item_id)
        matched_functions: list[dict] = []
        matched_datasets: list[str] = item.get("matched_datasets", [])
        matched_hooks: list[str] = []
        matched_configs: list[str] = item.get("matched_configs", [])
        code_locations: list[str] = []

        # Collect functions matched to this item
        for qname, func in code_functions.items():
            bp_rel = func.get("blueprint_relevance", [])
            for rel in bp_rel:
                if rel.get("info_need_id") == item_id:
                    matched_functions.append({
                        "qname": qname,
                        "signature": _make_signature(func),
                        "relevance_priority": rel.get("priority", "medium"),
                    })
                    code_locations.append(qname)

        # Collect matched module paths
        for mod_path in item.get("matched_functions", []):
            # These can be qnames from Phase 3 or module paths from Phase 2 expansion.
            if mod_path not in code_locations:
                if ":" in mod_path and mod_path in code_functions:
                    func = code_functions[mod_path]
                    matched_functions.append({
                        "qname": mod_path,
                        "signature": _make_signature(func),
                        "relevance_priority": "high",
                    })
                    code_locations.append(mod_path)
                elif "/" in mod_path or "\\" in mod_path:
                    code_locations.append(mod_path)
                    for qname, func in _functions_in_module(mod_path, code_functions)[:5]:
                        matched_functions.append({
                            "qname": qname,
                            "signature": _make_signature(func),
                            "relevance_priority": "medium",
                        })

        # Collect hooks related to this item
        for hook_id, hook in experiment_hooks.items():
            related = hook.get("related_blueprint", [])
            if item_id in related:
                matched_hooks.append(hook_id)
                code_locations.append(hook.get("location", hook_id))

        # Collect configs related to this item
        for cfg_id, cfg in config_parameters.items():
            related = cfg.get("related_blueprint", [])
            if item_id in related:
                matched_configs.append(cfg_id)

        for bp_ref in bp_refs:
            mapping = bp_map.setdefault(bp_ref, _empty_mapping(bp_ref))
            _merge_unique(mapping["source_item_ids"], [item_id])
            _merge_unique(mapping["info_needs"], [_item_description(item)])
            _merge_dicts_by_key(mapping["matched_functions"], matched_functions, "qname")
            _merge_unique(mapping["matched_datasets"], matched_datasets)
            _merge_unique(mapping["matched_hooks"], matched_hooks)
            _merge_unique(mapping["matched_configs"], matched_configs)
            _merge_unique(mapping["code_locations"], code_locations)

    for bp_ref, mapping in bp_map.items():
        info_needs = [need for need in mapping.get("info_needs", []) if need]
        mapping["info_need"] = " | ".join(info_needs[:3])
        candidates = _rank_executable_candidates(
            bp_ref=bp_ref,
            info_text=" ".join(info_needs),
            code_locations=mapping.get("code_locations", []),
            entry_points=entry_points,
            code_modules=code_modules,
        )
        mapping["executable_candidates"] = candidates[:3]
        mapping["matched_entry_points"] = [
            candidate["path"]
            for candidate in candidates
            if candidate.get("candidate_type") == "entry_point"
        ][:3]
        mapping["feasibility_report"] = _mapping_feasibility_report(mapping)
        for candidate in candidates[:3]:
            location = candidate.get("path", "")
            if location:
                _merge_unique(mapping["code_locations"], [location])

    return bp_map


def _empty_mapping(bp_ref: str) -> dict[str, Any]:
    """Create a blueprint-to-code mapping node."""
    return {
        "blueprint_element": bp_ref,
        "info_need": "",
        "info_needs": [],
        "source_item_ids": [],
        "matched_functions": [],
        "matched_datasets": [],
        "matched_hooks": [],
        "matched_configs": [],
        "matched_entry_points": [],
        "executable_candidates": [],
        "code_locations": [],
    }


def _normalize_blueprint_refs(raw_ref: Any, fallback: str) -> list[str]:
    """Normalize blueprint_ref into one or more stable string keys.

    Phase 1 may emit a single blueprint component or a list when one
    exploration need supports multiple experiments. Phase 6 should preserve
    that many-to-many relation instead of treating the list as one key.
    """
    if raw_ref in (None, "", []):
        return [fallback]
    if isinstance(raw_ref, (list, tuple, set)):
        refs = [str(ref).strip() for ref in raw_ref if str(ref).strip()]
        return refs or [fallback]
    return [str(raw_ref).strip() or fallback]


def _item_description(item: dict) -> str:
    """Return the best human-readable description for an exploration item."""
    for key in ("description", "info_need", "question", "query"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _merge_unique(target: list, values: list) -> None:
    """Append unique scalar values while preserving order."""
    seen = {str(item) for item in target}
    for value in values:
        if value is None:
            continue
        value_text = str(value).strip()
        if value_text and value_text not in seen:
            target.append(value_text)
            seen.add(value_text)


def _merge_dicts_by_key(target: list[dict], values: list[dict], key: str) -> None:
    """Append dict values by a unique key while preserving existing records."""
    seen = {str(item.get(key, "")) for item in target if item.get(key)}
    for value in values:
        value_key = str(value.get(key, "")).strip()
        if value_key and value_key not in seen:
            target.append(value)
            seen.add(value_key)


def _functions_in_module(module_path: str, code_functions: dict[str, dict]) -> list[tuple[str, dict]]:
    """Return functions defined in a module path."""
    return [
        (qname, func)
        for qname, func in code_functions.items()
        if func.get("module") == module_path
    ]


def _tokens(value: str) -> set[str]:
    """Tokenize mixed natural-language/code text for lightweight matching."""
    return {
        token
        for token in re.split(r"[^a-zA-Z0-9_]+", str(value or "").lower())
        if len(token) >= 3
    }


def _rank_executable_candidates(
    *,
    bp_ref: str,
    info_text: str,
    code_locations: list[str],
    entry_points: dict[str, dict],
    code_modules: dict[str, dict],
) -> list[dict[str, Any]]:
    """Rank real executable files that can drive an experiment.

    This gives downstream planning a concrete CLI/file fallback when direct
    function matches are sparse. It is intentionally project-agnostic: train,
    eval, test, predict, benchmark, and main-like scripts are all candidates.
    """
    query = f"{bp_ref} {info_text}"
    query_tokens = _tokens(query)
    if "ablation" in bp_ref.lower():
        query_tokens.update(EXECUTION_KEYWORDS["ablation"])
        preferred_roles = {"train": 4, "eval": 2, "inference": 1}
    elif "aux" in bp_ref.lower():
        query_tokens.update(EXECUTION_KEYWORDS["auxiliary"])
        preferred_roles = {"eval": 4, "inference": 3, "train": 2}
    else:
        query_tokens.update(EXECUTION_KEYWORDS["main"])
        preferred_roles = {"train": 4, "eval": 3, "inference": 1}

    candidates: list[dict[str, Any]] = []
    location_set = set(code_locations)

    for ep_path, ep in entry_points.items():
        path_tokens = _tokens(ep_path)
        role = str(ep.get("role", ""))
        desc = str(ep.get("description", ""))
        runnability = str(ep.get("runnability", "unknown"))
        required_parameters = ep.get("required_parameters", []) or []
        required_runtime_inputs = ep.get("required_runtime_inputs", []) or []
        result_capability = str(ep.get("result_capability", "unknown"))
        result_signal_score = int(ep.get("result_signal_score", 0) or 0)
        required_artifacts = ep.get("required_artifacts", []) or []
        execution_requirements = ep.get("execution_requirements", {}) or {}
        missing_env = execution_requirements.get("missing_required_env_vars", []) or []
        score = len(query_tokens & (path_tokens | _tokens(role) | _tokens(desc)))
        if not is_safe_experiment_entry_path(ep_path):
            score -= 20
        if ep_path in location_set:
            score += 4
        if role in {"train", "eval", "inference"}:
            score += 3
        score += preferred_roles.get(role, 0)
        score += _runnability_score(runnability)
        score += _result_capability_score(result_capability, result_signal_score)
        score -= min(len(required_parameters) * 2, 8)
        score -= min(len(required_runtime_inputs) * 3, 12)
        score -= min(len(required_artifacts) * 5, 15)
        score -= min(len(missing_env) * 4, 12)
        candidates.append({
            "candidate_type": "entry_point",
            "path": ep_path,
            "role": role or "general",
            "entry_type": ep.get("entry_type", ""),
            "function_qname": ep.get("function_qname"),
            "parameters": ep.get("parameters", []),
            "required_parameters": required_parameters,
            "required_runtime_inputs": required_runtime_inputs,
            "runnability": runnability,
            "runnability_reason": ep.get("runnability_reason", ""),
            "result_capability": result_capability,
            "result_signals": ep.get("result_signals", []),
            "result_signal_score": result_signal_score,
            "required_artifacts": required_artifacts,
            "output_artifacts": ep.get("output_artifacts", []),
            "execution_requirements": execution_requirements,
            "description": ep.get("description", ""),
            "score": score,
            "match_score": score,
        })

    for mod_path, mod in code_modules.items():
        if mod_path in entry_points:
            continue
        role = str(mod.get("role", ""))
        if not is_plausible_experiment_module_path(mod_path, role):
            continue
        score = len(query_tokens & (_tokens(mod_path) | _tokens(role)))
        if mod_path in location_set:
            score += 3
        if role == "entry_point":
            score += 2
        score += preferred_roles.get(role, 0)
        runnability = _module_runnability(mod_path, role)
        score += _runnability_score(runnability)
        result_capability = _module_result_capability(mod_path, role)
        score += _result_capability_score(result_capability, 0)
        candidates.append({
            "candidate_type": "module",
            "path": mod_path,
            "role": role or "general",
            "entry_type": "script",
            "function_qname": None,
            "parameters": [],
            "required_parameters": [],
            "required_runtime_inputs": [],
            "runnability": runnability,
            "runnability_reason": "module role/path heuristic",
            "result_capability": result_capability,
            "result_signals": ["module role/path heuristic"] if result_capability != "unknown" else [],
            "result_signal_score": 0,
            "required_artifacts": [],
            "output_artifacts": [],
            "execution_requirements": {},
            "description": f"Executable module candidate: {mod_path}",
            "score": score,
            "match_score": score,
        })

    deduped: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        path = candidate.get("path", "")
        if not path:
            continue
        old = deduped.get(path)
        if old is None or candidate.get("score", 0) > old.get("score", 0):
            deduped[path] = candidate

    ranked = list(deduped.values())
    ranked.sort(
        key=lambda item: _candidate_quality_rank(item)
        + (preferred_roles.get(str(item.get("role", "")), 0),),
        reverse=True,
    )
    return [item for item in ranked if item.get("score", 0) > 0] or ranked[:3]


def _mapping_feasibility_report(mapping: dict[str, Any]) -> dict[str, Any]:
    """Summarize whether one blueprint/experiment has an executable strategy."""
    candidates = mapping.get("executable_candidates", []) or []
    best = candidates[0] if candidates else {}
    status = "runnable" if best and best.get("candidate_type") == "entry_point" and best.get("runnability") == "self_contained" else "blocked"
    needs = []
    if best.get("required_parameters"):
        needs.append({"type": "parameters", "items": best.get("required_parameters")})
    if best.get("required_runtime_inputs"):
        needs.append({"type": "runtime_inputs", "items": best.get("required_runtime_inputs")})
    if best.get("required_artifacts"):
        needs.append({"type": "artifacts", "items": best.get("required_artifacts")})
    missing_env = (best.get("execution_requirements", {}) or {}).get("missing_required_env_vars", []) or []
    if missing_env:
        needs.append({"type": "environment", "items": missing_env})
    metric_signals = []
    for candidate in candidates:
        metric_signals.extend(candidate.get("result_signals", []) or [])
    return {
        "status": status,
        "has_entry_point": bool(best),
        "selected_entry_point": best.get("path", ""),
        "needs": needs,
        "metric_output_signals": metric_signals[:8],
        "candidate_count": len(candidates),
    }


def _runnability_score(runnability: str) -> int:
    """Prefer self-contained scripts over framework CLIs that need arguments."""
    if runnability == "self_contained":
        return 4
    if runnability == "requires_inputs":
        return -6
    if runnability == "framework_cli":
        return -8
    if runnability in {"test_fixture", "support_module"}:
        return -12
    return 0


def _result_capability_score(result_capability: str, result_signal_score: int) -> int:
    """Prefer entries that can produce metrics/artifacts, not demos/support modules."""
    if result_capability == "produces_metrics":
        return 6 + min(result_signal_score, 4)
    if result_capability == "produces_artifacts":
        return 3 + min(result_signal_score, 3)
    if result_capability == "post_hoc_analyzer":
        return -6
    if result_capability == "demo_or_logging":
        return -10
    if result_capability == "test_fixture":
        return -12
    if result_capability == "utility_module":
        return -14
    return -2


def _module_runnability(module_path: str, role: str) -> str:
    """Infer runnability for module candidates when Phase 4 metadata is absent."""
    path_lower = module_path.lower()
    name = path_lower.rsplit("/", 1)[-1]
    if is_test_path(module_path):
        return "test_fixture"
    if is_support_or_library_path(module_path):
        return "support_module"
    if name in {"__main__.py", "cli.py"}:
        return "framework_cli"
    if name in {"run.py", "main.py"} and role == "entry_point":
        return "framework_cli"
    if any(token in path_lower for token in ["train", "eval", "test", "benchmark", "predict"]):
        return "self_contained"
    return "unknown"


def _module_result_capability(module_path: str, role: str) -> str:
    """Infer result capability for module candidates without Phase 4 metadata."""
    path_lower = module_path.lower()
    if is_test_path(module_path):
        return "test_fixture"
    if is_support_or_library_path(module_path):
        return "utility_module"
    if any(token in path_lower for token in ["demo", "rich_test", "progress", "interactive", "_dummy"]):
        return "demo_or_logging"
    if any(token in path_lower for token in ["metrics", "result", "summary", "stats", "score", "benchmark"]):
        return "produces_metrics"
    if any(token in path_lower for token in ["eval", "evaluate", "test"]):
        return "produces_artifacts"
    if role in {"training", "evaluation"}:
        return "produces_artifacts"
    return "unknown"


def _candidate_quality_rank(item: dict[str, Any]) -> tuple:
    """Sort by executable usefulness before raw lexical score."""
    result_capability = str(item.get("result_capability", "unknown"))
    result_rank = {
        "produces_metrics": 3,
        "produces_artifacts": 2,
        "post_hoc_analyzer": 1,
        "unknown": 1,
        "demo_or_logging": 0,
        "test_fixture": 0,
        "utility_module": 0,
    }.get(result_capability, 1)
    runnability = str(item.get("runnability", "unknown"))
    run_rank = {
        "self_contained": 2,
        "unknown": 1,
        "requires_inputs": 0,
        "framework_cli": 0,
        "test_fixture": 0,
        "support_module": 0,
    }.get(runnability, 1)
    return (
        result_rank,
        run_rank,
        item.get("score", 0),
        item.get("candidate_type") == "entry_point",
    )



def _make_signature(func: dict) -> str:
    """Make a human-readable function signature string."""
    name = func.get("name", "?")
    params = func.get("parameters", [])
    param_strs = []
    for p in params:
        p_str = p.get("name", "?")
        if p.get("type"):
            p_str += f": {p['type']}"
        if p.get("default") is not None:
            p_str += f" = {p['default']}"
        param_strs.append(p_str)

    ret = f" -> {func['return_type']}" if func.get("return_type") else ""
    return f"def {name}({', '.join(param_strs)}){ret}"


def project_arch_compat(wm: WorkingMemory) -> dict:
    """Project WM to a format compatible with the downstream arch.json schema.

    The experiment script generator expects arch.json format:
    {
      "modules": [
        {
          "name": "module.py",
          "functions": [
            {"name": "fn", "parameters": [{"name":..., "type":..., "defaultValue":...}], "returnType": "..."}
          ],
          "classes": [...]
        }
      ]
    }

    This generates the arch.json-compatible projection from WM collections.
    """
    code_functions = wm.get_collection("code_functions")
    code_classes = wm.get_collection("code_classes")

    # Group functions and classes by module
    modules: dict[str, dict] = {}

    for qname, func in code_functions.items():
        module = func.get("module", "unknown")
        if module not in modules:
            modules[module] = {"name": module, "functions": [], "classes": []}

        modules[module]["functions"].append({
            "name": func.get("name", ""),
            "parameters": [
                {
                    "name": p.get("name", ""),
                    "type": p.get("type"),
                    "defaultValue": p.get("default"),
                }
                for p in func.get("parameters", [])
            ],
            "returnType": func.get("return_type"),
            "decorators": func.get("decorators", []),
            "docstring": func.get("docstring_preview", ""),
            "priority": func.get("priority", "low"),
            "blueprint_relevance": [
                r.get("info_need_id", "")
                for r in func.get("blueprint_relevance", [])
            ],
        })

    for qname, cls in code_classes.items():
        module = cls.get("module", "unknown")
        if module not in modules:
            modules[module] = {"name": module, "functions": [], "classes": []}

        modules[module]["classes"].append({
            "name": cls.get("name", ""),
            "baseClasses": cls.get("base_classes", []),
            "decorators": cls.get("decorators", []),
            "methods": cls.get("methods", []),
            "attributes": cls.get("attributes", []),
            "docstring": cls.get("docstring_preview", ""),
        })

    return {"modules": list(modules.values())}


def generate_integration_report(wm: WorkingMemory) -> str:
    """Generate a human-readable integration report."""
    bp_map = wm.get_collection("bp_code_map")
    exploration_items = wm.get_collection("exploration_items")

    lines = [
        "=" * 70,
        "WORKING MEMORY INTEGRATION REPORT",
        "=" * 70,
        "",
        f"Total blueprint elements mapped: {len(bp_map)}",
        f"Total exploration items: {len(exploration_items)}",
        "",
    ]

    # Coverage summary
    items_with_funcs = sum(
        1 for item in exploration_items.values()
        if item.get("matched_functions")
    )
    items_with_datasets = sum(
        1 for item in exploration_items.values()
        if item.get("matched_datasets")
    )
    items_with_configs = sum(
        1 for item in exploration_items.values()
        if item.get("matched_configs")
    )

    lines.append("Coverage:")
    lines.append(f"  Items with code matches:  {items_with_funcs}/{len(exploration_items)}")
    lines.append(f"  Items with dataset matches: {items_with_datasets}/{len(exploration_items)}")
    lines.append(f"  Items with config matches: {items_with_configs}/{len(exploration_items)}")
    lines.append("")

    # Per-item detail
    lines.append("-" * 70)
    lines.append("PER-BLUEPRINT DETAIL")
    lines.append("-" * 70)

    for bp_ref, mapping in sorted(bp_map.items()):
        lines.append(f"\n## {bp_ref}")
        lines.append(f"  Need: {mapping.get('info_need', 'N/A')[:120]}")
        funcs = mapping.get("matched_functions", [])
        datasets = mapping.get("matched_datasets", [])
        hooks = mapping.get("matched_hooks", [])
        configs = mapping.get("matched_configs", [])
        entries = mapping.get("matched_entry_points", [])

        lines.append(f"  Functions: {len(funcs)}")
        for f in funcs[:5]:
            lines.append(f"    - {f['qname']} [{f.get('relevance_priority', '?')}]")
        if len(funcs) > 5:
            lines.append(f"    ... and {len(funcs) - 5} more")

        lines.append(f"  Entry points: {len(entries)}")
        for ep in entries[:5]:
            lines.append(f"    - {ep}")

        lines.append(f"  Datasets: {len(datasets)}")
        for d in datasets[:5]:
            lines.append(f"    - {d}")
        if len(datasets) > 5:
            lines.append(f"    ... and {len(datasets) - 5} more")

        lines.append(f"  Hooks: {len(hooks)}")
        for h in hooks[:3]:
            lines.append(f"    - {h}")

        lines.append(f"  Configs: {len(configs)}")
        for c in configs[:3]:
            lines.append(f"    - {c}")

    return "\n".join(lines)
