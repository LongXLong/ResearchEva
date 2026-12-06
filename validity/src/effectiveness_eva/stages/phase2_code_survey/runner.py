"""Phase 2 — code_survey: comprehensive codebase scan.

Deterministic pipeline (no LLM):
  1. Walk all source files under code_root.
  2. Detect frameworks and classify file roles.
  3. Build import graph.
  4. Analyze topology.
  5. Write code_modules collection to WM.

Input:  code_root directory
Output: code_modules collection in WM
"""

from __future__ import annotations

import json
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext

from .signals import detect_frameworks, classify_file_role
from .topology import analyze_topology
from .import_graph import build_import_graph


def run_code_survey(
    *,
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Scan the codebase and populate code_modules."""
    code_root = ctx.code_root
    if not code_root.exists():
        raise FileNotFoundError(f"code_root does not exist: {code_root}")

    py_files = _discover_python_files(code_root)

    # Build module metadata
    modules: dict[str, dict] = {}
    for file_path in py_files:
        rel_path = str(file_path.relative_to(code_root))
        try:
            source = file_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            source = ""
        line_count = len(source.splitlines())
        frameworks = detect_frameworks(source)
        role = classify_file_role(str(file_path), file_path.name, source)
        role, role_confidence, role_reason = _maybe_refine_role_with_llm(
            ctx, rel_path, file_path.name, source, role
        )
        modules[rel_path] = {
            "path": rel_path,
            "name": file_path.name,
            "role": role,
            "role_confidence": role_confidence,
            "role_reason": role_reason,
            "line_count": line_count,
            "framework_signals": frameworks,
            "imports": [],
            "imported_by": [],
            "topology_bucket": None,
        }

    # Build import graph
    import_graph = build_import_graph(py_files, code_root)
    for mod_path, graph_info in import_graph.items():
        if mod_path in modules:
            modules[mod_path]["imports"] = graph_info["imports"]
            modules[mod_path]["imported_by"] = graph_info.get("imported_by", [])

    # Analyze topology
    modules = analyze_topology(modules)

    # Write to WM
    for mod_path, mod_info in modules.items():
        wm.upsert("code_modules", mod_path, mod_info, step="code_survey")

    # Update exploration_items with expanded file lists
    for item_id, item in wm.get_collection("exploration_items").items():
        patterns = item.get("target_files_patterns", [])
        if not patterns:
            continue
        expanded = set(item.get("matched_functions", []))
        for pattern in patterns:
            import fnmatch
            for mod_path in modules:
                if fnmatch.fnmatch(mod_path, pattern) or fnmatch.fnmatch(Path(mod_path).name, pattern):
                    expanded.add(mod_path)
        if expanded:
            wm.upsert("exploration_items", item_id, {
                "matched_functions": list(expanded),
            }, step="code_survey", merge_strategy="recurse")

    # Save survey
    output_dir.mkdir(parents=True, exist_ok=True)
    survey = {
        "total_files": len(modules),
        "frameworks_detected": _aggregate_frameworks(modules),
        "topology_summary": _topology_summary(modules),
        "modules": modules,
    }
    (output_dir / "survey.json").write_text(json.dumps(survey, indent=2, ensure_ascii=False))


def _aggregate_frameworks(modules: dict) -> dict[str, int]:
    counts: dict[str, int] = {}
    for mod in modules.values():
        for fw in mod.get("framework_signals", []):
            counts[fw] = counts.get(fw, 0) + 1
    return dict(sorted(counts.items(), key=lambda x: x[1], reverse=True))


def _topology_summary(modules: dict) -> dict[str, int]:
    summary: dict[str, int] = {}
    for mod in modules.values():
        bucket = mod.get("topology_bucket", "unknown")
        summary[bucket] = summary.get(bucket, 0) + 1
    return summary


def _discover_python_files(code_root: Path) -> list[Path]:
    """Return source files using repository-relative ignore rules.

    The active code root may itself live under a hidden temporary directory such
    as output/.tests_read_code_tmp/workspace. Hidden-directory filtering must
    therefore be applied to paths relative to code_root, not to absolute path
    components.
    """
    files: list[Path] = []
    for file_path in code_root.rglob("*.py"):
        try:
            rel_parts = file_path.relative_to(code_root).parts
        except ValueError:
            continue
        if "__pycache__" in rel_parts:
            continue
        if any(part.startswith(".") for part in rel_parts):
            continue
        files.append(file_path)
    return sorted(files, key=lambda path: str(path.relative_to(code_root)))


def _maybe_refine_role_with_llm(
    ctx: PipelineContext,
    rel_path: str,
    name: str,
    source: str,
    role: str,
) -> tuple[str, float, str]:
    """Add confidence and optionally refine low-confidence module roles."""
    confidence = _deterministic_role_confidence(role, rel_path, name, source)
    reason = "deterministic file/path/source role classification"
    if confidence >= 0.6 or ctx.llm is None:
        return role, confidence, reason

    ctx.llm.set_step("phase2_role_classification")
    prompt = f"""Classify this Python file role for an evaluation pipeline.

Allowed roles: entry_point, core, utility, config, test, leaf, unknown, data, training, evaluation.

Path: {rel_path}
Current deterministic role: {role}
Source excerpt:
{source[:1600]}

Return JSON: {{"role": "...", "confidence": 0.0, "reason": "short reason"}}
"""
    try:
        result = ctx.llm.generate_json(user_prompt=prompt, temperature=0.0, max_tokens=512)
        refined = str(result.get("role", role))
        if refined not in {"entry_point", "core", "utility", "config", "test", "leaf", "unknown", "data", "training", "evaluation"}:
            refined = role
        return refined, float(result.get("confidence", confidence)), str(result.get("reason", "LLM role classification"))[:300]
    except Exception:
        return role, confidence, reason


def _deterministic_role_confidence(role: str, rel_path: str, name: str, source: str) -> float:
    if role in {"entry_point", "test", "config"}:
        return 0.9
    if role in {"core", "data", "training", "evaluation", "utility"}:
        return 0.75
    if "if __name__" in source or name in {"train.py", "eval.py", "evaluate.py", "main.py"}:
        return 0.8
    if role == "unknown":
        return 0.25
    return 0.5
