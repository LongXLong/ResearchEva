"""Phase 3 — code_skeleton: AST-level structure extraction.

Deterministic pipeline (AST parsing only):
  1. Select high-priority modules based on exploration_items patterns.
  2. Parse each selected file with Python's ast module.
  3. Extract function/class signatures (parameters, types, returns, decorators).
  4. Annotate blueprint relevance via keyword matching.
  5. Write code_functions and code_classes collections to WM.

Input:  code_modules (from Phase 2), exploration_items (from Phase 1)
Output: code_functions, code_classes collections in WM
"""

from __future__ import annotations

import json
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext

from .ast_tools import extract_skeleton, annotate_blueprint_relevance
from .formatter import format_skeleton_text, format_skeleton_brief


def run_code_skeleton(
    *,
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Extract code skeleton for priority modules and write to WM."""
    exploration_items = wm.get_collection("exploration_items")
    code_modules = wm.get_collection("code_modules")

    # Select modules to process: those matching exploration item patterns
    # plus all core/entry_point modules
    selected_modules: set[str] = set()

    for mod_path, mod_info in code_modules.items():
        role = mod_info.get("role", "unknown")
        if role in ("entry_point", "core", "training", "data", "evaluation"):
            selected_modules.add(mod_path)

    # Add modules referenced in exploration item's matched_functions
    for item in exploration_items.values():
        for func_ref in item.get("matched_functions", []):
            selected_modules.add(func_ref)

        for pattern in item.get("target_files_patterns", []):
            import fnmatch
            for mod_path in code_modules:
                if fnmatch.fnmatch(mod_path, pattern) or fnmatch.fnmatch(Path(mod_path).name, pattern):
                    selected_modules.add(mod_path)

    if not selected_modules:
        # If no modules selected, process all Python modules
        selected_modules = set(code_modules.keys())

    skeleton_path = output_dir / "skeletons"
    skeleton_path.mkdir(parents=True, exist_ok=True)

    for mod_path in sorted(selected_modules):
        if mod_path not in code_modules:
            continue

        full_path = ctx.code_root / mod_path
        if not full_path.exists():
            continue

        source = full_path.read_text(encoding="utf-8", errors="replace")
        skeleton = extract_skeleton(source, str(mod_path))

        # Annotate blueprint relevance
        skeleton = annotate_blueprint_relevance(skeleton, exploration_items)

        # Write functions to WM
        for func in skeleton.get("functions", []):
            qname = _make_qname(mod_path, func["name"], skeleton.get("classes"))
            wm.upsert("code_functions", qname, {
                "qname": qname,
                "name": func["name"],
                "module": mod_path,
                "is_async": func.get("is_async", False),
                "parameters": func.get("parameters", []),
                "return_type": func.get("return_type"),
                "decorators": func.get("decorators", []),
                "docstring_preview": func.get("docstring_preview"),
                "body_line_range": func.get("body_line_range", [0, 0]),
                "body_line_count": func.get("body_line_count", 0),
                "blueprint_relevance": func.get("blueprint_relevance", []),
                "priority": _derive_priority(func),
                "exploration_status": "skeleton",
            }, step="code_skeleton")

        # Write classes to WM
        for cls in skeleton.get("classes", []):
            qname = f"{mod_path}:{cls['name']}"
            method_qnames = [_make_qname(mod_path, m["name"], None) for m in cls.get("methods", [])]
            wm.upsert("code_classes", qname, {
                "qname": qname,
                "name": cls["name"],
                "module": mod_path,
                "base_classes": cls.get("base_classes", []),
                "decorators": cls.get("decorators", []),
                "docstring_preview": cls.get("docstring_preview"),
                "methods": method_qnames,
                "attributes": cls.get("attributes", []),
                "blueprint_relevance": cls.get("blueprint_relevance", []),
            }, step="code_skeleton")

            for method in cls.get("methods", []):
                mqname = f"{mod_path}:{cls['name']}.{method['name']}"
                wm.upsert("code_functions", mqname, {
                    "qname": mqname,
                    "name": method["name"],
                    "module": mod_path,
                    "parent_class": cls["name"],
                    "is_method": True,
                    "is_async": method.get("is_async", False),
                    "parameters": method.get("parameters", []),
                    "return_type": method.get("return_type"),
                    "decorators": method.get("decorators", []),
                    "docstring_preview": method.get("docstring_preview"),
                    "body_line_range": method.get("body_line_range", [0, 0]),
                    "body_line_count": method.get("body_line_count", 0),
                    "blueprint_relevance": cls.get("blueprint_relevance", []),
                    "priority": _derive_priority(method),
                    "exploration_status": "skeleton",
                }, step="code_skeleton")

        # Save skeleton text and JSON
        rel_safe = mod_path.replace("/", "_").replace("\\", "_")
        (skeleton_path / f"{rel_safe}__skeleton.json").write_text(
            json.dumps(skeleton, indent=2, ensure_ascii=False))
        (skeleton_path / f"{rel_safe}__skeleton.txt").write_text(
            format_skeleton_text(skeleton))

        # Save brief version
        (skeleton_path / f"{rel_safe}__brief.txt").write_text(
            format_skeleton_brief(skeleton))

    # Update exploration_items with matched functions
    for item_id, item in exploration_items.items():
        matched = _match_functions(item, wm)
        if matched:
            wm.upsert("exploration_items", item_id, {
                "matched_functions": matched,
                "status": "matched",
            }, step="code_skeleton", merge_strategy="recurse")


def _make_qname(module_path: str, func_name: str, classes: list[dict] | None) -> str:
    """Build qualified name. If classes is provided and there's one class in the module,
    assume standalone functions belong to it (common pattern). Otherwise,
    just use module:name."""
    return f"{module_path}:{func_name}"


def _derive_priority(func: dict) -> str:
    """Derive a single priority string from blueprint relevance."""
    priorities = [r.get("priority", "") for r in func.get("blueprint_relevance", [])]
    for p in ["critical", "high", "medium", "low"]:
        if p in priorities:
            return p
    # Heuristic: decorated functions are often more important
    if func.get("decorators"):
        return "medium"
    return "low"


def _match_functions(item: dict, wm: WorkingMemory) -> list[str]:
    """Match exploration item's keywords against functions in WM."""
    keywords = [kw.lower() for kw in item.get("search_keywords", [])]
    matched = []
    for qname, func in wm.get_collection("code_functions").items():
        func_name = func.get("name", "").lower()
        doc = (func.get("docstring_preview") or "").lower()
        decorators_str = " ".join(func.get("decorators", [])).lower()
        for kw in keywords:
            if kw in func_name or kw in doc or kw in decorators_str:
                matched.append(qname)
                break
    return matched
