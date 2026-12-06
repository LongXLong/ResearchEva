"""Phase 3 — AST tools for code skeleton extraction.

Uses Python's built-in ast module for extracting function/class signatures.
Optionally supports tree-sitter for richer extraction, but ast is the default.

Strategy:
  - Parse Python source with ast.
  - For function definitions: extract name, parameters (with types and defaults),
    return type annotation, decorator names, first docstring line.
  - For class definitions: extract name, base classes, decorators, methods, attributes.
  - Omit function bodies — only preserve structural information.

Elision policy:
  - Functions with body < 5 lines: keep full body.
  - Functions with body 5-100 lines: keep signature + docstring only.
  - Functions with body > 100 lines: mark as LARGE, suggest split reading.
"""

from __future__ import annotations

import ast
import re
from typing import Any


def extract_skeleton(source: str, file_path: str) -> dict:
    """Extract code skeleton from a Python source file.

    Returns: {path, imports[], functions[], classes[]}
    """
    result: dict[str, Any] = {
        "path": file_path,
        "imports": [],
        "functions": [],
        "classes": [],
    }

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return result

    # We need source lines for docstring extraction and body sizing
    source_lines = source.splitlines()

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                result["imports"].append({
                    "text": f"import {alias.name}",
                    "module": alias.name,
                    "alias": alias.asname,
                    "level": 0,
                })
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            level = node.level or 0
            names = [a.asname or a.name for a in node.names]
            text = f"from {'.' * level + module} import {', '.join(names)}"
            result["imports"].append({
                "text": text,
                "module": module,
                "names": names,
                "level": level,
            })
        elif isinstance(node, ast.FunctionDef):
            func_info = _extract_function(node, source_lines)
            result["functions"].append(func_info)
        elif isinstance(node, ast.AsyncFunctionDef):
            func_info = _extract_function(node, source_lines, is_async=True)
            result["functions"].append(func_info)
        elif isinstance(node, ast.ClassDef):
            class_info = _extract_class(node, source_lines)
            result["classes"].append(class_info)

    return result


def _extract_function(node: ast.FunctionDef | ast.AsyncFunctionDef,
                      source_lines: list[str],
                      is_async: bool = False) -> dict:
    """Extract function signature information."""

    # Decompile type annotations from AST nodes
    params = []
    for arg in node.args.args + node.args.posonlyargs:
        p: dict = {"name": arg.arg, "type": None, "default": None}
        if arg.annotation:
            p["type"] = ast.unparse(arg.annotation)
        params.append(p)

    # Add *args and **kwargs
    if node.args.vararg:
        params.append({"name": f"*{node.args.vararg.arg}", "type": None, "default": None})
    for arg in node.args.kwonlyargs:
        p = {"name": arg.arg, "type": None, "default": None}
        if arg.annotation:
            p["type"] = ast.unparse(arg.annotation)
        params.append(p)
    if node.args.kwarg:
        params.append({"name": f"**{node.args.kwarg.arg}", "type": None, "default": None})

    # Default values
    defaults = node.args.defaults
    num_no_default = len(params) - len(defaults)
    for i, d in enumerate(defaults):
        idx = num_no_default + i
        if idx < len(params):
            try:
                params[idx]["default"] = ast.unparse(d)
            except Exception:
                params[idx]["default"] = repr(d)

    return_type = ast.unparse(node.returns) if node.returns else None

    decorators = []
    for dec in node.decorator_list:
        try:
            decorators.append(ast.unparse(dec))
        except Exception:
            decorators.append(f"@{getattr(dec, 'id', '?')}")

    docstring = ast.get_docstring(node)
    docstring_preview = (docstring or "").strip().split("\n")[0][:100] if docstring else None

    # Body line range (0-indexed)
    start_line = node.lineno - 1
    end_line = node.end_lineno - 1 if node.end_lineno else start_line
    body_start = start_line
    if docstring:
        # skip past docstring
        body_start = node.body[0].end_lineno if node.body else start_line + 1

    body_line_count = end_line - body_start

    return {
        "name": node.name,
        "is_async": is_async,
        "parameters": params,
        "return_type": return_type,
        "decorators": decorators,
        "docstring_preview": docstring_preview,
        "body_line_range": [body_start, end_line],
        "body_line_count": max(0, body_line_count),
    }


def _extract_class(node: ast.ClassDef, source_lines: list[str]) -> dict:
    """Extract class structure information."""

    base_classes = []
    for base in node.bases:
        try:
            base_classes.append(ast.unparse(base))
        except Exception:
            base_classes.append(str(base))

    decorators = []
    for dec in node.decorator_list:
        try:
            decorators.append(ast.unparse(dec))
        except Exception:
            decorators.append(str(dec))

    docstring = ast.get_docstring(node)
    docstring_preview = (docstring or "").strip().split("\n")[0][:100] if docstring else None

    methods = []
    attributes = []
    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            method_info = _extract_function(child, source_lines,
                                            is_async=isinstance(child, ast.AsyncFunctionDef))
            methods.append(method_info)
        elif isinstance(child, ast.Assign):
            for target in child.targets:
                if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                    if target.value.id == "self":
                        attr_name = target.attr
                        try:
                            attr_type = _infer_type_from_value(child.value)
                        except Exception:
                            attr_type = None
                        attributes.append({"name": attr_name, "type": attr_type})

    return {
        "name": node.name,
        "base_classes": base_classes,
        "decorators": decorators,
        "docstring_preview": docstring_preview,
        "methods": methods,
        "attributes": attributes,
    }


def _infer_type_from_value(value_node: ast.AST) -> str | None:
    """Infer a type string from an AST value node."""
    if isinstance(value_node, ast.Constant):
        return type(value_node.value).__name__
    elif isinstance(value_node, ast.List):
        return "list"
    elif isinstance(value_node, ast.Dict):
        return "dict"
    elif isinstance(value_node, ast.Set):
        return "set"
    elif isinstance(value_node, ast.Tuple):
        return "tuple"
    elif isinstance(value_node, ast.Call):
        if isinstance(value_node.func, ast.Name):
            return value_node.func.id
    elif isinstance(value_node, ast.Name):
        return value_node.id
    return None


def annotate_blueprint_relevance(
    skeleton: dict,
    exploration_items: dict[str, dict],
) -> dict:
    """Annotate functions and classes with blueprint relevance.

    For each function/class, check if its name matches any exploration item's
    search_keywords. If so, add a blueprint_relevance entry.
    """
    for func in skeleton.get("functions", []):
        relevance = []
        func_name_lower = func["name"].lower()
        doc_lower = (func.get("docstring_preview") or "").lower()

        for item_id, item in exploration_items.items():
            keywords = item.get("search_keywords", [])
            match = False
            for kw in keywords:
                kw_lower = kw.lower()
                if kw_lower in func_name_lower or kw_lower in doc_lower:
                    match = True
                    break
            if match:
                relevance.append({
                    "info_need_id": item_id,
                    "priority": item.get("priority", "medium"),
                })

        if relevance:
            func["blueprint_relevance"] = relevance

    for cls in skeleton.get("classes", []):
        relevance = []
        cls_name_lower = cls["name"].lower()
        doc_lower = (cls.get("docstring_preview") or "").lower()

        for item_id, item in exploration_items.items():
            keywords = item.get("search_keywords", [])
            match = False
            for kw in keywords:
                kw_lower = kw.lower()
                if kw_lower in cls_name_lower or kw_lower in doc_lower:
                    match = True
                    break
            if match:
                relevance.append({
                    "info_need_id": item_id,
                    "priority": item.get("priority", "medium"),
                })

        if relevance:
            cls["blueprint_relevance"] = relevance

    return skeleton
