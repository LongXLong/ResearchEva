"""Phase 4 — deterministic config parameter extraction.

Parses Python source to find configurable parameters:
  - argparse add_argument calls
  - Hydra / OmegaConf DictConfig accesses
  - YAML config file reads
  - Environment variable accesses (os.environ)
  - Hardcoded "magic numbers" as candidate parameters
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any


def extract_config_params(source: str, file_path: str) -> list[dict[str, Any]]:
    """Extract configurable parameters from Python source using AST.

    Returns list of {key, source_type, source_file, source_line, default_value, type}.
    """
    params: list[dict[str, Any]] = []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return params

    # 1. argparse argument definitions
    params.extend(_extract_argparse_args(tree, file_path))

    # 2. OmegaConf / DictConfig accesses
    params.extend(_extract_hydra_configs(source, file_path))

    # 3. os.environ accesses
    params.extend(_extract_env_vars(source, file_path))

    # 4. YAML config file reads
    params.extend(_extract_yaml_loads(tree, source, file_path))

    # 5. Hardcoded constants in class bodies
    params.extend(_extract_class_constants(tree, file_path))

    return _deduplicate_params(params)


def _extract_argparse_args(tree: ast.AST, file_path: str) -> list[dict[str, Any]]:
    """Find all argparse add_argument calls and extract parameter info."""
    params: list[dict[str, Any]] = []

    class ArgparseVisitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call):
            # Check if this is parser.add_argument(...)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                arg_info = self._parse_add_argument(node, file_path)
                if arg_info:
                    params.append(arg_info)
            self.generic_visit(node)

        def _parse_add_argument(self, node: ast.Call, file_path: str) -> dict | None:
            result: dict[str, Any] = {
                "key": "",
                "source_type": "argparse",
                "source_file": file_path,
                "source_line": node.lineno,
                "default_value": None,
                "type": "str",
            }
            for kw in node.keywords:
                if kw.arg == "default":
                    try:
                        result["default_value"] = ast.unparse(kw.value)
                    except Exception:
                        result["default_value"] = repr(kw.value)
                elif kw.arg == "type":
                    try:
                        result["type"] = ast.unparse(kw.value)
                    except Exception:
                        pass
                elif kw.arg == "dest":
                    try:
                        result["key"] = ast.literal_eval(kw.value)
                    except Exception:
                        pass
                elif kw.arg == "help":
                    pass  # Could be used for impact_scope

            # Get the flag name from positional args
            if not result["key"] and node.args:
                try:
                    first_arg = ast.literal_eval(node.args[0])
                    if isinstance(first_arg, str):
                        # Strip leading dashes
                        result["key"] = first_arg.lstrip("-").replace("-", "_")
                except Exception:
                    pass

            return result if result["key"] else None

    ArgparseVisitor().visit(tree)
    return params


def _extract_hydra_configs(source: str, file_path: str) -> list[dict[str, Any]]:
    """Detect OmegaConf DictConfig key accesses using regex."""
    params: list[dict[str, Any]] = []
    # Matches: cfg.model.backbone, config.training.lr, etc.
    pattern = re.compile(r'\b(?:cfg|config|conf)\.[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*')
    seen: set[str] = set()
    lines = source.splitlines()

    for i, line in enumerate(lines, 1):
        for m in pattern.finditer(line):
            key = m.group(0)
            if key in seen:
                continue
            seen.add(key)
            # Extract default from assignment if present
            default = None
            assign_match = re.search(rf'{re.escape(key)}\s*=\s*(.+?)(?:\s*#|$)', line)
            if assign_match:
                default = assign_match.group(1).strip().rstrip(",")

            params.append({
                "key": key,
                "source_type": "hydra",
                "source_file": file_path,
                "source_line": i,
                "default_value": default,
                "type": "unknown",
            })
    return params


def _extract_env_vars(source: str, file_path: str) -> list[dict[str, Any]]:
    """Detect os.environ / os.getenv accesses."""
    params: list[dict[str, Any]] = []
    # os.environ["KEY"], os.environ.get("KEY"), os.getenv("KEY")
    patterns = [
        re.compile(r'os\.environ(?:\[|\.get\()["\']([^"\']+)["\']'),
        re.compile(r'os\.getenv\(["\']([^"\']+)["\']'),
    ]
    seen: set[str] = set()
    lines = source.splitlines()

    for i, line in enumerate(lines, 1):
        for pat in patterns:
            for m in pat.finditer(line):
                key = m.group(1)
                if key in seen:
                    continue
                seen.add(key)
                params.append({
                    "key": key,
                    "source_type": "env",
                    "source_file": file_path,
                    "source_line": i,
                    "default_value": None,
                    "type": "str",
                })
    return params


def _extract_yaml_loads(tree: ast.AST, source: str, file_path: str) -> list[dict[str, Any]]:
    """Detect yaml.safe_load / yaml.load with file reads."""
    params: list[dict[str, Any]] = []
    # Simple regex approach for common patterns
    pattern = re.compile(r'(?:yaml\.(?:safe_load|load|full_load))\s*\(\s*open\(["\']([^"\']+)["\']')
    lines = source.splitlines()
    for i, line in enumerate(lines, 1):
        for m in pattern.finditer(line):
            config_file = m.group(1)
            params.append({
                "key": f"yaml_config:{config_file}",
                "source_type": "yaml",
                "source_file": file_path,
                "source_line": i,
                "default_value": None,
                "type": "dict",
            })
    return params


def _extract_class_constants(tree: ast.AST, file_path: str) -> list[dict[str, Any]]:
    """Extract class-level constants that could be configurable."""
    params: list[dict[str, Any]] = []
    # Heuristic: assignments in class bodies that are ALL_CAPS or look like config values
    # (numeric literals, short strings, boolean)

    class ClassConstVisitor(ast.NodeVisitor):
        def visit_ClassDef(self, node: ast.ClassDef):
            for child in node.body:
                if isinstance(child, ast.Assign):
                    for target in child.targets:
                        if isinstance(target, ast.Name):
                            name = target.id
                            # Only flag ALL_CAPS or specific config-like names
                            if name.isupper() or any(
                                kw in name.lower()
                                for kw in ["_size", "_dim", "_rate", "_threshold",
                                          "_scale", "_weight", "_path", "_dir"]
                            ):
                                try:
                                    val = ast.literal_eval(child.value)
                                except Exception:
                                    val = None
                                params.append({
                                    "key": f"{node.name}.{name}",
                                    "source_type": "class_attr",
                                    "source_file": file_path,
                                    "source_line": child.lineno,
                                    "default_value": repr(val) if val is not None else None,
                                    "type": type(val).__name__ if val is not None else "unknown",
                                })
            self.generic_visit(node)

    ClassConstVisitor().visit(tree)
    return params


def _deduplicate_params(params: list[dict]) -> list[dict]:
    """Deduplicate by key, keeping the first occurrence."""
    seen: set[str] = set()
    result = []
    for p in params:
        key = p["key"]
        if key not in seen:
            seen.add(key)
            result.append(p)
    return result


def extract_hardcoded_values(source: str, file_path: str) -> list[dict[str, Any]]:
    """Find hardcoded numeric/string values that might be significant parameters.

    Heuristic: look for "magic numbers" — numeric literals assigned to variables
    that are not obvious constants (e.g., not 0, 1, 2, True, False, None).
    """
    candidates: list[dict[str, Any]] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return candidates

    class MagicNumberVisitor(ast.NodeVisitor):
        def visit_Assign(self, node: ast.Assign):
            if not isinstance(node.value, ast.Constant):
                self.generic_visit(node)
                return
            val = node.value.value
            # Only flag non-trivial numbers
            if isinstance(val, (int, float)) and val not in (0, 1, 2, -1, 0.0, 1.0, True, False, None):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        candidates.append({
                            "key": target.id,
                            "source_type": "hardcoded",
                            "source_file": file_path,
                            "source_line": node.lineno,
                            "default_value": repr(val),
                            "type": type(val).__name__,
                        })
            self.generic_visit(node)

    MagicNumberVisitor().visit(tree)
    return candidates
