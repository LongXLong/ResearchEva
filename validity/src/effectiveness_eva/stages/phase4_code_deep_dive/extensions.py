"""Phase 4 — extension point detection.

Detects places in code where experiments can hook in, override, or extend behavior:
  - Registry patterns (e.g., @register, Registry class)
  - Factory patterns (e.g., build_model, create_optimizer)
  - Config switches (if/else on config values)
  - Hardcoded block lists (approach lists, model lists)
  - Abstract base classes
  - Decorator-based registration
"""

from __future__ import annotations

import ast
import re
from typing import Any


def detect_extension_points(source: str, file_path: str) -> list[dict[str, Any]]:
    """Detect extension points in a Python source file.

    Returns list of {type, name, location, description, access_pattern}.
    """
    extensions: list[dict[str, Any]] = []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return extensions

    lines = source.splitlines()

    # 1. Registry patterns
    extensions.extend(_detect_registries(tree, lines, file_path))

    # 2. Factory functions
    extensions.extend(_detect_factories(tree, lines, file_path))

    # 3. Config switches
    extensions.extend(_detect_config_switches(tree, lines, file_path))

    # 4. Hardcoded lists (candidate registry keys)
    extensions.extend(_detect_hardcoded_lists(tree, lines, file_path))

    # 5. Abstract methods
    extensions.extend(_detect_abstract_methods(tree, lines, file_path))

    # 6. Decorator patterns
    extensions.extend(_detect_decorator_hooks(tree, lines, file_path))

    return _deduplicate_extensions(extensions)


def _detect_registries(tree: ast.AST, lines: list[str], file_path: str) -> list[dict]:
    """Detect registry patterns: dict-based registries, list appends, decorator registrations."""
    results: list[dict] = []
    source = "\n".join(lines)

    # Look for registry dict definitions: REGISTRY = {}  or  _MODELS = {}
    registry_pattern = re.compile(
        r'^(\w*(?:REGISTRY|registry|_REGISTER|_MAP|_DICT|_TABLE)\w*)\s*=\s*[\{(\[]',
        re.MULTILINE,
    )
    for m in registry_pattern.finditer(source):
        name = m.group(1)
        lineno = source[:m.start()].count("\n") + 1
        results.append({
            "type": "registry",
            "name": name,
            "location": f"{file_path}:{lineno}",
            "description": f"Registry dict/list: {name}. New entries can be added to extend system behavior.",
            "access_pattern": f"{name}['new_key'] = new_value  # or {name}.register(new_item)",
        })

    # Look for register functions
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and "register" in node.name.lower():
            results.append({
                "type": "registry",
                "name": node.name,
                "location": f"{file_path}:{node.lineno}",
                "description": f"Registration function: {node.name}",
                "access_pattern": f"{node.name}(new_item)",
            })

    return results


def _detect_factories(tree: ast.AST, lines: list[str], file_path: str) -> list[dict]:
    """Detect factory functions: build_*, create_*, make_*, get_*."""
    results: list[dict] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            name_lower = node.name.lower()
            factory_prefixes = ("build_", "create_", "make_", "construct_", "get_", "load_")
            if any(name_lower.startswith(p) for p in factory_prefixes):
                # Check if it uses config to select implementation
                body_source = _get_node_source(node, lines)
                has_config_switch = any(
                    kw in body_source.lower()
                    for kw in ["if ", "elif ", "switch", "config", "cfg", "getattr"]
                )
                if has_config_switch:
                    results.append({
                        "type": "factory",
                        "name": node.name,
                        "location": f"{file_path}:{node.lineno}",
                        "description": f"Factory function with config-based dispatch: {node.name}",
                        "access_pattern": f"Extend {node.name} by adding a new branch in the if/elif chain or registering a new builder.",
                    })

    return results


def _detect_config_switches(tree: ast.AST, lines: list[str], file_path: str) -> list[dict]:
    """Detect if/elif chains that dispatch on config values."""
    results: list[dict] = []
    source = "\n".join(lines)

    # Heuristic: consecutive if/elif blocks checking cfg.* or config.*
    pattern = re.compile(
        r'(\b(?:cfg|config|conf|self\.\w+)\s*(?:\.\w+|\[["\']?\w+["\']?\]))',
    )

    class ConfigSwitchVisitor(ast.NodeVisitor):
        def visit_If(self, node: ast.If):
            if isinstance(node.test, ast.Compare):
                left = ast.unparse(node.test.left) if hasattr(ast, 'unparse') else ""
                if re.search(r'(cfg|config|conf)\b', left):
                    results.append({
                        "type": "config_switch",
                        "name": f"config_dispatch_{node.lineno}",
                        "location": f"{file_path}:{node.lineno}",
                        "description": f"Config-based dispatch at line {node.lineno}",
                        "access_pattern": f"Add a new branch or register a new handler for this config value.",
                    })
            self.generic_visit(node)

    ConfigSwitchVisitor().visit(tree)
    return results


def _detect_hardcoded_lists(tree: ast.AST, lines: list[str], file_path: str) -> list[dict]:
    """Detect hardcoded lists/dicts that could become registries."""
    results: list[dict] = []

    class HardcodedListVisitor(ast.NodeVisitor):
        def visit_Assign(self, node: ast.Assign):
            # Look for LIST = [...], DICT = {...} at module level
            if not isinstance(node.value, (ast.List, ast.Dict)):
                self.generic_visit(node)
                return
            for target in node.targets:
                if isinstance(target, ast.Name):
                    name = target.id
                    # Only flag if it looks like a collection of items (not simple config)
                    if isinstance(node.value, ast.List) and len(node.value.elts) >= 3:
                        # Check if elements are strings (likely identifiers)
                        string_elts = [
                            e.value for e in node.value.elts
                            if isinstance(e, ast.Constant) and isinstance(e.value, str)
                        ]
                        if len(string_elts) >= 2:
                            results.append({
                                "type": "hardcoded",
                                "name": name,
                                "location": f"{file_path}:{node.lineno}",
                                "description": f"Hardcoded list of {len(string_elts)} items (e.g., {', '.join(string_elts[:3])}...). Could be made configurable or registrable.",
                                "access_pattern": f"Add new items to {name} list to extend functionality.",
                            })
                    elif isinstance(node.value, ast.Dict) and len(node.value.keys) >= 3:
                        results.append({
                            "type": "hardcoded",
                            "name": name,
                            "location": f"{file_path}:{node.lineno}",
                            "description": f"Hardcoded dict with {len(node.value.keys)} entries. Could become a registry.",
                            "access_pattern": f"Add new key-value pairs to {name} dict to extend functionality.",
                        })
            self.generic_visit(node)

    HardcodedListVisitor().visit(tree)
    return results


def _detect_abstract_methods(tree: ast.AST, lines: list[str], file_path: str) -> list[dict]:
    """Detect abstract methods in ABCs."""
    results: list[dict] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Name) and dec.id == "abstractmethod":
                    results.append({
                        "type": "abstract_method",
                        "name": node.name,
                        "location": f"{file_path}:{node.lineno}",
                        "description": f"Abstract method requiring implementation: {node.name}",
                        "access_pattern": f"Subclass and implement {node.name} to provide custom behavior.",
                    })
                elif isinstance(dec, ast.Attribute) and dec.attr == "abstractmethod":
                    results.append({
                        "type": "abstract_method",
                        "name": node.name,
                        "location": f"{file_path}:{node.lineno}",
                        "description": f"Abstract method requiring implementation: {node.name}",
                        "access_pattern": f"Subclass and implement {node.name} to provide custom behavior.",
                    })

    return results


def _detect_decorator_hooks(tree: ast.AST, lines: list[str], file_path: str) -> list[dict]:
    """Detect decorator-based hook patterns."""
    results: list[dict] = []
    # Common hook decorator patterns
    hook_decorators = {"hook", "register", "callback", "handler", "listener"}

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                dec_name = ""
                if isinstance(dec, ast.Name):
                    dec_name = dec.id
                elif isinstance(dec, ast.Attribute):
                    dec_name = dec.attr
                elif isinstance(dec, ast.Call):
                    if isinstance(dec.func, ast.Name):
                        dec_name = dec.func.id
                    elif isinstance(dec.func, ast.Attribute):
                        dec_name = dec.func.attr

                if any(hk in dec_name.lower() for hk in hook_decorators):
                    results.append({
                        "type": "decorator",
                        "name": f"{dec_name} → {node.name}",
                        "location": f"{file_path}:{node.lineno}",
                        "description": f"Decorator-based registration: @{dec_name} on {node.name}",
                        "access_pattern": f"Use @{dec_name} to register new functions.",
                    })

    return results


def _get_node_source(node: ast.AST, lines: list[str]) -> str:
    """Get the source text for an AST node."""
    if hasattr(node, 'lineno') and hasattr(node, 'end_lineno'):
        return "\n".join(lines[node.lineno - 1:node.end_lineno])
    return ""


def _deduplicate_extensions(extensions: list[dict]) -> list[dict]:
    """Deduplicate by location."""
    seen: set[str] = set()
    result = []
    for ext in extensions:
        loc = ext["location"]
        if loc not in seen:
            seen.add(loc)
            result.append(ext)
    return result
