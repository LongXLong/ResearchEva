"""Phase 2 module — import graph builder.

Deterministic AST-based extraction of import statements from Python files.
Builds both forward (imports) and reverse (imported_by) indices.
"""

from __future__ import annotations

import ast
from pathlib import Path


def extract_imports(source: str, module_path: str, code_root: Path) -> list[dict]:
    """Extract all import statements from Python source.

    Returns a list of {module, names, level} dicts.
    level=0 means external library; level>0 means project-internal relative import.
    """
    imports: list[dict] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return imports

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append({
                    "module": alias.name,
                    "names": [alias.asname or alias.name],
                    "level": 0,
                })
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:
                continue
            level = node.level or 0
            names = []
            for alias in node.names:
                names.append(alias.asname or alias.name)
            imports.append({
                "module": node.module,
                "names": names,
                "level": level,
            })
    return imports


def resolve_relative_import(importer_path: str, imp: dict, code_root: Path) -> str | None:
    """Resolve a project-internal relative import to an absolute module path."""
    if imp["level"] == 0:
        return None

    importer = Path(importer_path)
    importer_dir = importer.parent
    module_parts = imp["module"].split(".") if imp["module"] else []

    # Go up 'level-1' directories, then down into the module path
    levels_up = imp["level"] - 1
    target_dir = importer_dir
    for _ in range(levels_up):
        target_dir = target_dir.parent

    if module_parts:
        target_path = target_dir / ("/".join(module_parts))
    else:
        target_path = target_dir

    # Try .py file
    py_path = target_path.with_suffix(".py") if not str(target_path).endswith(".py") else target_path
    if (code_root / py_path).exists():
        return str(py_path)

    # Try __init__.py in directory
    init_path = target_path / "__init__.py"
    if (code_root / init_path).exists():
        return str(init_path)

    return None


def build_import_graph(py_files: list[Path], code_root: Path) -> dict[str, dict]:
    """Build the full import graph for a set of Python files.

    Returns a dict mapping relative module path → {imports: [...], imported_by: [...]}.
    imports and imported_by lists contain relative paths (project-internal only) and
    dicts (external with {module, names}).
    """
    graph: dict[str, dict] = {}

    for file_path in py_files:
        rel_path = str(file_path.relative_to(code_root))
        source = file_path.read_text(encoding="utf-8", errors="replace")
        graph[rel_path] = {
            "imports": [],
            "imported_by": [],
        }
        raw_imports = extract_imports(source, rel_path, code_root)
        for imp in raw_imports:
            if imp["level"] > 0:
                resolved = resolve_relative_import(rel_path, imp, code_root)
                if resolved:
                    graph[rel_path]["imports"].append({"module": resolved, "names": imp["names"], "internal": True})
                else:
                    graph[rel_path]["imports"].append({"module": imp["module"], "names": imp["names"], "internal": False})
            else:
                graph[rel_path]["imports"].append({"module": imp["module"], "names": imp["names"], "internal": False})

    # Build reverse index (imported_by)
    for mod_path, info in graph.items():
        for imp in info["imports"]:
            if imp.get("internal") and imp["module"] in graph:
                graph[imp["module"]].setdefault("imported_by", [])
                if mod_path not in graph[imp["module"]]["imported_by"]:
                    graph[imp["module"]]["imported_by"].append(mod_path)

    return graph
