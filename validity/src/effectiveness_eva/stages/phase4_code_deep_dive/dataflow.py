"""Phase 4 — data flow analysis.

Traces how data moves between functions:
  - Direct function calls (AST-based)
  - Return value consumers
  - Parameter sources
  - Global/module-level state dependencies
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any


def trace_dataflow(
    func_source: str,
    func_qname: str,
    all_modules: dict[str, dict],
    wm_functions: dict[str, dict],
) -> dict[str, Any]:
    """Trace data flow for a single function.

    Returns: {inputs: [...], outputs: [...], call_graph: {...}}
    """
    result: dict[str, Any] = {
        "inputs": [],
        "outputs": [],
        "calls": [],  # functions this function calls
        "called_by": [],  # functions that call this function (pre-computed from import graph)
    }

    try:
        tree = ast.parse(func_source)
    except SyntaxError:
        return result

    # Find the target function node
    module_path = func_qname.split(":")[0]
    func_name = func_qname.split(":")[-1].split(".")[-1]

    func_node = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            func_node = node
            break

    if func_node is None:
        return result

    # Inputs: parameters + global reads
    seen_params: set[str] = set()
    for arg in func_node.args.args + func_node.args.posonlyargs:
        seen_params.add(arg.arg)
        ptype = ast.unparse(arg.annotation) if arg.annotation else None
        result["inputs"].append({
            "name": arg.arg,
            "source": "param",
            "type": ptype,
        })

    if func_node.args.vararg:
        result["inputs"].append({
            "name": f"*{func_node.args.vararg.arg}",
            "source": "param",
            "type": None,
        })
    if func_node.args.kwarg:
        result["inputs"].append({
            "name": f"**{func_node.args.kwarg.arg}",
            "source": "param",
            "type": None,
        })

    # Outputs: return value analysis
    return_visitor = _ReturnAnalyzer()
    return_visitor.visit(func_node)
    if return_visitor.returns_value:
        result["outputs"].append({
            "name": "return_value",
            "consumed_by": "caller",
            "type": return_visitor.return_type,
        })

    # Calls made by this function
    call_visitor = _CallCollector()
    call_visitor.visit(func_node)
    result["calls"] = call_visitor.calls

    # Global reads (Name nodes that aren't local)
    global_reader = _GlobalReadCollector(seen_params)
    global_reader.visit(func_node)
    for name, info in global_reader.global_reads.items():
        result["inputs"].append(info)

    # Called-by: cross-reference from wm_functions
    for other_qname, other_func in wm_functions.items():
        if other_qname == func_qname:
            continue
        calls_list = other_func.get("data_flow", {}).get("calls", [])
        if func_qname in calls_list or func_name in calls_list:
            result["called_by"].append(other_qname)

    return result


class _ReturnAnalyzer(ast.NodeVisitor):
    """Analyzes return statements to determine if and what is returned."""

    def __init__(self):
        self.returns_value = False
        self.return_type = None

    def visit_Return(self, node: ast.Return):
        if node.value is not None:
            self.returns_value = True
            if isinstance(node.value, ast.Name):
                self.return_type = node.value.id
            elif isinstance(node.value, ast.Constant):
                self.return_type = type(node.value.value).__name__
            elif isinstance(node.value, ast.Call):
                if isinstance(node.value.func, ast.Name):
                    self.return_type = node.value.func.id
        self.generic_visit(node)


class _CallCollector(ast.NodeVisitor):
    """Collects all function calls within a function body."""

    def __init__(self):
        self.calls: list[str] = []

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name):
            self.calls.append(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            # For obj.method() calls, record the full attribute chain
            try:
                self.calls.append(ast.unparse(node.func))
            except Exception:
                if isinstance(node.func.attr, str):
                    self.calls.append(node.func.attr)
        self.generic_visit(node)


class _GlobalReadCollector(ast.NodeVisitor):
    """Collects non-local name reads."""

    def __init__(self, local_names: set[str]):
        self.local_names = local_names
        self.global_reads: dict[str, dict] = {}

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Load) and node.id not in self.local_names:
            if node.id not in self.global_reads:
                self.global_reads[node.id] = {
                    "name": node.id,
                    "source": "global",
                    "type": None,
                }
        self.generic_visit(node)


def build_call_graph(wm_functions: dict[str, dict]) -> dict[str, list[str]]:
    """Build a forward call graph from all functions in WM.

    Returns: {caller_qname: [callee_qnames]}
    """
    graph: dict[str, list[str]] = {}
    for qname, func in wm_functions.items():
        calls = func.get("data_flow", {}).get("calls", [])
        if calls:
            graph[qname] = calls
    return graph
