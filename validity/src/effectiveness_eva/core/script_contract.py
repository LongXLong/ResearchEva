"""Validation contract for generated evaluation scripts."""

from __future__ import annotations

import ast
import re
from typing import Any


def validate_generated_script(source: str, plan: dict[str, Any] | None = None) -> list[str]:
    """Return contract violations for a generated evaluation script.

    The contract is deliberately stricter than generic Python validity because
    downstream phases treat these scripts as experiment runners. A script must
    preserve subprocess stdout/stderr, fail loudly on real execution failure,
    and must not turn missing metrics into fabricated zero values.
    """
    issues: list[str] = []
    if not source or not source.strip():
        return ["script source is empty"]

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"script is not valid Python: {exc}"]

    if not _has_main_entry(tree):
        issues.append("script must define main()")
    if not _calls_main_entry(tree):
        issues.append("script must call main()")
    if not _prints_json(tree):
        issues.append("script must print structured JSON output")

    if _uses_subprocess(tree):
        issues.extend(_subprocess_contract_issues(tree))

    expected_metrics = []
    if plan:
        expected_metrics = [
            str(metric)
            for metric in plan.get("expected_metrics", []) or []
            if str(metric).strip()
        ]
    issues.extend(_metric_default_issues(tree, source, expected_metrics))
    if _reports_success_with_empty_metrics(tree):
        issues.append("script must not report success with empty metrics")

    return issues


def _has_main_entry(tree: ast.AST) -> bool:
    return any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in ast.walk(tree))


def _calls_main_entry(tree: ast.AST) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "main"
        for node in ast.walk(tree)
    )


def _prints_json(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "print":
            if "json.dumps" in ast.unparse(node):
                return True
            if node.args and isinstance(node.args[0], ast.Call):
                call = node.args[0]
                if isinstance(call.func, ast.Attribute) and call.func.attr in {"dumps", "dump"}:
                    return True
    return False


def _uses_subprocess(tree: ast.AST) -> bool:
    return any(_is_subprocess_run(node) for node in ast.walk(tree) if isinstance(node, ast.Call))


def _subprocess_contract_issues(tree: ast.AST) -> list[str]:
    issues: list[str] = []
    parent_map = _parent_map(tree)
    checked_names = _names_with_returncode_checks(tree)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _is_subprocess_run(node):
            continue
        if _has_check_true(node):
            issues.append("subprocess.run must not use check=True; capture output and check returncode explicitly")
        if not _captures_output(node):
            issues.append("subprocess.run must capture stdout/stderr for diagnosis and metric extraction")
        if not _uses_text_output(node):
            issues.append("subprocess.run must use text=True or universal_newlines=True")
        if _has_check_true(node):
            continue
        assigned = _assigned_name(node, parent_map)
        if assigned and assigned in checked_names:
            continue
        issues.append("subprocess.run result must use check=True or check returncode and fail non-zero")

    return issues


def _is_subprocess_run(node: ast.Call) -> bool:
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "run"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "subprocess"
    )


def _has_check_true(node: ast.Call) -> bool:
    for kw in node.keywords:
        if kw.arg == "check" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
            return True
    return False


def _captures_output(node: ast.Call) -> bool:
    has_stdout = False
    has_stderr = False
    for kw in node.keywords:
        if kw.arg == "capture_output" and isinstance(kw.value, ast.Constant):
            if kw.value.value is True:
                return True
        if kw.arg == "stdout":
            has_stdout = True
        if kw.arg == "stderr":
            has_stderr = True
    return has_stdout and has_stderr


def _uses_text_output(node: ast.Call) -> bool:
    for kw in node.keywords:
        if kw.arg in {"text", "universal_newlines"} and isinstance(kw.value, ast.Constant):
            if kw.value.value is True:
                return True
    return False


def _assigned_name(node: ast.AST, parent_map: dict[ast.AST, ast.AST]) -> str:
    parent = parent_map.get(node)
    if isinstance(parent, ast.Assign):
        for target in parent.targets:
            if isinstance(target, ast.Name):
                return target.id
    if isinstance(parent, ast.AnnAssign) and isinstance(parent.target, ast.Name):
        return parent.target.id
    return ""


def _names_with_returncode_checks(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or node.attr != "returncode":
            continue
        if isinstance(node.value, ast.Name):
            names.add(node.value.id)
    return names


def _metric_default_issues(tree: ast.AST, source: str, expected_metrics: list[str]) -> list[str]:
    issues: list[str] = []
    if _has_none_to_zero_assignment(tree):
        issues.append("missing metrics must not be converted to 0.0")

    if re.search(r"\bor\s+0(?:\.0)?\b", source):
        issues.append("metric fallback using 'or 0.0' is not allowed")

    if expected_metrics and _dict_sets_expected_metrics_to_zero(tree, expected_metrics):
        issues.append("expected metrics must not be hard-coded to zero")

    return issues



def _reports_success_with_empty_metrics(tree: ast.AST) -> bool:
    """Return True when a script can only report success with empty metrics."""
    return _has_success_empty_metrics_dict(tree) and not _updates_metrics(tree)


def _has_success_empty_metrics_dict(tree: ast.AST) -> bool:
    """Detect literal payloads initialized as {status: success, metrics: {}}."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        status_is_success = False
        metrics_is_empty = False
        for key, value in zip(node.keys, node.values):
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                continue
            if key.value == "status" and isinstance(value, ast.Constant):
                status_is_success = str(value.value).lower() == "success"
            if key.value == "metrics" and isinstance(value, ast.Dict):
                metrics_is_empty = not value.keys
        if status_is_success and metrics_is_empty:
            return True
    return False


def _updates_metrics(tree: ast.AST) -> bool:
    """Detect later metric population via assignment or mutation."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"update", "append", "extend", "setdefault"}:
                if "metrics" in ast.unparse(node.func.value):
                    return True
        if isinstance(node, ast.Assign):
            if any(_target_updates_metrics(target) for target in node.targets):
                return True
        if isinstance(node, ast.AnnAssign) and _target_updates_metrics(node.target):
            return True
        if isinstance(node, ast.AugAssign) and _target_updates_metrics(node.target):
            return True
    return False


def _target_updates_metrics(target: ast.AST) -> bool:
    """Check whether an assignment target writes into a metrics container."""
    try:
        rendered = ast.unparse(target)
    except Exception:
        return False
    return "metrics" in rendered and ("[" in rendered or "." in rendered)

def _has_none_to_zero_assignment(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        if "None" not in ast.unparse(node.test):
            continue
        for child in node.body:
            if isinstance(child, (ast.Assign, ast.AnnAssign)) and _assigned_zero(child):
                return True
    return False


def _assigned_zero(node: ast.Assign | ast.AnnAssign) -> bool:
    value = node.value
    return isinstance(value, ast.Constant) and value.value in {0, 0.0}


def _dict_sets_expected_metrics_to_zero(tree: ast.AST, expected_metrics: list[str]) -> bool:
    expected = {metric.lower() for metric in expected_metrics}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                continue
            if key.value.lower() in expected and isinstance(value, ast.Constant) and value.value in {0, 0.0}:
                return True
    return False


def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    mapping: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            mapping[child] = parent
    return mapping
