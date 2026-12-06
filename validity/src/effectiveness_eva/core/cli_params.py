"""Static CLI parameter extraction and binding helpers."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any


def extract_cli_parameters(path: Path | None = None, source: str | None = None) -> list[dict[str, Any]]:
    """Extract argparse/click parameters as structured dictionaries."""
    if source is None:
        if path is None or not path.exists():
            return []
        source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _extract_cli_parameters_regex(source)

    params: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_add_argument_call(node):
            parsed = _parse_argparse_call(node)
            if parsed:
                params.append(parsed)
        if isinstance(node, ast.FunctionDef):
            params.extend(_parse_click_decorators(node.decorator_list))
    if not params:
        params = _extract_cli_parameters_regex(source)
    return _dedupe_params(params)


def find_cli_param(parameters: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    """Find a parameter by flag, dest, key, or normalized spelling."""
    wanted = _norm_name(name)
    for param in parameters:
        aliases = [param.get("dest", ""), param.get("key", "")]
        aliases.extend(param.get("flags", []) or [])
        if any(_norm_name(alias) == wanted for alias in aliases):
            return param
    return None


def normalize_cli_value(param: dict[str, Any], value: Any) -> Any:
    """Normalize enum-like values against extracted choices."""
    choices = param.get("choices") or []
    if isinstance(value, str) and choices:
        by_lower = {str(choice).lower(): choice for choice in choices}
        return by_lower.get(value.lower(), value)
    return value


def cli_args_for_bindings(bindings: dict[str, Any], parameters: list[dict[str, Any]]) -> list[str]:
    args: list[str] = []
    for key, raw_value in bindings.items():
        param = find_cli_param(parameters, key)
        if not param:
            continue
        flag = _preferred_flag(param)
        if not flag:
            continue
        value = normalize_cli_value(param, raw_value)
        if _is_boolean_flag(param, value):
            if bool(value):
                args.append(flag)
            continue
        if flag.startswith("-"):
            args.extend([flag, str(value)])
        else:
            args.append(str(value))
    return args


def default_bindings(parameters: list[dict[str, Any]]) -> dict[str, Any]:
    """Return parameters that have safe default values."""
    bindings: dict[str, Any] = {}
    for param in parameters:
        if param.get("required"):
            continue
        default = param.get("default")
        if default is None or default == "":
            continue
        dest = param.get("dest") or param.get("key")
        if dest:
            bindings[str(dest)] = default
    return bindings


def required_without_defaults(parameters: list[dict[str, Any]]) -> list[str]:
    """Return required CLI names that need user/planner supplied values."""
    missing: list[str] = []
    for param in parameters:
        if param.get("required") and param.get("default") in (None, ""):
            missing.append(_preferred_flag(param) or str(param.get("dest") or param.get("key")))
    return sorted(set(item for item in missing if item))


def _is_add_argument_call(node: ast.Call) -> bool:
    return isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"


def _parse_argparse_call(node: ast.Call) -> dict[str, Any] | None:
    flags = [
        value
        for value in (_literal(arg) for arg in node.args)
        if isinstance(value, str) and value
    ]
    if not flags:
        return None
    kwargs = {kw.arg: _literal(kw.value) for kw in node.keywords if kw.arg}
    dest = str(kwargs.get("dest") or _dest_from_flags(flags))
    choices = _literal_choices(kwargs.get("choices"))
    default = kwargs.get("default")
    required = bool(kwargs.get("required")) or (_is_positional(flags) and default is None and kwargs.get("nargs") not in {"?", "*"})
    return {
        "flags": flags,
        "dest": dest,
        "key": dest,
        "default": default,
        "required": required,
        "type": _type_name(kwargs.get("type")),
        "choices": choices,
        "nargs": kwargs.get("nargs"),
        "source_line": getattr(node, "lineno", 0),
        "source_type": "argparse",
    }


def _parse_click_decorators(decorators: list[ast.expr]) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for dec in decorators:
        if not isinstance(dec, ast.Call) or not isinstance(dec.func, ast.Attribute):
            continue
        if dec.func.attr not in {"option", "argument"}:
            continue
        flags = [
            value
            for value in (_literal(arg) for arg in dec.args)
            if isinstance(value, str) and value
        ]
        if not flags:
            continue
        kwargs = {kw.arg: _literal(kw.value) for kw in dec.keywords if kw.arg}
        dest = str(kwargs.get("param_decls") or _dest_from_flags(flags))
        parsed.append({
            "flags": flags,
            "dest": dest,
            "key": dest,
            "default": kwargs.get("default"),
            "required": bool(kwargs.get("required") or dec.func.attr == "argument"),
            "type": _type_name(kwargs.get("type")),
            "choices": _literal_choices(kwargs.get("choices")),
            "nargs": kwargs.get("nargs"),
            "source_line": getattr(dec, "lineno", 0),
            "source_type": "click",
        })
    return parsed


def _extract_cli_parameters_regex(source: str) -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []
    for match in re.finditer(r"add_argument\((.*?)\)", source, flags=re.DOTALL):
        body = match.group(1)
        flags = re.findall(r"['\"](-{0,2}[A-Za-z0-9_-]+)['\"]", body)
        if not flags:
            continue
        params.append({
            "flags": flags,
            "dest": _dest_from_flags(flags),
            "key": _dest_from_flags(flags),
            "default": _regex_default(body),
            "required": "required=True" in body,
            "type": _regex_kw_name(body, "type"),
            "choices": re.findall(r"['\"]([^'\"]+)['\"]", re.search(r"choices\s*=\s*\[([^\]]+)\]", body, flags=re.DOTALL).group(1)) if re.search(r"choices\s*=\s*\[([^\]]+)\]", body, flags=re.DOTALL) else [],
            "nargs": _regex_default(body, "nargs"),
            "source_line": source[:match.start()].count("\n") + 1,
            "source_type": "argparse",
        })
    return params


def _literal(node: ast.AST | Any) -> Any:
    if isinstance(node, ast.AST):
        try:
            return ast.literal_eval(node)
        except (ValueError, TypeError):
            if isinstance(node, ast.Name):
                return node.id
            if isinstance(node, ast.Attribute):
                return ast.unparse(node)
            return None
    return node


def _literal_choices(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return []


def _type_name(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.split(".")[-1]
    return type(value).__name__


def _dest_from_flags(flags: list[str]) -> str:
    preferred = next((flag for flag in flags if flag.startswith("--")), flags[0])
    return preferred.lstrip("-").replace("-", "_")


def _preferred_flag(param: dict[str, Any]) -> str:
    flags = [str(flag) for flag in param.get("flags", []) or []]
    return next((flag for flag in flags if flag.startswith("--")), flags[0] if flags else "")


def _is_positional(flags: list[str]) -> bool:
    return bool(flags) and not flags[0].startswith("-")


def _is_boolean_flag(param: dict[str, Any], value: Any) -> bool:
    action = str(param.get("action", ""))
    return isinstance(value, bool) or action in {"store_true", "store_false"}


def _regex_default(body: str, key: str = "default") -> Any:
    match = re.search(rf"{key}\s*=\s*(['\"])(.*?)\1", body)
    if match:
        return match.group(2)
    match = re.search(rf"{key}\s*=\s*([-+]?\d+(?:\.\d+)?)", body)
    if match:
        raw = match.group(1)
        return float(raw) if "." in raw else int(raw)
    return None


def _regex_kw_name(body: str, key: str) -> str:
    match = re.search(rf"{key}\s*=\s*([A-Za-z_][A-Za-z0-9_\.]*)", body)
    return match.group(1).split(".")[-1] if match else ""


def _norm_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _dedupe_params(params: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: dict[str, dict[str, Any]] = {}
    for param in params:
        key = str(param.get("dest") or param.get("key") or param.get("flags", [""])[0])
        if key and key not in deduped:
            deduped[key] = param
    return list(deduped.values())
