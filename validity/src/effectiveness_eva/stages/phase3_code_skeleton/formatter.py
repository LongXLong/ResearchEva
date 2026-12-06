"""Phase 3 — skeleton text formatter.

Generates human-readable code skeleton text for LLM consumption,
similar to SWE-agent's filemap tool output.
"""

from __future__ import annotations


def format_skeleton_text(skeleton: dict) -> str:
    """Format a code skeleton dict as human-readable text.

    Output format:
      - Imports on single lines.
      - Functions: decorators, def signature, docstring, elision note.
      - Classes: decorators, class name(bases), docstring, methods.
    """
    lines: list[str] = []

    # Imports
    for imp in skeleton.get("imports", []):
        lines.append(f"  {imp['text']}")

    if skeleton.get("imports"):
        lines.append("")

    # Functions
    for func in skeleton.get("functions", []):
        _format_function(func, lines)
        lines.append("")

    # Classes
    for cls in skeleton.get("classes", []):
        _format_class(cls, lines)
        lines.append("")

    return "\n".join(lines)


def _format_function(func: dict, lines: list[str]) -> None:
    """Append a formatted function skeleton to lines."""
    # Blueprint relevance annotation
    bp_tags = ""
    if func.get("blueprint_relevance"):
        ids = [r["info_need_id"] for r in func["blueprint_relevance"]]
        bp_tags = f"  [Blueprint: {', '.join(ids)}]"

    # Decorators
    for dec in func.get("decorators", []):
        lines.append(f"  @{dec}")

    # Parameters
    params_str = ", ".join(
        _format_param(p) for p in func.get("parameters", [])
    )

    # Return type
    return_str = ""
    if func.get("return_type"):
        return_str = f" -> {func['return_type']}"

    async_kw = "async " if func.get("is_async") else ""

    lines.append(f"  {async_kw}def {func['name']}({params_str}){return_str}:{bp_tags}")

    # Docstring
    if func.get("docstring_preview"):
        lines.append(f'    """{func["docstring_preview"]}"""')

    # Elision note
    body_lines = func.get("body_line_count", 0)
    if body_lines <= 0:
        lines.append("    ... (no body)")
    elif body_lines < 5:
        lines.append(f"    ... ({body_lines} lines, short — consider reading)")
    elif body_lines <= 20:
        lines.append(f"    ... eliding {body_lines} lines ...")
    elif body_lines <= 100:
        lines.append(f"    ... eliding {body_lines} lines (medium, consider reading) ...")
    else:
        lines.append(f"    ... eliding {body_lines} lines [LARGE — split reads recommended] ...")


def _format_class(cls: dict, lines: list[str]) -> None:
    """Append a formatted class skeleton to lines."""
    bp_tags = ""
    if cls.get("blueprint_relevance"):
        ids = [r["info_need_id"] for r in cls["blueprint_relevance"]]
        bp_tags = f"  [Blueprint: {', '.join(ids)}]"

    for dec in cls.get("decorators", []):
        lines.append(f"  @{dec}")

    bases_str = ", ".join(cls.get("base_classes", []))
    if bases_str:
        lines.append(f"  class {cls['name']}({bases_str}):{bp_tags}")
    else:
        lines.append(f"  class {cls['name']}:{bp_tags}")

    if cls.get("docstring_preview"):
        lines.append(f'    """{cls["docstring_preview"]}"""')

    if cls.get("attributes"):
        for attr in cls["attributes"]:
            t = f": {attr['type']}" if attr.get("type") else ""
            lines.append(f"    {attr['name']}{t}")

    if cls.get("methods"):
        lines.append("")  # blank before methods
        for method in cls["methods"]:
            # Indent methods by 4 extra spaces
            _indent_format_function(method, lines)


def _indent_format_function(func: dict, lines: list[str]) -> None:
    """Format a method within a class (with extra indent)."""
    for dec in func.get("decorators", []):
        lines.append(f"    @{dec}")

    params_str = ", ".join(_format_param(p) for p in func.get("parameters", []))
    return_str = f" -> {func['return_type']}" if func.get("return_type") else ""
    async_kw = "async " if func.get("is_async") else ""

    lines.append(f"    {async_kw}def {func['name']}({params_str}){return_str}:")

    if func.get("docstring_preview"):
        lines.append(f'      """{func["docstring_preview"]}"""')

    body_lines = func.get("body_line_count", 0)
    if body_lines < 5:
        lines.append(f"      ... ({body_lines} lines)")
    else:
        lines.append(f"      ... eliding {body_lines} lines ...")


def _format_param(param: dict) -> str:
    """Format a single parameter."""
    name = param["name"]
    if param.get("type"):
        s = f"{name}: {param['type']}"
    else:
        s = name
    if param.get("default") is not None:
        s += f" = {param['default']}"
    return s


def format_skeleton_brief(skeleton: dict, max_funcs: int = 50) -> str:
    """Format a brief version of the skeleton — function signatures only."""
    lines: list[str] = []
    lines.append(f"File: {skeleton['path']}")
    lines.append(f"  Functions: {len(skeleton.get('functions', []))}")
    lines.append(f"  Classes:   {len(skeleton.get('classes', []))}")
    lines.append("-" * 60)

    for func in skeleton.get("functions", [])[:max_funcs]:
        _format_signature_line(func, lines)

    if len(skeleton.get("functions", [])) > max_funcs:
        lines.append(f"  ... and {len(skeleton['functions']) - max_funcs} more functions")

    return "\n".join(lines)


def _format_signature_line(func: dict, lines: list[str]) -> None:
    """Format a single-line function signature."""
    params_str = ", ".join(
        f"{p['name']}: {p['type'] or 'Any'}" for p in func.get("parameters", [])
    )
    return_str = f" -> {func['return_type']}" if func.get("return_type") else ""
    priority = _max_priority(func)
    priority_mark = f" [{priority}]" if priority else ""
    lines.append(f"  def {func['name']}({params_str}){return_str}:{priority_mark}")


def _max_priority(func: dict) -> str:
    """Get the highest priority from blueprint relevance."""
    priorities = []
    for rel in func.get("blueprint_relevance", []):
        priorities.append(rel.get("priority", ""))
    for p in ["critical", "high", "medium", "low"]:
        if p in priorities:
            return p
    return ""
