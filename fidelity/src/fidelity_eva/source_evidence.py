"""Bounded source excerpts and explicit call-site argument provenance."""

from __future__ import annotations

import ast
import re
import textwrap


def source_excerpt(text: str, *, limit: int = 6000, start_line: int = 1,
                   terms: set[str] | None = None,
                   focus_lines: set[int] | None = None) -> tuple[str, bool]:
    excerpt, cut, _ = source_excerpt_with_ranges(
        text, limit=limit, start_line=start_line, terms=terms, focus_lines=focus_lines,
    )
    return excerpt, cut


def source_line_numbers(text: str, start_line: int,
                        line_ranges: list[list[int]] | None = None) -> list[int | None]:
    """Restore exact line identities across an already abbreviated excerpt."""
    lines = text.splitlines()
    markers = {"[intervening source lines omitted]", "[remaining source lines omitted]"}
    if line_ranges is None:
        if any(line in markers for line in lines):
            return [None] * len(lines)
        return list(range(start_line, start_line + len(lines)))
    numbers = iter(number for first, last in line_ranges for number in range(first, last + 1))
    return [None if line in markers else next(numbers, None) for line in lines]


def _line_ranges(numbers: list[int | None]) -> list[list[int]]:
    ranges: list[list[int]] = []
    for number in numbers:
        if number is None:
            continue
        if ranges and ranges[-1][1] + 1 == number:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ranges


def source_statement_plan(text: str, start_line: int = 1) -> tuple[list[list[int]], list[int]]:
    """Syntactic packing hints, not proof of execution or semantic correctness.

    Keep leaf statements and control headers atomic. Prefer calls connected by
    local values, including mutations and result consumers, over isolated calls.
    Nested definitions belong to separately retrieved components.
    """
    if len(text) > 200_000:
        return [], []
    try:
        tree = ast.parse(textwrap.dedent(text))
    except (SyntaxError, ValueError, RecursionError):
        return [], []
    groups: list[list[int]] = []
    records: list[tuple[int, set[str], set[str], bool]] = []

    def visit(node: ast.AST, root: bool = False) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not root:
            return
        if isinstance(node, ast.stmt):
            # Compound statements expose their header separately from the body.
            children = [child for child in ast.iter_child_nodes(node) if isinstance(child, ast.stmt)]
            end = min(child.lineno for child in children) - 1 if children else node.end_lineno
            if end and end >= node.lineno:
                groups.append([start_line + node.lineno - 1, start_line + end - 1])
            expressions = [child for child in ast.iter_child_nodes(node)
                           if not isinstance(child, (ast.stmt, ast.ExceptHandler))]
            nodes = [item for child in expressions for item in ast.walk(child)]
            reads = {item.id for item in nodes if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)}
            writes = {item.id for item in nodes if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)}
            records.append((start_line + node.lineno - 1, reads, writes,
                            any(isinstance(item, ast.Call) for item in nodes) or isinstance(node, ast.Return)))
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.stmt, ast.ExceptHandler)):
                visit(child)

    for node in tree.body:
        visit(node, root=True)
    producers: dict[str, int] = {}
    priority: set[int] = set()
    for line, reads, writes, operation in records:
        linked = {producers[name] for name in reads if name in producers}
        if operation and linked:
            priority.update(linked | {line})
        for name in writes:
            # Plain assignments (e.g. an empty output list) also feed consumers.
            producers[name] = line
    return groups, sorted(priority)


def source_excerpt_with_ranges(text: str, *, limit: int = 6000, start_line: int = 1,
                               terms: set[str] | None = None,
                               focus_lines: set[int] | None = None,
                               line_numbers: list[int | None] | None = None,
                               statement_ranges: list[list[int]] | None = None,
                               priority_lines: list[int] | None = None,
                               ) -> tuple[str, bool, list[list[int]]]:
    """Keep exact whole lines; optional focus lines use source-file numbering."""
    numbers = line_numbers if line_numbers is not None else source_line_numbers(text, start_line)
    if len(text) <= limit:
        return text, False, _line_ranges(numbers)
    lines = text.splitlines()
    if statement_ranges is None and line_numbers is None:
        statement_ranges, inferred = source_statement_plan(text, start_line)
        priority_lines = priority_lines if priority_lines is not None else inferred
    by_number = {number: index for index, number in enumerate(numbers) if number is not None}
    atomic: dict[int, set[int] | None] = {}
    for first, last in statement_ranges or []:
        present = {by_number[number] for number in range(first, last + 1) if number in by_number}
        complete = len(present) == last - first + 1
        for index in present:
            atomic[index] = present if complete else None
    terms = {term.casefold() for term in (terms or set()) if len(term) > 2}
    # Reserve both boundaries before ranked interior windows. Numeric rules,
    # branches and calls are useful even when paper/source terminology differs.
    focused = [index for index, number in enumerate(numbers) if number in (focus_lines or set())]
    # Keep the requested call/condition itself before spending its allowance on
    # neighboring context or generic function boundaries.
    # Decorators and the callable signature identify the executing entry point;
    # retain them before interior call sites when a larger packet is compressed.
    header = []
    for index, line in enumerate(lines[:8]):
        if line.lstrip().startswith(("@", "def ", "async def ", "class ")):
            header.append(index)
    priorities = [*header, *focused,
                  *(by_number[line] for line in (priority_lines or []) if line in by_number),
                  *(neighbor for index in focused
                    for neighbor in range(max(0, index - 1), min(len(lines), index + 2))),
                  *range(min(5, len(lines))),
                  *range(max(0, len(lines) - 12), len(lines))]
    ranked = sorted(range(len(lines)), key=lambda i: (
        -sum(term in lines[i].casefold() for term in terms),
        -int(bool(re.search(r"\b(return|if|elif|raise|assert)\b|\d|\w+\s*=|\w+\(", lines[i]))),
        i,
    ))
    selected: set[int] = set()

    def whole_statements(indices: set[int]) -> set[int]:
        return set().union(*(atomic.get(index, {index}) or set() for index in indices
                             if numbers[index] is not None))

    def render(indices: set[int]) -> str:
        if not indices:
            return ""
        output: list[str] = []
        previous = -2
        for index in sorted(indices):
            if index != previous + 1:
                output.append("[intervening source lines omitted]")
            output.append(lines[index])
            previous = index
        if previous < len(lines) - 1:
            output.append("[remaining source lines omitted]")
        return "\n".join(output)

    for index in priorities:
        proposed = selected | whole_statements({index})
        if len(render(proposed)) <= limit:
            selected = proposed
    for index in ranked[:256]:
        proposed = selected | whole_statements(set(range(max(0, index - 1), min(len(lines), index + 3))))
        if len(render(proposed)) <= limit:
            selected = proposed
    return render(selected), True, _line_ranges([numbers[index] for index in sorted(selected)])


def call_argument_bindings(text: str, *, caller: str, start_line: int = 1) -> list[dict]:
    """Record Python arguments at their actual calls; never infer config values."""
    try:
        tree = ast.parse(textwrap.dedent(text))
    except (SyntaxError, ValueError):
        return []
    result = []

    def visit(node: ast.AST, owner: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            owner = caller if node is tree.body[0] else f"{owner}.{node.name}"
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg is None:
                    continue
                expression = ast.unparse(keyword.value)
                if len(expression) > 200:
                    continue
                result.append({
                    "caller": owner, "callee": ast.unparse(node.func),
                    "line": start_line + node.lineno - 1,
                    "parameter": keyword.arg, "expression": expression,
                    "binding_kind": "literal" if isinstance(keyword.value, ast.Constant) else "expression",
                })
        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(tree, caller)
    return result[:64]
