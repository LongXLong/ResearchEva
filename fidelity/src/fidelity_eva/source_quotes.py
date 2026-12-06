"""Anchor harmless quote-format variants to verbatim offered source.

This resolves citation spelling only. It neither establishes executable behavior
nor searches outside the cited source row. Returned quotes are actual source
substrings; changed operations, values and ambiguous matches remain unresolved.
"""
from __future__ import annotations

import ast
import io
from pathlib import PurePosixPath
import textwrap
import tokenize


QUOTE_RESOLUTION_METHODS = frozenset({"outer_indentation", "python_adjacent_literals",
                                      "python_token_layout", "python_stray_punctuation"})

#: A statement-terminating ';' the source does not have is a no-op in Python.
#: A comma or a mid-statement ';' changes what the code means -- two returned
#: values against one concatenated string -- so only line-final semicolons are
#: dropped, up to this many.
STRAY_PUNCTUATION_TOLERANCE = 2


def _python_token_layout_quote(
    quote: str, source: str, source_tokens: list[tokenize.TokenInfo]
) -> str | None:
    """Match one contiguous token sequence without changing Python structure.

    Spaces and nonlogical newlines inside expressions are layout. Logical
    newlines, indentation transitions, punctuation and literal contents are
    retained. Tokenize the original text so indentation inside strings is data.
    """
    if not source_tokens:
        return None
    try:
        quote_tokens = list(tokenize.generate_tokens(io.StringIO(quote).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    if any(t.type == tokenize.ERRORTOKEN for t in source_tokens + quote_tokens):
        return None

    ignored = {tokenize.NL, tokenize.ENCODING, tokenize.ENDMARKER}
    structural = {tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}
    offered = [t for t in source_tokens if t.type not in ignored]
    submitted = [t for t in quote_tokens if t.type not in ignored]
    # A fragment's outer indentation and EOF produce boundary tokens that are
    # not part of the cited operation. Keep every internal statement/scope edge.
    while submitted and submitted[0].type in structural:
        submitted.pop(0)
    while submitted and submitted[-1].type in {tokenize.NEWLINE, tokenize.DEDENT}:
        submitted.pop()
    if not submitted:
        return None

    def key(token: tokenize.TokenInfo) -> tuple[int, str]:
        return token.type, "" if token.type in structural else token.string

    wanted = [key(t) for t in submitted]
    # Prefix search is linear even for long, repetitive offered functions.
    prefix = [0] * len(wanted)
    matched = 0
    for index in range(1, len(wanted)):
        while matched and wanted[index] != wanted[matched]:
            matched = prefix[matched - 1]
        if wanted[index] == wanted[matched]:
            matched += 1
        prefix[index] = matched
    occurrence = None
    matched = 0
    for index, token in enumerate(offered):
        value = key(token)
        while matched and value != wanted[matched]:
            matched = prefix[matched - 1]
        if value == wanted[matched]:
            matched += 1
        if matched == len(wanted):
            if occurrence is not None:
                return None
            occurrence = index - matched + 1, index
            matched = prefix[matched - 1]
    if occurrence is None:
        return None

    line_starts = [0] + [index + 1 for index, char in enumerate(source) if char == "\n"]

    def offset(position: tuple[int, int]) -> int:
        line, column = position
        if line > len(line_starts):
            return len(source)
        return min(line_starts[line - 1] + column, len(source))

    first, last = occurrence
    return source[offset(offered[first].start):offset(offered[last].end)]


def _python_stray_punctuation_quote(
    quote: str, source: str, source_tokens: list[tokenize.TokenInfo]
) -> str | None:
    """Anchor a citation whose only difference is a line-final semicolon.

    A transcribed ';' at the end of a logical statement is a no-op the source
    happens not to have; it once rejected a whole capability proof over a
    character the reviewer never asserted. Only such semicolons may be
    dropped, at most STRAY_PUNCTUATION_TOLERANCE of them, every other token
    must match one contiguous source span, and two possible spans stay
    unresolved. Commas and mid-statement semicolons stay unresolved: dropping
    one turns two values into a concatenated string, and that difference
    belongs to the in-packet quote repair, not to format tolerance. The
    returned text is the source's own.
    """
    if not source_tokens:
        return None
    try:
        quote_tokens = list(tokenize.generate_tokens(io.StringIO(quote).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    if any(t.type == tokenize.ERRORTOKEN for t in source_tokens + quote_tokens):
        return None

    ignored = {tokenize.NL, tokenize.ENCODING, tokenize.ENDMARKER}
    structural = {tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}
    offered = [t for t in source_tokens if t.type not in ignored]
    submitted = [t for t in quote_tokens if t.type not in ignored]
    while submitted and submitted[0].type in structural:
        submitted.pop(0)
    while submitted and submitted[-1].type in {tokenize.NEWLINE, tokenize.DEDENT}:
        submitted.pop()
    if not submitted:
        return None

    def key(token: tokenize.TokenInfo) -> tuple[int, str]:
        return token.type, "" if token.type in structural else token.string

    droppable: set[int] = set()
    for position, token in enumerate(submitted):
        if token.type != tokenize.OP or token.string != ";":
            continue
        following = position + 1
        while (following < len(submitted) and submitted[following].type == tokenize.OP
               and submitted[following].string == ";"):
            following += 1
        if following >= len(submitted) or submitted[following].type == tokenize.NEWLINE:
            droppable.add(position)
    if not droppable:
        return None

    offered_keys = [key(token) for token in offered]
    wanted = [(token, key(token)) for token in submitted]
    spans = set()
    for start in range(len(offered)):
        index = start
        drops = 0
        for position, (token, wanted_key) in enumerate(wanted):
            if index < len(offered) and offered_keys[index] == wanted_key:
                index += 1
                continue
            # A dropped ';' stands for a statement boundary the source has:
            # the position it occupies must be one. Repairing the trailing ';'
            # of "return score;" inside the source "return score * 0" would
            # otherwise claim a statement the code does not have; that
            # difference belongs to the in-packet quote repair.
            if (position in droppable and drops < STRAY_PUNCTUATION_TOLERANCE
                    and index < len(offered) and offered[index].type == tokenize.NEWLINE):
                drops += 1
                continue
            break
        else:
            if index > start:
                spans.add((start, index - 1))
    if len(spans) != 1:
        return None
    first, last = next(iter(spans))
    line_starts = [0] + [index + 1 for index, char in enumerate(source) if char == "\n"]

    def offset(position: tuple[int, int]) -> int:
        line, column = position
        if line > len(line_starts):
            return len(source)
        return min(line_starts[line - 1] + column, len(source))

    return source[offset(offered[first].start):offset(offered[last].end)]


def anchor_source_quote(quote: object, source: str, path: str = "") -> tuple[str, str] | None:
    if not isinstance(quote, str) or not quote.strip() or not source:
        return None
    if quote in source:
        return quote, "exact"

    lines = source.splitlines(keepends=True)
    query = quote.strip("\r\n")
    query_lines = query.splitlines(keepends=True)
    normalized = textwrap.dedent(query).replace("\r\n", "\n").rstrip("\r\n")
    is_python = PurePosixPath(path.replace("\\", "/")).suffix in {".py", ".pyi"}
    dedented = textwrap.dedent(source)
    tokens = []
    if is_python:
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        except (tokenize.TokenError, IndentationError, SyntaxError):
            tokens = []
    multiline_strings = [(t.start[0], t.end[0]) for t in tokens
                         if t.type == tokenize.STRING and t.start[0] != t.end[0]]
    matches = set()
    # A uniform outer-indent shift is allowed; relative indentation and all
    # statement/literal contents remain identical. Multiline string values are
    # excluded because their indentation is data rather than code layout.
    for start in range(len(lines) - len(query_lines) + 1):
        end = start + len(query_lines)
        if not is_python and len(query_lines) > 1:
            continue
        if any(first <= end and last >= start + 1 for first, last in multiline_strings):
            continue
        if is_python and not tokens:
            continue
        candidate = "".join(lines[start:end]).rstrip("\r\n")
        if textwrap.dedent(candidate).replace("\r\n", "\n") == normalized:
            matches.add((start, candidate))
    if len(matches) == 1:
        return next(iter(matches))[1], "outer_indentation"
    if matches or not is_python:
        return None

    layout_quote = _python_token_layout_quote(quote, source, tokens)
    if layout_quote is not None:
        return layout_quote, "python_token_layout"

    stray_quote = _python_stray_punctuation_quote(quote, source, tokens)
    if stray_quote is not None:
        return stray_quote, "python_stray_punctuation"

    # Python concatenates adjacent *literal* strings at parse time. Anchor a
    # quotation of that value to the original expression, never evaluate code,
    # f-strings, variables, calls or '+' expressions.
    try:
        tree = ast.parse(dedented)
    except (SyntaxError, ValueError, RecursionError):
        return None
    ignored = {id(child) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr)
               for child in ast.walk(node)}
    values = {quote}
    try:
        literal = ast.literal_eval(quote)
        if isinstance(literal, str) and literal.strip():
            values.add(literal)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        pass
    dedented_lines = dedented.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def offset(line_number, byte_column):
        line = dedented_lines[line_number - 1]
        column = len(line.encode("utf-8")[:byte_column].decode("utf-8"))
        removed_indent = len(lines[line_number - 1]) - len(line)
        return offsets[line_number - 1] + removed_indent + column

    expressions = set()
    for node in ast.walk(tree):
        if (not isinstance(node, ast.Constant) or not isinstance(node.value, str)
                or id(node) in ignored or not any(value in node.value for value in values)):
            continue
        expression = ast.get_source_segment(dedented, node)
        if expression is None:
            continue
        try:
            literal_tokens = list(tokenize.generate_tokens(io.StringIO(expression).readline))
        except (tokenize.TokenError, IndentationError):
            continue
        if sum(t.type == tokenize.STRING for t in literal_tokens) < 2:
            continue
        if any(t.type == tokenize.STRING and t.start[0] != t.end[0] for t in literal_tokens):
            continue
        start = offset(node.lineno, node.col_offset)
        end = offset(node.end_lineno, node.end_col_offset)
        expressions.add((start, end))
    if len(expressions) == 1:
        start, end = next(iter(expressions))
        return source[start:end], "python_adjacent_literals"
    return None
