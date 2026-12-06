"""Small helpers for parsing structured output from an LLM."""

from __future__ import annotations

import json
import re
from typing import Any


def parse_json_object(text: str) -> Any:
    """Parse an object or array from common LLM text wrappers."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Long model output often carries raw control characters inside string
    # values (an unescaped newline in a quote, for example). The JSON standard
    # rejects them, but the object is otherwise sound, so retry leniently
    # before giving up on an otherwise complete response.
    try:
        return json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        pass

    start = min(
        [index for index in (cleaned.find("{"), cleaned.find("[")) if index >= 0],
        default=-1,
    )
    if start < 0:
        raise ValueError("No JSON object or array found in LLM output")
    decoder = json.JSONDecoder()
    fragment = cleaned[start:]
    try:
        value, _end = decoder.raw_decode(fragment)
        return value
    except json.JSONDecodeError as exc:
        repaired = _repair_truncated_json(fragment)
        if repaired is None:
            raise exc
        return json.loads(repaired)


def _repair_truncated_json(fragment: str) -> str | None:
    """Best-effort repair for otherwise-valid JSON cut off by a token limit."""
    stack: list[str] = []
    in_string = False
    escaped = False
    last_comma = -1
    for index, char in enumerate(fragment):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack:
                return None
            expected = "{" if char == "}" else "["
            if stack[-1] != expected:
                return None
            stack.pop()
        elif char == ",":
            last_comma = index

    candidate = fragment.rstrip()
    if in_string:
        candidate += '"'
    candidate = candidate.rstrip().rstrip(",")
    closing = "".join("}" if opener == "{" else "]" for opener in reversed(stack))

    attempts = [candidate + closing]
    cut_candidate = candidate
    for _ in range(8):
        cut = cut_candidate.rfind(",")
        if cut <= 0:
            break
        cut_candidate = cut_candidate[:cut].rstrip()
        attempts.append(cut_candidate + closing)

    for attempt in attempts:
        try:
            json.loads(attempt)
        except json.JSONDecodeError:
            continue
        return attempt
    return None
