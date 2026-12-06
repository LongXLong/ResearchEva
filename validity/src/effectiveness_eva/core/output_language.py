"""Check generated planning prose without rewriting source evidence or identifiers."""
from __future__ import annotations

import re

_CJK = re.compile(r"[\u3400-\u9fff]")
_PRESERVED_FIELDS = {"quote", "evaluation_pattern", "domain_id", "claim_id"}


def non_english_planning_fields(document, path=()):
    """Return paths containing CJK prose; this is not a general language detector.

    Verbatim quotations and memory identifiers/names retain their source value.
    A short proper name is allowed; four or more CJK characters in generated
    prose trigger a retry instead of silently publishing a localized report.
    """
    if isinstance(document, dict):
        for key, value in document.items():
            if key not in _PRESERVED_FIELDS:
                yield from non_english_planning_fields(value, (*path, key))
    elif isinstance(document, list):
        for index, value in enumerate(document):
            yield from non_english_planning_fields(value, (*path, index))
    elif isinstance(document, str) and len(_CJK.findall(document)) >= 4:
        yield "/".join(map(str, path))
