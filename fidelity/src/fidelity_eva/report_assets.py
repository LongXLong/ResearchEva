"""Portable, identically sized SVG grade marks for Markdown reports."""

import re

GRADE_SYMBOLS = {"black": "⬤", "half": "◐", "white": "◯", None: "—"}
GRADE_TITLES = {"black": "Consistent", "half": "Partially Consistent", "white": "Not found or inconsistent", None: "Not scored"}


def _svg(level: str) -> str:
    fill = "#20242c" if level == "black" else "#ffffff"
    half = ('<path d="M10 2 A8 8 0 0 0 10 18 Z" fill="#20242c"/>'
            if level == "half" else "")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 20 20" '
            f'role="img" aria-label="{GRADE_TITLES[level]}">'
            f'<title>{GRADE_TITLES[level]}</title>'
            f'<circle cx="10" cy="10" r="8" fill="{fill}"/>{half}'
            '<circle cx="10" cy="10" r="8" fill="none" stroke="#20242c" stroke-width="1.5"/>'
            '</svg>\n')


REPORT_ASSETS = {f"report_assets/grade-{level}.svg": _svg(level) for level in ("black", "half", "white")}


def grade_mark(level: str | None, *, asset_prefix: str = "report_assets") -> str:
    if level not in ("black", "half", "white"):
        return "—"
    return f"![{GRADE_SYMBOLS[level]}]({asset_prefix.rstrip('/')}/grade-{level}.svg)"


def portable_grade_symbols(text: str, *, asset_prefix: str = "report_assets") -> str:
    """Use packaged SVG files rather than data URLs stripped by Markdown viewers.

    The caller writes REPORT_ASSETS at the referenced package location. Converting
    only grade image tokens preserves the report's prose, code, and judgments.
    """
    for level in ("black", "half", "white"):
        mark = grade_mark(level, asset_prefix=asset_prefix)
        text = re.sub(r"!\[[^\]\n]*\]\[grade-" + level + r"\]", lambda _: mark, text)
        text = re.sub(r"!\[[^\]\n]*\]\([^\)\n]*report_assets/grade-" + level + r"\.svg\)",
                      lambda _: mark, text)
        text = re.sub(r"(?m)^\[grade-" + level + r"\]:[^\n]*\n?", "", text)
    return text
