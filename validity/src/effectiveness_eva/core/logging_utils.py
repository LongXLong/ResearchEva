"""Shared human-readable and credential-safe effectiveness logs."""

from __future__ import annotations

import logging
import os
import re
from contextvars import ContextVar
from copy import copy
from contextlib import contextmanager
from pathlib import Path

# Concurrent papers interleave in one log; each line names its paper.
CURRENT_PAPER: ContextVar[str | None] = ContextVar("effectiveness_current_paper", default=None)


TASK_LABELS = {
    "pdf_parsing": "PDF parsing",
    "planning_exports": "Plan export",
    "material_preparation": "Material preparation",
    "idea_extraction": "Research idea extraction",
    "domain_routing": "Domain routing",
    "claim_memory_selection": "Claim Memory selection",
    "phase0_to_plan": "Plan generation",
    "phase0_to_plan_annotation": "Plan interface annotation",
    "plan_generation": "Plan generation",
    "reference_annotation": "Reference experiment annotation",
    "plan_alignment": "Plan alignment",
    "author_plan_assessment": "Reported experiment assessment",
    "report_generation": "Report generation",
}


def task_label(task: str | None) -> str:
    if task and task.endswith("_quote_repair"):
        return task_label(task.removesuffix("_quote_repair")) + " / Evidence repair"
    return TASK_LABELS.get(task, task or "General task")


def redact_text(text: str, api_key: str = "") -> str:
    """Remove credentials while preserving diagnostic evidence and source text."""
    text = text.replace(api_key, "[redacted]") if api_key else text
    text = re.sub(r"\bBearer\s+[^\s\"'<>]+", "Bearer [redacted]", text, flags=re.I)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[redacted]", text)
    text = re.sub(r'(\"(?:authorization|api[_-]?key|access[_-]?token|secret|password|cookie|credential)\"\s*:\s*)\"(?:\\.|[^\"\\])*\"',
                  r'\1"[redacted]"', text, flags=re.I)
    text = re.sub(r"\b(api[_-]?key|password|secret|access[_-]?token)\s*[:=]\s*[\"']?[^\s\"'<>;,]+",
                  r"\1=[redacted]", text, flags=re.I)
    return re.sub(r"(https?://)[^\s/@]+:[^\s/@]+@", r"\1[redacted]@", text)


def public_log_text(text: str, api_key: str = "") -> str:
    """Hide connection addresses as well as credentials in public errors."""
    text = redact_text(text, api_key)
    text = re.sub(r"https?://[^\s\"'<>，。；）】]+", "[address hidden]", text, flags=re.I)
    return re.sub(r"\bhost\s*=\s*(['\"])[^'\"]*\1", "host=[address hidden]", text, flags=re.I)


class EffectivenessLogFormatter(logging.Formatter):
    """Sanitize the rendered copy, including exceptions, without mutating records."""

    def __init__(self, api_key: str | None = None):
        super().__init__("%(asctime)s [%(levelname)s] [%(stage)s] %(message)s", datefmt="%H:%M:%S")
        self.secrets = tuple(key for key in (api_key, os.getenv("OPENAI_API_KEY")) if key)

    def format(self, record: logging.LogRecord) -> str:
        rendered = copy(record)
        stage, separator, message = record.getMessage().partition(" | ")
        if not separator:
            stage, message = "System", record.getMessage()
        rendered.stage = stage
        paper = CURRENT_PAPER.get()
        rendered.msg, rendered.args = (f"{paper}：{message}" if paper else message), ()
        text = super().format(rendered)
        for key in self.secrets or ("",):
            text = public_log_text(text, key)
        return text


@contextmanager
def run_log(directory: Path, formatter: logging.Formatter):
    """Use the console presentation for file logs and always close the handler."""
    directory.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(directory / "run.log", encoding="utf-8")
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()
