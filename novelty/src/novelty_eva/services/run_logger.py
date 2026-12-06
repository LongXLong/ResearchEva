"""Run-scoped structured logging for reproducible novelty-space construction."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def _json_default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class RunLogger:
    """Persist compact human-readable and machine-readable run logs."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.logs_dir = self.run_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.logs_dir / "events.jsonl"
        self.summary_path = self.logs_dir / "summary.md"
        self._summary_lines = (
            self.summary_path.read_text(encoding="utf-8").splitlines()
            if self.summary_path.exists()
            else ["# Taxonomy Space Run", ""]
        )

    def event(self, name: str, payload: dict[str, Any] | None = None) -> None:
        record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": name, "payload": payload or {}}
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
        self._summary_lines.extend([f"## {name}", json.dumps(payload or {}, ensure_ascii=False, default=_json_default), ""])
        self.summary_path.write_text("\n".join(self._summary_lines), encoding="utf-8")

    def write_json(self, relative_path: str, data: Any) -> Path:
        path = self.run_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")
        return path

    def write_text(self, relative_path: str, text: str) -> Path:
        path = self.run_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path
