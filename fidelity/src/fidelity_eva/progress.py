"""Stage-level progress logging for long-running fidelity evaluations."""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from typing import Iterator, Protocol


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{remainder:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{remainder:02d}s"


class Progress(Protocol):
    """Interface implemented by progress reporters."""

    def stage_start(self, name: str) -> None: ...

    def stage_end(
        self,
        name: str,
        duration: float,
        *,
        calls: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_hit: bool = False,
    ) -> None: ...

    def stage_failed(self, name: str, duration: float, *, message: str = "") -> None: ...

    def finish(self) -> None: ...


class NullProgress:
    """No-op progress reporter used when logging is disabled."""

    def stage_start(self, name: str) -> None:
        return None

    def stage_end(
        self,
        name: str,
        duration: float,
        *,
        calls: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_hit: bool = False,
    ) -> None:
        return None

    def stage_failed(self, name: str, duration: float, *, message: str = "") -> None:
        return None

    def finish(self) -> None:
        return None


class ProgressReporter:
    """Write one timestamped stderr line per pipeline or LLM stage."""

    def __init__(self, stream=None) -> None:
        self._stream = stream if stream is not None else sys.stderr
        self._started = time.perf_counter()

    def _emit(self, kind: str, name: str, details: str = "") -> None:
        timestamp = time.strftime("%H:%M:%S")
        parts = [f"[{timestamp}] {kind:<5} {name}"]
        if details:
            parts.append(details)
        print("  ".join(parts), file=self._stream)

    def stage_start(self, name: str) -> None:
        self._emit("start", name)

    def stage_end(
        self,
        name: str,
        duration: float,
        *,
        calls: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_hit: bool = False,
    ) -> None:
        details = [
            _format_duration(max(0.0, duration)),
            f"calls={calls}",
            f"in={input_tokens}",
            f"out={output_tokens}",
            f"cache={'hit' if cache_hit else 'miss'}",
        ]
        self._emit("done", name, "  ".join(details))

    def stage_failed(self, name: str, duration: float, *, message: str = "") -> None:
        details = _format_duration(max(0.0, duration))
        if message:
            details = f"{details}  {message[:300]}"
        self._emit("fail", name, details)

    def finish(self) -> None:
        self._emit(
            "total",
            "run",
            _format_duration(time.perf_counter() - self._started),
        )


@contextmanager
def stage(name: str, progress: Progress | None) -> Iterator[None]:
    """Time an arbitrary pipeline stage and report it on exit."""
    reporter = progress if progress is not None else NullProgress()
    reporter.stage_start(name)
    started = time.perf_counter()
    try:
        yield
    finally:
        reporter.stage_end(name, time.perf_counter() - started)
