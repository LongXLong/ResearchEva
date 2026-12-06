"""Content-addressed disk cache for deterministic LLM calls."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


def cache_key(
    *,
    prompt_version: str,
    model: str,
    stage: str,
    input_value: Any,
    prompt: str,
    generation: dict[str, Any] | None = None,
    service: str | None = None,
) -> str:
    """Return a stable cache key covering every input that shapes the response.

    The prompt text and the generation parameters belong in the key: the same
    stage input with an edited template, a different ``max_tokens`` cap, or a
    different system prompt produces a different response, and keying only on
    (version, model, stage, input) silently reused the old one. A prompt that
    embeds extra material (for example a rule-draft IR) is covered through its
    text instead of through the narrower stage input.

    ``service`` carries the provider and the normalized endpoint. Two services
    can serve the same model name, and a response from one is not a response
    from the other, so the endpoint belongs in the key. The API key is
    deliberately absent: it authorizes the call but does not change the answer.
    """
    canonical = json.dumps(
        {
            "prompt_version": prompt_version,
            "model": model,
            "stage": stage,
            "input": input_value,
            "prompt": prompt,
            "generation": generation or {},
            "service": service or "",
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PromptCache:
    """JSON-file cache useful for tests and repeatable evaluation."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, value: Any) -> None:
        self._write(key, json.dumps(value, ensure_ascii=False, indent=2))

    def put_failure(self, key: str, error: str) -> None:
        """Record that this input deterministically failed.

        Without a negative entry a failing batch is re-attempted on every run.
        The retry path may or may not succeed, so the same case can score
        differently between runs even though nothing changed. Recording the
        failure keeps repeated runs of an unchanged input reproducible. Only
        deterministic failures belong here (payload rejected, output truncated
        or unparseable); transient transport failures must stay retryable.

        A key that already carries a successful answer keeps it: the failure is
        being recorded by a later attempt of the same logical call, and the good
        response is the better evidence of what this input produces.
        """
        existing = self.get(key)
        if isinstance(existing, dict) and "value" in existing:
            return
        self._write(
            key,
            json.dumps(
                {"failed": True, "error": str(error)[:1000]},
                ensure_ascii=False,
                indent=2,
            ),
        )

    def _write(self, key: str, payload: str) -> None:
        """Write through a unique temp file so readers never see a partial entry.

        ``write_text`` straight onto the cache path can leave a half-written
        file if the process is interrupted: the truncated file either fails to
        parse (silently treated as a miss, breaking reproducibility) or parses
        partially. ``os.replace`` is atomic, and the temp name is unique per
        writer so two concurrent runs cannot overwrite each other's temp file.
        """
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        )
        try:
            with handle:
                handle.write(payload)
            # A concurrent reader holding the target open makes the replace fail
            # with a plain PermissionError on Windows; measured 59/60 writes under
            # four readers. Retry briefly so contention resolves into a write
            # instead of a lost cache entry.
            last_error: OSError | None = None
            for attempt in range(8):
                try:
                    os.replace(handle.name, path)
                    break
                except PermissionError as error:
                    last_error = error
                    time.sleep(0.05 * (attempt + 1))
            else:
                if last_error is not None:
                    raise last_error
        except BaseException:
            try:
                os.unlink(handle.name)
            except OSError:
                pass
            raise

    def _path(self, key: str) -> Path:
        # The split avoids one directory containing thousands of sibling files.
        return self.cache_dir / key[:2] / f"{key}.json"

    def clear_failures(self) -> int:
        """Delete every negative entry and return how many were removed.

        A negative entry is only valid while the input is genuinely unservable.
        After a prompt or parser fix the same input may well succeed, so stale
        failures must be clearable without wiping the good cache.
        """
        removed = 0
        for path in self.cache_dir.rglob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict) and payload.get("failed"):
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    continue
        return removed
