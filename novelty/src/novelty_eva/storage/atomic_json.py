"""Atomic JSON storage with Pydantic validation."""

import json
import os
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from novelty_eva.utils.exceptions import JsonStorageError, JsonValidationError

T = TypeVar("T", bound=BaseModel)


class AtomicJsonStore(Generic[T]):
    """Read and atomically write a top-level JSON document."""

    def __init__(self, path: Path, model_type: type[T], default_factory):
        self.path = Path(path)
        self.model_type = model_type
        self.default_factory = default_factory

    def initialize(self) -> None:
        """Create the document if it does not exist."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.write(self.default_factory())

    def read(self) -> T:
        """Read JSON and validate it as the configured model."""
        self.initialize()
        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise JsonValidationError(f"Invalid JSON in {self.path}: {exc}") from exc
        except OSError as exc:
            raise JsonStorageError(f"Cannot read {self.path}: {exc}") from exc
        try:
            return self.model_type.model_validate(data)
        except ValidationError as exc:
            raise JsonValidationError(f"Invalid schema in {self.path}: {exc}") from exc

    def write(self, document: T) -> None:
        """Atomically write a Pydantic document as UTF-8 JSON."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = document.model_dump(mode="json")
        tmp_path = self.path.with_name(f"{self.path.name}.tmp")
        try:
            try:
                handle = tmp_path.open("w", encoding="utf-8")
                target_path = tmp_path
                atomic = True
            except PermissionError:
                handle = self.path.open("w", encoding="utf-8")
                target_path = self.path
                atomic = False
            with handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                if os.getenv("NOVELTY_GRAPH_STRICT_FSYNC") == "1":
                    os.fsync(handle.fileno())
            if atomic:
                os.replace(target_path, self.path)
        except OSError as exc:
            tmp_path.unlink(missing_ok=True)
            raise JsonStorageError(f"Cannot write {self.path}: {exc}") from exc
