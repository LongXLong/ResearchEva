"""Shared scope rules for the repository's own system implementation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


NON_CALLABLE_COMPONENT_KINDS = frozenset({"file", "module", "class_body", "entry_block", "template", "script"})
SOURCE_COMPONENT_ROLES = frozenset({"source", "source_file", "entry_candidate", "configuration"})


def _field(component: Any, name: str, default: Any = "") -> Any:
    return component.get(name, default) if isinstance(component, Mapping) else getattr(component, name, default)


def is_test_path(path: str) -> bool:
    """Recognize actual test paths; research/evaluation names are role tags.

    An eval, benchmark or experiments directory may contain the implementation
    promised by a paper. Its name must not destroy graph topology or ownership.
    """
    normalized = str(path).replace("\\", "/").casefold()
    parts = [part for part in normalized.split("/") if part]
    excluded_directories = {
        "test", "tests", "spec", "specs", "__tests__", "androidtest", "testfixtures",
    }
    if any(part in excluded_directories for part in parts[:-1]):
        return True
    name = parts[-1] if parts else normalized
    stem = name.rsplit(".", 1)[0]
    if stem.startswith(("test_", "spec_")) or stem.endswith(("_test", "_spec", ".test", ".spec")):
        return True
    original_name = str(path).replace("\\", "/").rsplit("/", 1)[-1]
    original_stem, _, suffix = original_name.rpartition(".")
    return suffix.casefold() in {"java", "kt", "cs"} and (
        original_stem.endswith(("Test", "Tests", "Spec", "Specs"))
        or original_stem.startswith(("Test", "Spec")))


def is_owned_source_component(component: Any) -> bool:
    """Can this node belong to the project's system execution or source scope?"""
    return bool(
        _field(component, "source_role", "source") in SOURCE_COMPONENT_ROLES
        and not _field(component, "vendored_root")
        and not is_test_path(str(_field(component, "path")))
    )


def is_owned_callable_component(component: Any) -> bool:
    """A project-owned named callable, excluding whole-file metadata nodes."""
    return bool(
        is_owned_source_component(component)
        and _field(component, "kind") not in NON_CALLABLE_COMPONENT_KINDS
        and str(_field(component, "symbol") or "").strip()
    )
