"""Shared filters for selecting real experiment execution targets.

These helpers keep repository-understanding phases from promoting support files
(docs, tests, hooks, utilities, and library modules) into runnable experiment
entry points. The pipeline may still use those files as context, but Phase 7/8
must not fork them as experiment drivers.
"""

from __future__ import annotations

from pathlib import PurePosixPath


_ACTION_STEMS = {
    "train",
    "training",
    "eval",
    "evaluate",
    "evaluation",
    "benchmark",
    "bench",
    "predict",
    "prediction",
    "infer",
    "inference",
    "experiment",
    "run",
    "main",
}

_SUPPORT_DIRS = {
    "doc",
    "docs",
    "test",
    "tests",
    "test_data",
    "fixtures",
    "fixture",
    "tools",
    "tooling",
    "scripts_dev",
}

_SUPPORT_SEGMENTS = {
    "hooks",
    "hook",
    "utils",
    "util",
    "common",
    "registry",
    "registries",
    "schemas",
    "schema",
    "types",
    "exceptions",
    "logging",
    "logs",
}

_SUPPORT_FILE_NAMES = {
    "__init__.py",
    "abstract.py",
    "base.py",
    "common.py",
    "config.py",
    "constants.py",
    "exception.py",
    "exceptions.py",
    "files.py",
    "github.py",
    "helpers.py",
    "log.py",
    "logging.py",
    "registry.py",
    "schema.py",
    "schemas.py",
    "serialization.py",
    "settings.py",
    "types.py",
    "utils.py",
}

_DEMO_MARKERS = {
    "demo",
    "interactive",
    "dummy",
    "progress",
    "visualize",
    "viewer",
    "inspector",
    "sentinel",
}


def normalize_code_path(path: str) -> str:
    """Normalize repository-relative paths for classifier checks."""
    text = str(path or "").replace("\\", "/").strip().lower()
    while text.startswith("./"):
        text = text[2:]
    return text


def path_parts(path: str) -> tuple[str, ...]:
    text = normalize_code_path(path)
    if not text:
        return ()
    return tuple(part for part in PurePosixPath(text).parts if part not in {".", ""})


def is_test_path(path: str) -> bool:
    """Return True for test files, test folders, fixtures, and test data."""
    parts = path_parts(path)
    if not parts:
        return False
    name = parts[-1]
    return (
        any(part in {"tests", "test", "test_data", "fixtures", "fixture"} for part in parts)
        or name == "conftest.py"
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def is_support_or_library_path(path: str) -> bool:
    """Return True when a path is context/support code, not an experiment driver."""
    parts = path_parts(path)
    if not parts:
        return True
    name = parts[-1]
    stem = name[:-3] if name.endswith(".py") else name

    if is_test_path(path):
        return True
    if parts[0] in _SUPPORT_DIRS:
        return True
    if any(part in _SUPPORT_SEGMENTS for part in parts[:-1]):
        return True
    if name in _SUPPORT_FILE_NAMES:
        return True
    if stem in _SUPPORT_SEGMENTS:
        return True
    if any(marker in stem for marker in _DEMO_MARKERS):
        return True
    return False


def is_example_path(path: str) -> bool:
    """Return True for repository examples that are intended as runnable demos."""
    parts = path_parts(path)
    return bool(parts) and parts[0] in {"example", "examples"}


def has_experiment_action_name(path: str) -> bool:
    """Return True when the filename/stem looks like an experiment action."""
    parts = path_parts(path)
    if not parts:
        return False
    name = parts[-1]
    stem = name[:-3] if name.endswith(".py") else name
    tokens = {token for token in stem.replace("-", "_").split("_") if token}
    return bool(tokens & _ACTION_STEMS) or stem in _ACTION_STEMS


def is_plausible_experiment_module_path(path: str, role: str = "") -> bool:
    """Conservative fallback for module candidates lacking entry-point metadata."""
    if is_support_or_library_path(path):
        return False
    role_text = str(role or "").lower()
    if role_text in {"training", "evaluation", "inference"} and has_experiment_action_name(path):
        return True
    return has_experiment_action_name(path)


def is_safe_experiment_entry_path(path: str) -> bool:
    """Return True for paths that may be forked as experiment entry points."""
    if is_example_path(path):
        return bool(normalize_code_path(path)) and not is_test_path(path)
    return (
        bool(normalize_code_path(path))
        and not is_support_or_library_path(path)
        and has_experiment_action_name(path)
    )
