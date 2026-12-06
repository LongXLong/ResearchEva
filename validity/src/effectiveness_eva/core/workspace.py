"""Workspace isolation helpers for evaluation runs."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


_DEFAULT_IGNORE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "dist",
    "build",
}

_DEFAULT_IGNORE_FILES = {
    ".DS_Store",
}


def prepare_isolated_workspace(
    source_code_root: Path,
    output_dir: Path,
    workspace_root: Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Copy source_code_root into an isolated workspace and return active code root.

    All later pipeline stages should operate on the returned path. The original
    repository remains untouched and is recorded in workspace_manifest.json.
    """
    source_code_root = source_code_root.resolve()
    output_dir = output_dir.resolve()
    workspace_root = (workspace_root or output_dir / "workspace").resolve()
    active_code_root = workspace_root / source_code_root.name

    if active_code_root == source_code_root:
        raise ValueError("isolated workspace path must differ from source code root")

    _ensure_safe_workspace_path(active_code_root, output_dir)
    workspace_root.mkdir(parents=True, exist_ok=True)

    if active_code_root.exists():
        if force:
            shutil.rmtree(active_code_root)
        else:
            _write_manifest(source_code_root, active_code_root, workspace_root, reused=True)
            return active_code_root

    dynamic_ignored = _dynamic_ignored_roots(source_code_root, output_dir, workspace_root)
    shutil.copytree(
        source_code_root,
        active_code_root,
        ignore=_make_ignore_workspace_entries(dynamic_ignored),
        symlinks=True,
    )
    _write_manifest(source_code_root, active_code_root, workspace_root, reused=False, dynamic_ignored=dynamic_ignored)
    return active_code_root


def _make_ignore_workspace_entries(dynamic_ignored: set[str]):
    """Create a copytree ignore function for cache/build/output folders."""
    def ignore_entries(directory: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        for name in names:
            if name in _DEFAULT_IGNORE_DIRS or name in _DEFAULT_IGNORE_FILES or name in dynamic_ignored:
                ignored.add(name)
        return ignored

    return ignore_entries


def _dynamic_ignored_roots(source_code_root: Path, output_dir: Path, workspace_root: Path) -> set[str]:
    """Ignore pipeline output/workspace roots when they live inside code_root."""
    ignored: set[str] = set()
    for path in (output_dir, workspace_root):
        try:
            rel = path.resolve().relative_to(source_code_root.resolve())
        except ValueError:
            continue
        if rel.parts:
            ignored.add(rel.parts[0])
    return ignored


def _ensure_safe_workspace_path(active_code_root: Path, output_dir: Path) -> None:
    try:
        active_code_root.relative_to(output_dir)
    except ValueError as exc:
        raise ValueError("workspace must be inside the pipeline output directory") from exc
    if active_code_root in {Path("/"), Path.home()}:
        raise ValueError(f"refusing unsafe workspace path: {active_code_root}")


def _write_manifest(
    source_code_root: Path,
    active_code_root: Path,
    workspace_root: Path,
    *,
    reused: bool,
    dynamic_ignored: set[str] | None = None,
) -> None:
    manifest = {
        "source_code_root": str(source_code_root),
        "active_code_root": str(active_code_root),
        "workspace_root": str(workspace_root),
        "isolation_mode": "copytree",
        "reused_existing_workspace": reused,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ignored_dirs": sorted(_DEFAULT_IGNORE_DIRS),
        "dynamic_ignored_roots": sorted(dynamic_ignored or []),
        "ignored_files": sorted(_DEFAULT_IGNORE_FILES),
    }
    workspace_root.mkdir(parents=True, exist_ok=True)
    (workspace_root / "workspace_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
