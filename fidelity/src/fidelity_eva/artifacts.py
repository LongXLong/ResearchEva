"""Atomic files and a single commit pointer for coherent result generations."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from uuid import uuid4

# Windows keeps a file locked for as long as any reader holds it open without
# FILE_SHARE_DELETE, so the final replace of an otherwise finished write can fail
# with a plain PermissionError. Retrying briefly turns that transient contention
# into a completed write instead of a lost one; measured 59/60 concurrent writes
# failed without it.
_REPLACE_ATTEMPTS = 8
_REPLACE_BACKOFF = 0.05


def _replace_with_retry(temporary: Path, path: Path) -> None:
    last_error: OSError | None = None
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            last_error = error
            time.sleep(_REPLACE_BACKOFF * (attempt + 1))
    if last_error is not None:
        raise last_error


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, prefix=".pending-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, value) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


# Every publish writes a full generation copy, and the compatibility copies double
# that on disk; a batch of 86 runs left 86 generation directories totalling several
# gigabytes. The manifest keeps every committed generation readable, so older ones
# are retention, not live data. Two recent generations cover a reader that opened
# the previous one while the new publish lands.
_RETAINED_GENERATIONS = 2


def _prune_generations(results_dir: Path) -> None:
    if not results_dir.is_dir():
        return
    generations = sorted((d for d in results_dir.iterdir() if d.is_dir()),
                         key=lambda d: d.stat().st_mtime, reverse=True)
    for stale in generations[_RETAINED_GENERATIONS:]:
        _remove_tree(stale)


def _remove_tree(directory: Path) -> None:
    import shutil
    shutil.rmtree(directory, ignore_errors=True)


def publish_result(result, directory: Path, report: str | None) -> dict[str, str]:
    from fidelity_eva.system_fidelity import system_result_to_dict
    from fidelity_eva.final_scoring import apply_v5_scoring
    from fidelity_eva.execution_state import project_execution
    apply_v5_scoring(result)
    project_execution(result)
    generation = directory / ".results" / uuid4().hex
    texts = {"system_fidelity.json": json.dumps(system_result_to_dict(result), ensure_ascii=False, indent=2) + "\n"}
    if report is not None:
        texts["system_fidelity.md"] = report
        # Keep relative SVG references portable both in the immutable generation
        # and beside the top-level compatibility Markdown. Assets participate in
        # the same manifest and hash validation as the report itself.
        from fidelity_eva.report_assets import REPORT_ASSETS
        if any(name in report for name in REPORT_ASSETS):
            texts.update(REPORT_ASSETS)
    records = {}
    for name, content in texts.items():
        target = generation / name
        atomic_write_text(target, content)
        records[name] = {"path": target.relative_to(directory).as_posix(),
                         "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
    # Compatibility copies are independently atomic. The manifest remains the
    # authoritative commit point, so interruption cannot mix generations for readers.
    for name, content in texts.items():
        atomic_write_text(directory / name, content)
    atomic_write_json(directory / "result_manifest.json", {
        "schema_version": 1, "run_id": result.run_metadata.get("run_id"), "files": records,
    })
    _prune_generations(directory / ".results")
    paths = {"system_fidelity_json": str(generation / "system_fidelity.json"),
             "result_manifest": str(directory / "result_manifest.json")}
    if report is not None:
        paths["system_fidelity_report"] = str(generation / "system_fidelity.md")
    return paths


def load_result(path: Path | str):
    """Read the committed generation, or a legacy standalone JSON artifact."""
    from fidelity_eva.system_fidelity import system_result_from_dict
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    pointer = directory / "result_manifest.json"
    if pointer.exists() and (path.is_dir() or path.name == "system_fidelity.json"):
        manifest = json.loads(pointer.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported result manifest version")
        for record in manifest["files"].values():
            target = (directory / record["path"]).resolve()
            if directory.resolve() not in target.parents:
                raise ValueError("Result manifest path escapes its directory")
            if hashlib.sha256(target.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError("Committed artifact hash mismatch")
        path = directory / manifest["files"]["system_fidelity.json"]["path"]
    elif path.is_dir():
        path = directory / "system_fidelity.json"
    return system_result_from_dict(json.loads(path.read_text(encoding="utf-8")))
