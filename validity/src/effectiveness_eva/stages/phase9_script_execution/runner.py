"""Phase 9: Script execution — run scripts in sandbox.

Executes each generated evaluation script and records results.

Input:  evaluation_scripts, run_environment
Output: run_records in WM
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext
from effectiveness_eva.core.run_status import compact_output_for_wm, derive_execution_status
from effectiveness_eva.core.sandbox import Sandbox
from effectiveness_eva.core.runtime_env import prepare_runtime_environment

logger = logging.getLogger(__name__)


def run_script_execution(
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Execute all generated evaluation scripts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir = ctx.output_dir / "script_generation"

    # Setup run environment (singleton)
    _ensure_run_environment(wm, ctx)
    runtime_info = prepare_runtime_environment(ctx.code_root, ctx.output_dir)
    wm.upsert("run_environment", "ENV_001", {
        "venv_path": runtime_info.get("venv_path", ""),
        "python_executable": runtime_info.get("python_executable", ""),
        "installed_packages": runtime_info.get("declared_packages", []),
        "dependency_preflight": runtime_info,
    }, step="script_execution", merge_strategy="recurse")

    scripts = wm.get_collection("evaluation_scripts")
    if not scripts:
        logger.warning("[phase9_script_execution] no scripts to execute")
        return

    sandbox = Sandbox(
        sandbox_type=ctx.sandbox_type,
        timeout_seconds=ctx.timeout_seconds,
        code_root=ctx.code_root,
        venv_path=Path(runtime_info.get("venv_path", "")) if runtime_info.get("venv_path") else None,
    )

    run_counter = 0
    all_results = []

    for script_id, script in sorted(scripts.items()):
        if script.get("status") not in ("generated", "fixed"):
            continue

        # Find the script file on disk
        script_path = scripts_dir / f"{script_id.lower()}.py"
        if not script_path.exists():
            logger.warning("[phase9_script_execution] script file not found: %s", script_path)
            continue

        run_counter += 1
        run_id = f"RUN_{run_counter:03d}"

        logger.info("[phase9_script_execution] executing %s → %s", script_id, run_id)

        result = sandbox.execute(
            script_path,
            cwd=scripts_dir,
            timeout_seconds=ctx.timeout_seconds,
        )

        # Write stdout/stderr to files
        stdout_file = output_dir / f"{run_id.lower()}_stdout.txt"
        stderr_file = output_dir / f"{run_id.lower()}_stderr.txt"
        stdout_file.write_text(result.stdout, encoding="utf-8", errors="replace")
        stderr_file.write_text(result.stderr, encoding="utf-8", errors="replace")

        # Detect output files produced by the script
        output_files = _find_output_files(scripts_dir, script_id)
        run_status, run_success, error_summary = derive_execution_status(result)

        run_record = {
            "run_id": run_id,
            "script_id": script_id,
            "script_version": script.get("version", "1"),
            "attempt_number": 1,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": result.runtime_seconds,
            "exit_code": result.exit_code,
            "timeout": result.timeout,
            "stdout": compact_output_for_wm(result.stdout),
            "stderr": compact_output_for_wm(result.stderr),
            "stdout_file": str(stdout_file),
            "stderr_file": str(stderr_file),
            "output_files": output_files,
            "status": run_status,
            "error_summary": error_summary,
        }

        wm.upsert("run_records", run_id, run_record, step="script_execution")
        all_results.append(run_record)

        # Update script status
        if run_status in {"partial", "partial_success"}:
            script_status = run_status
        else:
            script_status = "success" if run_success else "failed"
        wm.upsert("evaluation_scripts", script_id, {
            "status": script_status,
        }, step="script_execution")

    # Save execution summary
    archived_records = [
        run for _run_id, run in sorted(wm.get_collection("run_records").items())
    ]
    (output_dir / "run_records.json").write_text(
        json.dumps(archived_records, indent=2, ensure_ascii=False))

    success_count = sum(1 for r in all_results if r["status"] == "success")
    logger.info(
        "[phase9_script_execution] %d/%d scripts succeeded",
        success_count,
        len(all_results),
    )


def _ensure_run_environment(wm: WorkingMemory, ctx: PipelineContext) -> None:
    """Auto-detect and store run environment as a singleton."""
    import sys

    env_id = "ENV_001"
    existing = wm.get_node("run_environment", env_id)
    if existing:
        return

    wm.upsert("run_environment", env_id, {
        "env_id": env_id,
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "code_root": str(ctx.code_root),
        "source_code_root": str(ctx.source_code_root or ctx.code_root),
        "workspace_root": str(ctx.workspace_root) if ctx.workspace_root else "",
        "isolate_workspace": ctx.isolate_workspace,
        "data_roots": [str(d) for d in ctx.data_roots],
        "venv_path": sys.prefix,
        "installed_packages": [],
        "sandbox_type": ctx.sandbox_type,
        "timeout_seconds": ctx.timeout_seconds,
        "max_memory_mb": 4096,
    }, step="script_execution")


def _find_output_files(scripts_dir: Path, script_id: str) -> list[str]:
    """Find output files generated by a script."""
    output_files = []
    prefix = script_id.lower()
    for f in scripts_dir.glob(f"{prefix}*"):
        if f.is_file() and f.suffix != ".py":
            output_files.append(str(f))
    return output_files
