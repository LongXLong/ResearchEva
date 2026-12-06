"""Phase 11: Script repair — auto-fix and re-run.

Applies error diagnoses to fix scripts and re-executes them.
Loops up to max_retries times per script.

Input:  error_diagnoses, evaluation_scripts, run_records
Output: updated evaluation_scripts (new versions), new run_records
"""

from __future__ import annotations

import json
import logging
import re
import ast
import sys
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    tomllib = None
from datetime import datetime, timezone
from pathlib import Path

from effectiveness_eva.core.wm import WorkingMemory
from effectiveness_eva.core.context import PipelineContext
from effectiveness_eva.core.run_status import compact_output_for_wm, derive_execution_status
from effectiveness_eva.core.sandbox import Sandbox
from effectiveness_eva.core.script_contract import validate_generated_script
from effectiveness_eva.stages.phase8_script_generation.runner import _generate_deterministic
from effectiveness_eva.stages.phase10_error_diagnosis.runner import (
    _diagnose_deterministic,
    _diagnose_with_llm,
    _diagnosis_context_from_run,
)

logger = logging.getLogger(__name__)


def run_script_repair(
    wm: WorkingMemory,
    ctx: PipelineContext,
    output_dir: Path,
) -> None:
    """Apply fixes and re-execute failed scripts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir = ctx.output_dir / "script_generation"

    diagnoses = wm.get_collection("error_diagnoses")
    scripts = wm.get_collection("evaluation_scripts")
    runs = wm.get_collection("run_records")
    plans = wm.get_collection("script_plans")

    # Find un-applied diagnoses
    pending = [
        (d_id, d) for d_id, d in sorted(diagnoses.items())
        if (
            not d.get("applied")
            and not d.get("repair_skipped_reason")
            and d.get("confidence", 0) > 0.3
        )
    ]

    if not pending:
        logger.info("[phase11_script_repair] no pending fixes to apply")
        return

    sandbox = Sandbox(
        sandbox_type=ctx.sandbox_type,
        timeout_seconds=ctx.timeout_seconds,
        code_root=ctx.code_root,
    )

    max_retries = ctx.max_retries
    repair_count = 0
    repair_records = []
    run_counter = _max_run_number(runs)
    diagnosis_counter = _max_diagnosis_number(diagnoses)

    queue = list(pending)
    while queue:
        diagnosis_id, diagnosis = queue.pop(0)
        script_id = diagnosis.get("script_id", "")
        fix_strategy = diagnosis.get("fix_strategy", "")
        fixed_code = diagnosis.get("fixed_code_snippet", "")

        script = scripts.get(script_id, {})
        if not script:
            continue
        plan = plans.get(script.get("plan_id", ""), {})

        # ``max_retries`` means repair attempts after the initial execution.
        # Initial phase9 runs have attempt_number=1 and must not consume the
        # repair budget, otherwise ``--max-retries 1`` would never repair.
        attempt = _count_repair_attempts(runs, script_id) + 1
        if attempt > max_retries:
            logger.info("[phase11_script_repair] %s exceeded max retries (%d)", script_id, max_retries)
            continue

        if _normalize_fix_strategy(fix_strategy) == "increase_timeout":
            reason = "timeout diagnosis requires rerunning with a larger --timeout, not source rewriting"
            logger.info("[phase11_script_repair] skipping %s: %s", script_id, reason)
            wm.upsert("error_diagnoses", diagnosis_id, {
                "applied": False,
                "repair_skipped_reason": reason,
            }, step="script_repair")
            repair_records.append({
                "diagnosis_id": diagnosis_id,
                "script_id": script_id,
                "status": "skipped",
                "reason": reason,
            })
            continue

        logger.info("[phase11_script_repair] fixing %s (attempt %d, strategy=%s)",
                    script_id, attempt, fix_strategy)

        # Apply fix
        source = script.get("source_code", "")
        new_source = _apply_fix(source, fixed_code, fix_strategy, ctx, diagnosis, plan, wm)
        workspace_fix = {"applied": False, "reason": "generated harness repair selected"}
        if not new_source or new_source == source:
            workspace_fix = _apply_workspace_source_fix(ctx, diagnosis, fixed_code)

        if workspace_fix.get("applied") and (not new_source or new_source == source):
            new_source = source

        if not workspace_fix.get("applied") and (not new_source or new_source == source):
            logger.info("[phase11_script_repair] no applicable change for %s", script_id)
            wm.upsert("error_diagnoses", diagnosis_id, {
                "applied": False,
                "repair_skipped_reason": "diagnosis did not yield a complete applicable script",
            }, step="script_repair")
            repair_records.append({
                "diagnosis_id": diagnosis_id,
                "script_id": script_id,
                "status": "skipped",
                "reason": "no applicable source change",
            })
            continue
        issues = validate_generated_script(new_source, plan)
        if issues:
            logger.info(
                "[phase11_script_repair] rejected invalid repair for %s: %s",
                script_id,
                "; ".join(issues),
            )
            wm.upsert("error_diagnoses", diagnosis_id, {
                "applied": False,
                "repair_skipped_reason": "invalid repaired script: " + "; ".join(issues)[:300],
            }, step="script_repair")
            repair_records.append({
                "diagnosis_id": diagnosis_id,
                "script_id": script_id,
                "status": "skipped",
                "reason": "invalid repaired script: " + "; ".join(issues)[:300],
            })
            continue

        # Create new script version
        new_version = str(int(script.get("version", "1")) + 1)

        # Write updated script to disk
        script_path = scripts_dir / f"{script_id.lower()}.py"
        script_path.write_text(new_source, encoding="utf-8")

        # Update script in WM
        wm.upsert("evaluation_scripts", script_id, {
            "source_code": new_source,
            "version": new_version,
            "previous_version": f"{script_id}_v{script.get('version', '1')}",
            "change_log": _repair_change_log(fix_strategy, diagnosis, workspace_fix),
            "status": "fixed",
            "line_count": len(new_source.splitlines()),
        }, step="script_repair")

        # Re-execute
        run_counter += 1
        run_id = f"RUN_{run_counter:03d}"

        result = sandbox.execute(
            script_path,
            cwd=scripts_dir,
            timeout_seconds=ctx.timeout_seconds,
        )

        stdout_file = output_dir / f"{run_id.lower()}_stdout.txt"
        stderr_file = output_dir / f"{run_id.lower()}_stderr.txt"
        stdout_file.write_text(result.stdout, encoding="utf-8", errors="replace")
        stderr_file.write_text(result.stderr, encoding="utf-8", errors="replace")

        run_status, run_success, error_summary = derive_execution_status(result)

        run_record = {
            "run_id": run_id,
            "script_id": script_id,
            "script_version": new_version,
            "attempt_number": attempt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": result.runtime_seconds,
            "exit_code": result.exit_code,
            "timeout": result.timeout,
            "stdout": compact_output_for_wm(result.stdout),
            "stderr": compact_output_for_wm(result.stderr),
            "stdout_file": str(stdout_file),
            "stderr_file": str(stderr_file),
            "output_files": _find_output_files(scripts_dir, script_id),
            "status": run_status,
            "error_summary": error_summary,
        }

        wm.upsert("run_records", run_id, run_record, step="script_repair")

        # Mark diagnosis as applied
        wm.upsert("error_diagnoses", diagnosis_id, {
            "applied": True,
            "fixed_script_version": f"{script_id}_v{new_version}",
        }, step="script_repair")

        # Update script status based on re-execution
        if run_status in {"partial", "partial_success"}:
            script_status = run_status
        else:
            script_status = "success" if run_success else "failed"
        wm.upsert("evaluation_scripts", script_id, {
            "status": script_status,
        }, step="script_repair")

        repair_records.append({
            "diagnosis_id": diagnosis_id,
            "script_id": script_id,
            "run_id": run_id,
            "script_version": new_version,
            "status": script_status,
            "fix_strategy": fix_strategy,
            "workspace_fix": workspace_fix,
        })
        repair_count += 1

        current_runs = wm.get_collection("run_records")
        if not run_success and _count_repair_attempts(current_runs, script_id) < max_retries:
            diagnosis_counter += 1
            next_diagnosis_id = f"DIAG_{diagnosis_counter:03d}"
            next_script = wm.get_node("evaluation_scripts", script_id) or script
            if ctx.llm is not None:
                ctx.llm.set_step(f"phase11_diagnose_{run_id}")
                plan_for_diag = wm.get_node("script_plans", next_script.get("plan_id", "")) if next_script.get("plan_id") else None
                next_diagnosis = _diagnose_with_llm(ctx.llm, run_record, next_script, wm, plan_for_diag)
            else:
                next_diagnosis = _diagnose_deterministic(run_record, next_script)
            for key, value in _diagnosis_context_from_run(run_record).items():
                if value and not next_diagnosis.get(key):
                    next_diagnosis[key] = value
            next_diagnosis.update({
                "diagnosis_id": next_diagnosis_id,
                "run_id": run_id,
                "script_id": script_id,
                "applied": False,
                "fixed_script_version": "",
            })
            wm.upsert(
                "error_diagnoses",
                next_diagnosis_id,
                next_diagnosis,
                step="script_repair_diagnosis",
            )
            queue.append((next_diagnosis_id, next_diagnosis))

    (output_dir / "repair_records.json").write_text(
        json.dumps(repair_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("[phase11_script_repair] applied %d repairs", repair_count)


def _count_repair_attempts(runs: dict, script_id: str) -> int:
    """Count previous repair executions for a script.

    Phase 9 records the first execution with ``attempt_number=1``. Repair
    attempts are also numbered from 1 in phase 11, so the reliable signal for a
    previous repair is a script version greater than the initial version.
    """
    count = 0
    for run in runs.values():
        if run.get("script_id") != script_id:
            continue
        try:
            version = int(str(run.get("script_version", "1")))
        except ValueError:
            version = 1
        if version > 1:
            count += 1
    return count


def _max_run_number(runs: dict) -> int:
    """Return the largest numeric RUN id already present."""
    max_id = 0
    for run_id in runs:
        match = re.search(r"(\d+)$", str(run_id))
        if match:
            max_id = max(max_id, int(match.group(1)))
    return max_id


def _max_diagnosis_number(diagnoses: dict) -> int:
    """Return the largest numeric diagnosis id already present."""
    max_id = 0
    for diagnosis_id in diagnoses:
        match = re.search(r"(\d+)$", str(diagnosis_id))
        if match:
            max_id = max(max_id, int(match.group(1)))
    return max_id


def _apply_fix(
    source: str,
    fixed_snippet: str,
    strategy: str,
    ctx: PipelineContext,
    diagnosis: dict,
    plan: dict,
    wm: WorkingMemory | None = None,
) -> str:
    """Apply a fix to the source code based on the strategy."""
    if not source:
        return ""

    strategy = _normalize_fix_strategy(strategy)
    regenerated = _regenerate_entry_harness_if_applicable(source, ctx, diagnosis, plan, wm)
    if regenerated:
        return regenerated

    if strategy == "retry_with_modified_args":
        retried = _retry_with_modified_args(source, ctx, diagnosis, plan)
        if retried:
            return retried

    missing_import = _extract_missing_package(diagnosis, fixed_snippet)
    if missing_import and _looks_like_dependency_failure(diagnosis, fixed_snippet):
        packages = _dependency_packages_for_repair(source, missing_import, ctx)
        if packages:
            source = _inject_dependency_preflight(source, packages)
        else:
            source = _inject_pythonpath_preflight(source, ctx.code_root)

    if strategy == "add_sys_path":
        return _inject_pythonpath_preflight(source, ctx.code_root)

    elif strategy == "replace_import":
        candidate = _clean_source(fixed_snippet)
        if _is_complete_valid_script(candidate, plan):
            return candidate

    elif strategy in ("fix_api_call", "rewrite_logic"):
        candidate = _clean_source(fixed_snippet)
        if _is_complete_valid_script(candidate, plan):
            return candidate
        # Try LLM-based full regeneration with accumulated error context
        if ctx.llm is not None:
            regenerated = _llm_regenerate_script(ctx, plan, diagnosis, source, wm)
            if regenerated and _is_complete_valid_script(regenerated, plan):
                return regenerated
        # Fallback: deterministic harness regeneration
        regenerated = _regenerate_entry_harness_if_applicable(source, ctx, diagnosis, plan, wm)
        if regenerated:
            return regenerated

    elif strategy == "fix_data_path":
        if fixed_snippet and len(fixed_snippet) > 10:
            # Replace the path in source
            return source  # Conservative: only replace if we have a good fix

    elif strategy in {"pip_install", "pre_install", "add_config"}:
        package = _extract_missing_package(diagnosis, fixed_snippet)
        if package:
            packages = _dependency_packages_for_repair(source, package, ctx)
            return _inject_dependency_preflight(source, packages)

    return source


def _apply_workspace_source_fix(ctx: PipelineContext, diagnosis: dict, fixed_snippet: str) -> dict:
    """Apply a precise source-code fix inside the isolated repository copy.

    Some failures come from the evaluated repository entry point, not from the
    generated wrapper. When the diagnosis gives a concrete file/line and a
    single replacement statement, repair the workspace copy directly. This is
    intentionally narrow: it never edits outside ctx.code_root and the repaired
    file must compile before the change is accepted.
    """
    if not ctx.isolate_workspace or ctx.workspace_root is None:
        return {
            "applied": False,
            "reason": "workspace source edits require isolated workspace mode",
        }
    try:
        ctx.code_root.resolve().relative_to(ctx.workspace_root.resolve())
    except (OSError, ValueError):
        return {
            "applied": False,
            "reason": "code root is not inside isolated workspace root",
        }

    location = _diagnosis_source_location(ctx, diagnosis)
    if not location:
        return {"applied": False, "reason": "no precise workspace source edit"}

    file_path, line_number = location
    try:
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return {"applied": False, "reason": f"cannot read source file: {exc}"}

    if line_number < 1 or line_number > len(lines):
        return {"applied": False, "reason": "diagnosed line is outside source file"}

    old_line = lines[line_number - 1]
    replacement = _single_line_replacement(fixed_snippet)
    if not replacement:
        replacement = _infer_single_line_replacement(old_line, diagnosis)
    if not replacement:
        return {"applied": False, "reason": "no precise workspace source edit"}

    indent = old_line[:len(old_line) - len(old_line.lstrip())]
    new_line = indent + replacement.lstrip()
    if old_line == new_line:
        return {"applied": False, "reason": "replacement is identical to source"}

    repaired_lines = list(lines)
    repaired_lines[line_number - 1] = new_line
    repaired_text = "\n".join(repaired_lines) + ("\n" if file_path.read_text(encoding="utf-8", errors="replace").endswith("\n") else "")
    try:
        compile(repaired_text, str(file_path), "exec")
    except SyntaxError as exc:
        return {"applied": False, "reason": f"replacement does not compile: {exc}"}

    file_path.write_text(repaired_text, encoding="utf-8")
    rel_path = file_path.resolve().relative_to(ctx.code_root.resolve())
    logger.info(
        "[phase11_script_repair] patched workspace source %s:%d",
        rel_path,
        line_number,
    )
    return {
        "applied": True,
        "file": str(rel_path),
        "line": line_number,
        "old_line": old_line.strip(),
        "new_line": new_line.strip(),
    }


def _retry_with_modified_args(source: str, ctx: PipelineContext, diagnosis: dict, plan: dict) -> str:
    """Rebuild an entry harness with safer CLI arguments."""
    if not _plan_runs_entry_point(plan):
        return ""
    adjusted = json.loads(json.dumps(plan, default=str))
    fix_action = diagnosis.get("fix_action", {}) or {}
    for step in adjusted.get("call_sequence", []) or []:
        if step.get("action") != "run_entry_point":
            continue
        params = step.setdefault("params", {})
        args = list(params.get("args", []) or [])
        args = _adjust_cli_args(args, fix_action)
        params["args"] = args
    regenerated = _generate_deterministic(WorkingMemory(), ctx, adjusted)
    if regenerated and regenerated != source and _is_complete_valid_script(regenerated, adjusted):
        return regenerated
    return ""


def _adjust_cli_args(args: list, fix_action: dict) -> list[str]:
    normalized = [str(arg) for arg in args]
    argument = str(fix_action.get("argument") or fix_action.get("remove_argument") or "")
    if fix_action.get("type") == "retry_with_modified_args" and argument:
        for idx, arg in enumerate(normalized):
            if _same_cli_arg(arg, argument):
                if fix_action.get("remove_argument"):
                    del normalized[idx: idx + 2]
                    return normalized
                value = fix_action.get("value")
                choices = fix_action.get("choices") or []
                if value is None and choices:
                    value = choices[0]
                if value is not None:
                    if idx + 1 < len(normalized) and not normalized[idx + 1].startswith("-"):
                        normalized[idx + 1] = str(value)
                    else:
                        normalized.insert(idx + 1, str(value))
                    return normalized
    for idx, arg in enumerate(list(normalized[:-1])):
        lower = arg.lower().lstrip("-").replace("-", "_")
        if lower in {"epochs", "epoch", "num_epochs", "num_epoch", "n_iter", "iterations", "max_iter", "steps"}:
            normalized[idx + 1] = str(min(_safe_int(normalized[idx + 1], 5), 5))
        elif lower in {"batch_size", "batch"}:
            normalized[idx + 1] = str(max(1, min(_safe_int(normalized[idx + 1], 32), 32)))
    return normalized


def _same_cli_arg(left: str, right: str) -> bool:
    clean = lambda value: str(value).lstrip("-").replace("-", "_").lower()
    return clean(left) == clean(right)


def _safe_int(value: str, fallback: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return fallback


def _diagnosis_source_location(ctx: PipelineContext, diagnosis: dict) -> tuple[Path, int] | None:
    """Extract a safe workspace file and line number from diagnosis text."""
    target_file = str(diagnosis.get("target_file", "") or "").strip()
    try:
        target_line = int(diagnosis.get("target_line", 0) or 0)
    except (TypeError, ValueError):
        target_line = 0
    if target_file and target_line > 0:
        path = _safe_workspace_path(ctx.code_root, target_file)
        if path is not None and path.exists() and path.is_file():
            return path, target_line

    text = "\n".join(
        str(diagnosis.get(key, ""))
        for key in (
            "traceback",
            "error_traceback",
            "error_line",
            "error_message",
            "root_cause",
            "fix_description",
        )
    )
    patterns = [
        r'File\s+["\']([^"\']+\.py)["\'],\s+line\s+(\d+)',
        r'([^\s`"\']+\.py)\s+line\s+(\d+)',
        r'([^\s`"\']+\.py):(\d+)',
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            raw_path, raw_line = match.group(1), match.group(2)
            try:
                line_number = int(raw_line)
            except ValueError:
                continue
            path = _safe_workspace_path(ctx.code_root, raw_path)
            if path is not None and path.exists() and path.is_file():
                return path, line_number
    return None


def _safe_workspace_path(code_root: Path, raw_path: str) -> Path | None:
    """Resolve a diagnosis path only if it stays inside code_root."""
    candidate = Path(str(raw_path).strip())
    if not candidate.is_absolute():
        candidate = code_root / candidate
    try:
        resolved = candidate.resolve()
        root = code_root.resolve()
    except OSError:
        return None
    if resolved == root or root in resolved.parents:
        return resolved
    return None


def _single_line_replacement(snippet: str) -> str:
    """Extract a compilable single-line statement from a diagnosis snippet."""
    cleaned = _clean_source(snippet or "")
    candidates = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if len(candidates) != 1:
        return ""
    line = candidates[0]
    try:
        ast.parse(line)
    except SyntaxError:
        return ""
    return line


def _infer_single_line_replacement(old_line: str, diagnosis: dict) -> str:
    """Infer a safe single-line fix for common Python runtime mistakes."""
    text = "\n".join(str(diagnosis.get(key, "")) for key in (
        "error_type",
        "error_category",
        "error_message",
        "error_traceback",
        "root_cause",
        "fix_description",
    )).lower()
    stripped = old_line.strip()
    if "not callable" in text and "str" in text:
        candidate = re.sub(
            r"([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\(([^()]+)\)",
            r"\1 + (\2)",
            stripped,
            count=1,
        )
        if candidate != stripped:
            try:
                ast.parse(candidate)
            except SyntaxError:
                return ""
            return candidate
    return ""


def _repair_change_log(fix_strategy: str, diagnosis: dict, workspace_fix: dict) -> str:
    """Create a concise change log for script/workspace repairs."""
    root_cause = diagnosis.get("root_cause", "")[:100]
    if workspace_fix.get("applied"):
        return (
            f"Auto-repair workspace source {workspace_fix.get('file')}:{workspace_fix.get('line')} "
            f"via {fix_strategy} — {root_cause}"
        )
    return f"Auto-repair: {fix_strategy} — {root_cause}"


def _normalize_fix_strategy(strategy: str) -> str:
    """Map LLM strategy variants to the repair actions this stage supports."""
    normalized = str(strategy or "").strip().lower().replace("-", "_")
    aliases = {
        "set_pythonpath": "add_sys_path",
        "set_python_path": "add_sys_path",
        "add_pythonpath": "add_sys_path",
        "fix_pythonpath": "add_sys_path",
        "install_dependency": "pip_install",
        "install_dependencies": "pip_install",
        "add_dependency": "pip_install",
        "add_dependencies": "pip_install",
        "install_package": "pip_install",
        "install_requirements": "pip_install",
        "pip_install_dependency": "pip_install",
        "modify_args": "retry_with_modified_args",
        "modified_args": "retry_with_modified_args",
        "reduce_training": "retry_with_modified_args",
        "retry_with_args": "retry_with_modified_args",
    }
    return aliases.get(normalized, normalized)


def _looks_like_dependency_failure(diagnosis: dict, fixed_snippet: str) -> bool:
    """Return true when the diagnosis is about import/package availability."""
    text = "\n".join(
        str(part)
        for part in (
            diagnosis.get("error_type", ""),
            diagnosis.get("error_category", ""),
            diagnosis.get("root_cause", ""),
            diagnosis.get("fix_description", ""),
            diagnosis.get("error_message", ""),
            fixed_snippet,
        )
        if part
    ).lower()
    return any(
        signal in text
        for signal in (
            "no module named",
            "modulenotfounderror",
            "importerror",
            "dependency_missing",
            "missing dependency",
            "missing package",
            "pip install",
        )
    )

def _regenerate_entry_harness_if_applicable(
    source: str,
    ctx: PipelineContext,
    diagnosis: dict,
    plan: dict,
    wm: WorkingMemory | None = None,
) -> str:
    """Rebuild a complete script for entry-point parsing/logic failures.

    Error diagnoses often contain local snippets. For generated evaluation
    scripts, snippet patching is brittle; the safer generic repair is to rebuild
    the whole harness from the script plan, using the shared deterministic
    parser and cwd inference from phase 8.
    """
    if not (_plan_runs_entry_point(plan) or _plan_runs_custom_experiment(plan)):
        return ""
    if not _looks_like_harness_logic_failure(diagnosis):
        return ""
    regenerated = _generate_deterministic(wm or WorkingMemory(), ctx, plan)
    if regenerated and regenerated != source and _is_complete_valid_script(regenerated, plan):
        return regenerated
    return ""


def _plan_runs_entry_point(plan: dict) -> bool:
    return any(
        step.get("action") == "run_entry_point" and step.get("target")
        for step in plan.get("call_sequence", []) or []
    )


def _plan_runs_custom_experiment(plan: dict) -> bool:
    return any(
        step.get("action") == "run_custom_experiment" and step.get("target")
        for step in plan.get("call_sequence", []) or []
    )


def _looks_like_harness_logic_failure(diagnosis: dict) -> bool:
    text = "\n".join(
        str(diagnosis.get(key, ""))
        for key in ("error_type", "error_category", "root_cause", "fix_description")
    ).lower()
    signals = (
        "regex",
        "parse",
        "parsing",
        "json",
        "metric",
        "stdout",
        "output format",
        "last line",
        "logic_error",
        "runtimeerror",
        "dataerror",
        "typeerror",
        "type_error",
        "parameter",
        "binding",
        "not iterable",
        "cannot be interpreted",
    )
    return any(signal in text for signal in signals)


def _llm_regenerate_script(
    ctx: PipelineContext,
    plan: dict,
    diagnosis: dict,
    original_source: str,
    wm: WorkingMemory | None = None,
) -> str:
    if not ctx.llm:
        return ""

    target = ""
    for step in plan.get("call_sequence", []) or []:
        t = step.get("target", "")
        if t:
            target = t
            break

    api_context = ""
    if wm and target:
        code_functions = wm.get_collection("code_functions")
        target_funcs = []
        for qname, func in code_functions.items():
            if func.get("module") == target:
                target_funcs.append({
                    "name": qname.rsplit(":", 1)[-1],
                    "parameters": func.get("parameters", []),
                    "is_method": func.get("is_method", False),
                    "parent_class": func.get("parent_class", ""),
                })
        if target_funcs:
            api_context = "\nDISCOVERED FUNCTIONS IN TARGET MODULE (use ONLY these — do not invent parameters):\n"
            api_context += json.dumps(target_funcs[:30], indent=2, ensure_ascii=False, default=str)
            api_context += "\n"

    system_prompt = (
        "You are an expert Python developer fixing broken evaluation scripts. "
        "Given the experiment plan, the broken script, the error context, "
        "and a list of discovered functions with their real signatures, "
        "rewrite the ENTIRE script correctly. "
        "ONLY call functions with parameters listed in the discovered functions. "
        "Return ONLY complete, runnable Python source code — no markdown fences, no explanations."
    )

    error_summary = json.dumps({
        "error_type": diagnosis.get("error_type", ""),
        "error_category": diagnosis.get("error_category", ""),
        "root_cause": diagnosis.get("root_cause", ""),
        "fix_description": diagnosis.get("fix_description", ""),
    }, indent=2, ensure_ascii=False)

    plan_summary = json.dumps({
        "experiment_ref": plan.get("experiment_ref", ""),
        "description": plan.get("description", ""),
        "entry_strategy": plan.get("entry_strategy", ""),
        "expected_metrics": plan.get("expected_metrics", []),
        "call_sequence": plan.get("call_sequence", []),
        "required_modules": plan.get("required_modules", [])[:10],
    }, indent=2, ensure_ascii=False, default=str)

    user_prompt = f"""Fix this broken evaluation script by rewriting it completely.

EXPERIMENT PLAN:
{plan_summary}

{api_context}ERROR DIAGNOSIS:
{error_summary}

BROKEN SCRIPT (the script that failed):
```python
{original_source[:6000]}
```

CODE ROOT: {ctx.code_root}

REQUIREMENTS FOR THE FIXED SCRIPT:
1. Must be self-contained and executable as: python <script>.py
2. Add 'import sys; sys.path.insert(0, "{ctx.code_root}")' at the top
3. Correct the specific error described in the diagnosis
4. Execute the call_sequence steps from the plan in order
5. Print one final JSON object with {{"status": "success"|"partial_success"|"error", "experiment": "...", "metrics": {{...}}}}
6. Metrics must be real numeric values — never fabricate placeholders
7. Use 'def main():' with 'if __name__ == "__main__": main()'
8. Do NOT use colorama, termcolor, rich, tqdm or any ANSI color codes — all output must be plain text
9. On any error, print JSON with status="error" and the error details, then exit non-zero
10. Do not import modules that aren't needed for the experiment

Return ONLY the complete corrected Python source code."""

    try:
        ctx.llm.set_step(f"phase11_regenerate_{plan.get('plan_id', 'unknown')}")
        source = ctx.llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=8192,
        )
        source = _clean_source(source)
        if source and "def main" in source and len(source) > 200:
            logger.info(
                "[phase11_script_repair] LLM regenerated script for %s (%d chars)",
                plan.get("plan_id", "?"),
                len(source),
            )
            return source
    except Exception as exc:
        logger.warning(
            "[phase11_script_repair] LLM regeneration failed for %s: %s",
            plan.get("plan_id", "?"),
            exc,
        )

    return ""


def _is_complete_valid_script(source: str, plan: dict) -> bool:
    """Accept only complete repaired scripts, not loose code fragments."""
    if not source or "def main" not in source:
        return False
    return not validate_generated_script(source, plan)


_IMPORT_NAME_OVERRIDES = {
    "GitPython": "git",
    "gitpython": "git",
    "opencv-python": "cv2",
    "pillow": "PIL",
    "pyyaml": "yaml",
    "scikit-learn": "sklearn",
    "swe-rex": "swerex",
}

_PACKAGE_NAME_OVERRIDES = {import_name: package for package, import_name in _IMPORT_NAME_OVERRIDES.items()}
_IMPORT_TO_PACKAGE_OVERRIDES = dict(_PACKAGE_NAME_OVERRIDES)
_SAFE_PACKAGE_STOPWORDS = {
    "a",
    "an",
    "all",
    "and",
    "command",
    "dependency",
    "dependencies",
    "environment",
    "editable",
    "package",
    "packages",
    "project",
    "requirements",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements_test.txt",
    "the",
    "using",
}

_INVALID_PACKAGE_TOKENS = {
    "-e",
    "-r",
    "--editable",
    "--requirement",
    "editable",
    "requirements",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements_test.txt",
}


def _extract_missing_package(diagnosis: dict, fixed_snippet: str) -> str:
    """Extract a missing import root from diagnosis text."""
    text = "\n".join(
        str(part)
        for part in (
            diagnosis.get("root_cause", ""),
            diagnosis.get("fix_description", ""),
            diagnosis.get("error_message", ""),
            fixed_snippet,
        )
        if part
    )

    patterns = [
        r"No module named ['\"]([^'\"]+)['\"]",
        r"ModuleNotFoundError:\s*No module named ['\"]([^'\"]+)['\"]",
        r"ImportError:[^\n]*['\"]([^'\"]+)['\"]",
        r"Missing module:\s*([A-Za-z0-9_.-]+)",
        r"['\"]([A-Za-z0-9_.-]+)['\"]\s+(?:module|package|library|dependency)",
        r"(?:module|package|library|dependency)\s+['\"]([A-Za-z0-9_.-]+)['\"]",
        r"missing ['\"]?([A-Za-z0-9_.-]+)['\"]? package",
        r"pip install ([A-Za-z0-9_.-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            package = _clean_package_token(match.group(1))
            if package:
                return package
    return ""


def _clean_package_token(token: str) -> str:
    package = str(token or "").strip().strip("`'\".,;:()[]{}")
    package = package.split()[0] if package else ""
    if not package:
        return ""
    if package.startswith("-") or "/" in package or "\\" in package:
        return ""
    if package.lower() in _INVALID_PACKAGE_TOKENS:
        return ""
    if package.endswith((".txt", ".in", ".toml", ".cfg")):
        return ""
    root = package.split(".")[0]
    if not root or root.lower() in _SAFE_PACKAGE_STOPWORDS:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", package):
        return ""
    return package


def _dependency_packages_for_repair(source: str, primary_package: str, ctx: PipelineContext) -> list[str]:
    """Infer all likely external packages needed by the referenced entry points."""
    packages = set()
    if primary_package and not _is_local_import_root(primary_package.split(".")[0], ctx.code_root):
        packages.add(_package_for_import_root(primary_package.split(".")[0], ctx.code_root))
    for rel_path in _entry_paths_in_script(source):
        file_path = ctx.code_root / rel_path
        if not file_path.exists() or not file_path.is_file():
            continue
        packages.update(_external_import_packages(file_path, ctx.code_root))
    return sorted(packages)


def _entry_paths_in_script(source: str) -> set[Path]:
    """Extract CODE_ROOT/code_root path expressions that point to Python files."""
    paths: set[Path] = set()
    patterns = [
        r"(?:CODE_ROOT|code_root)\s*/\s*['\"]([^'\"]+\.py)['\"]",
        r"(?:CODE_ROOT|code_root)\s*/\s*['\"]([^'\"]+)['\"]\s*/\s*['\"]([^'\"]+\.py)['\"]",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, source):
            parts = [part for part in match.groups() if part]
            if parts:
                paths.add(Path(*parts))
    return paths


def _external_import_packages(file_path: Path, code_root: Path) -> set[str]:
    """Return likely pip package names imported by a repository file."""
    try:
        tree = ast.parse(file_path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return set()

    packages: set[str] = set()
    for node in ast.walk(tree):
        roots: list[str] = []
        if isinstance(node, ast.Import):
            roots.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.append(node.module.split(".")[0])
        for root in roots:
            if not root or root in sys.stdlib_module_names:
                continue
            if _is_local_import_root(root, code_root):
                continue
            packages.add(_package_for_import_root(root, code_root))
    return packages


def _package_for_import_root(import_root: str, code_root: Path) -> str:
    """Map an import root to the package spec that should be installed."""
    root = str(import_root or "").split(".")[0]
    if not root:
        return ""
    if root in _IMPORT_TO_PACKAGE_OVERRIDES:
        return _IMPORT_TO_PACKAGE_OVERRIDES[root]
    manifest_map = _project_dependency_import_map(code_root)
    return manifest_map.get(root, manifest_map.get(_normalize_dist_name(root), root))


def _project_dependency_import_map(code_root: Path) -> dict[str, str]:
    """Build import-root to distribution-name mappings from project metadata."""
    dependencies = _read_project_dependencies(code_root)
    mapping: dict[str, str] = {}
    for spec in dependencies:
        package = _dependency_name(spec)
        if not package:
            continue
        import_name = _IMPORT_NAME_OVERRIDES.get(package.lower())
        candidates = {
            package,
            package.replace("-", "_"),
            package.replace("-", ""),
            _normalize_dist_name(package),
        }
        if import_name:
            candidates.add(import_name)
        for candidate in candidates:
            clean = candidate.strip()
            if clean:
                mapping[clean] = package
    mapping.update(_IMPORT_TO_PACKAGE_OVERRIDES)
    return mapping


def _read_project_dependencies(code_root: Path) -> list[str]:
    """Read dependency specs from common Python project metadata files."""
    dependencies: list[str] = []
    pyproject = code_root / "pyproject.toml"
    if pyproject.exists() and tomllib is not None:
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            project = data.get("project", {}) if isinstance(data, dict) else {}
            dependencies.extend(project.get("dependencies", []) or [])
            optional = project.get("optional-dependencies", {}) or {}
            if isinstance(optional, dict):
                for values in optional.values():
                    if isinstance(values, list):
                        dependencies.extend(values)
        except Exception:
            logger.debug("[phase11_script_repair] failed to read %s", pyproject, exc_info=True)

    for req_file in ("requirements.txt", "requirements-dev.txt", "requirements_test.txt"):
        path = code_root / req_file
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith(("-r ", "--")):
                continue
            dependencies.append(line)
    return dependencies


def _dependency_name(spec: str) -> str:
    text = str(spec or "").strip()
    text = text.split(";", 1)[0].strip()
    match = re.match(r"([A-Za-z0-9_.-]+)", text)
    return match.group(1) if match else ""


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "", str(name or "").lower())


def _is_local_import_root(root: str, code_root: Path) -> bool:
    return (
        (code_root / f"{root}.py").exists()
        or (code_root / root / "__init__.py").exists()
        or (code_root / root).is_dir()
        or any(code_root.glob(f"**/{root}.py"))
        or any(code_root.glob(f"**/{root}/__init__.py"))
    )


def _inject_dependency_preflight(source: str, packages: list[str]) -> str:
    """Insert a generic dependency preflight before the generated script runs."""
    marker = "# Auto-repair dependency preflight"

    dependency_pairs = [
        (_import_name_for_package(package), package)
        for package in packages
        if package
    ]
    if not dependency_pairs:
        return source
    if marker in source:
        return _merge_dependency_preflight(source, dependency_pairs)

    preflight = f'''
{marker}
def _ensure_dependencies(dependencies):
    import importlib.util
    import json
    import subprocess
    import sys

    for import_name, package_name in dependencies:
        if importlib.util.find_spec(import_name) is not None:
            continue
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        except Exception as exc:
            print(json.dumps({{
                "status": "error",
                "error": f"Missing dependency {{import_name}} and failed to install {{package_name}}: {{exc}}",
            }}, ensure_ascii=False))
            sys.exit(1)


_ensure_dependencies({dependency_pairs!r})
'''.strip()

    lines = source.splitlines()
    insert_at = _header_insert_index(lines)
    lines[insert_at:insert_at] = ["", preflight, ""]
    return "\n".join(lines)


def _merge_dependency_preflight(source: str, dependency_pairs: list[tuple[str, str]]) -> str:
    """Upgrade an existing dependency preflight with corrected package names."""
    match = re.search(r"(_ensure_dependencies\()(\[.*?\])(\))", source, flags=re.DOTALL)
    if not match:
        return source

    merged: dict[str, str] = {}
    try:
        existing = ast.literal_eval(match.group(2))
        if isinstance(existing, list):
            for item in existing:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    import_name, package_name = str(item[0]), str(item[1])
                    merged[import_name] = _package_for_import_name(import_name, package_name)
    except Exception:
        logger.debug("[phase11_script_repair] failed to parse existing dependency preflight", exc_info=True)

    for import_name, package_name in dependency_pairs:
        merged[import_name] = _package_for_import_name(import_name, package_name)
    updated_pairs = sorted(merged.items())
    return source[:match.start(2)] + repr(updated_pairs) + source[match.end(2):]


def _package_for_import_name(import_name: str, package_name: str) -> str:
    """Correct stale import-name-as-package pairs when a known mapping exists."""
    root = str(import_name or "").split(".")[0]
    if root in _IMPORT_TO_PACKAGE_OVERRIDES:
        return _IMPORT_TO_PACKAGE_OVERRIDES[root]
    return package_name


def _import_name_for_package(package: str) -> str:
    package_name = _dependency_name(package).lower()
    if package_name in _IMPORT_NAME_OVERRIDES:
        return _IMPORT_NAME_OVERRIDES[package_name]
    return package_name.replace("-", "_")


def _inject_pythonpath_preflight(source: str, code_root: Path) -> str:
    """Ensure imports and subprocesses can see the evaluated repository."""
    marker = "# Auto-repair python path preflight"
    if marker in source:
        return source

    preflight = f'''
{marker}
def _ensure_code_root_on_path(code_root):
    import os
    import sys

    code_root = str(code_root)
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [part for part in existing.split(os.pathsep) if part]
    if code_root not in parts:
        os.environ["PYTHONPATH"] = code_root + (os.pathsep + existing if existing else "")


_ensure_code_root_on_path(r"{code_root}")
'''.strip()

    lines = source.splitlines()
    insert_at = _header_insert_index(lines)
    lines[insert_at:insert_at] = ["", preflight, ""]
    return "\n".join(lines)


def _header_insert_index(lines: list[str]) -> int:
    """Find a safe insertion point after module header and future imports."""
    idx = 0
    if lines and lines[0].startswith("#!"):
        idx = 1
    if idx < len(lines) and "coding" in lines[idx]:
        idx += 1

    while idx < len(lines) and not lines[idx].strip():
        idx += 1

    if idx < len(lines) and lines[idx].lstrip().startswith(('"""', "'''")):
        quote = lines[idx].lstrip()[:3]
        if lines[idx].lstrip().count(quote) >= 2:
            idx += 1
        else:
            idx += 1
            while idx < len(lines):
                if quote in lines[idx]:
                    idx += 1
                    break
                idx += 1

    while idx < len(lines) and lines[idx].strip().startswith((
        "import ",
        "from ",
    )):
        idx += 1

    while idx < len(lines) and lines[idx].startswith("from __future__ import"):
        idx += 1

    return idx


def _clean_source(source: str) -> str:
    """Strip markdown fences from source."""
    text = source.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    return text


def _find_output_files(scripts_dir: Path, script_id: str) -> list[str]:
    """Find output files generated by a script."""
    output_files = []
    prefix = script_id.lower()
    for f in scripts_dir.glob(f"{prefix}*"):
        if f.is_file() and f.suffix != ".py":
            output_files.append(str(f))
    return output_files
