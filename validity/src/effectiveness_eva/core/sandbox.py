"""Sandbox executor — runs evaluation scripts in isolated subprocesses.

Level 1 (subprocess): Run scripts in a subprocess with timeout.
Level 2 (docker): Run scripts in a Docker container (future).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class SandboxResult:
    """Result of a script execution."""

    exit_code: int
    stdout: str
    stderr: str
    runtime_seconds: float
    timeout: bool = False
    killed: bool = False
    output_files: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.exit_code == 0 and not self.timeout and not self.killed

    @property
    def status(self) -> str:
        if self.timeout:
            return "timeout"
        if self.killed:
            return "killed"
        return "success" if self.exit_code == 0 else "failed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout[:5000],
            "stderr": self.stderr[:5000],
            "runtime_seconds": self.runtime_seconds,
            "timeout": self.timeout,
            "status": self.status,
            "output_files": self.output_files,
        }


class Sandbox:
    """Executes evaluation scripts in a sandboxed environment."""

    def __init__(
        self,
        sandbox_type: str = "subprocess",
        timeout_seconds: int = 300,
        code_root: Path | None = None,
        venv_path: Path | None = None,
    ) -> None:
        self.sandbox_type = sandbox_type
        self.timeout_seconds = timeout_seconds
        self.code_root = code_root or Path.cwd()
        self.venv_path = venv_path

    def execute(
        self,
        script_path: Path,
        *,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
        timeout_seconds: int | None = None,
    ) -> SandboxResult:
        """Execute a Python script and return its result.

        Args:
            script_path: Path to the Python script to execute.
            env: Extra environment variables.
            cwd: Working directory for the script.
            timeout_seconds: Override default timeout.

        Returns:
            SandboxResult with exit code, stdout, stderr, and timing.
        """
        if not script_path.exists():
            return SandboxResult(
                exit_code=-1,
                stdout="",
                stderr=f"Script not found: {script_path}",
                runtime_seconds=0,
            )

        timeout = timeout_seconds or self.timeout_seconds
        work_dir = cwd or script_path.parent

        python_exe = self._resolve_python()

        cmd = [python_exe, str(script_path)]
        logger.info("[sandbox] executing: %s (timeout=%ds)", " ".join(cmd), timeout)

        start = time.time()

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(work_dir),
                env=self._build_env(env),
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            try:
                stdout, stderr = proc.communicate(timeout=timeout)
                runtime = time.time() - start
                exit_code = proc.returncode

                return SandboxResult(
                    exit_code=exit_code,
                    stdout=stdout or "",
                    stderr=stderr or "",
                    runtime_seconds=runtime,
                )

            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    stdout, stderr = proc.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    stdout, stderr = "", ""
                runtime = time.time() - start

                return SandboxResult(
                    exit_code=-1,
                    stdout=stdout or "",
                    stderr=(stderr or "") + "\n[TimeoutExpired] Process killed after timeout",
                    runtime_seconds=runtime,
                    timeout=True,
                )

        except Exception as e:
            runtime = time.time() - start
            return SandboxResult(
                exit_code=-1,
                stdout="",
                stderr=f"Execution error: {e}",
                runtime_seconds=runtime,
                killed=True,
            )

    def _resolve_python(self) -> str:
        """Resolve which Python executable to use."""
        if self.venv_path:
            venv_python = self.venv_path / "Scripts" / "python.exe"
            if venv_python.exists():
                return str(venv_python)
            venv_python = self.venv_path / "bin" / "python"
            if venv_python.exists():
                return str(venv_python)
        return sys.executable

    def _build_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONWARNINGS", "ignore")
        env.setdefault("MPLBACKEND", "Agg")
        if self.code_root:
            existing = env.get("PYTHONPATH", "")
            paths = [str(self.code_root)]
            for p in sys.path:
                if p and p not in ("", ".") and str(self.code_root) not in (p, str(Path(p).resolve())):
                    paths.append(p)
            if existing:
                for part in existing.split(os.pathsep):
                    if part and part not in paths:
                        paths.append(part)
            env["PYTHONPATH"] = os.pathsep.join(paths)
        try:
            import certifi
            env.setdefault("SSL_CERT_FILE", certifi.where())
            env.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
        except ImportError:
            pass
        if extra:
            env.update(extra)
        return env

    def check_dependencies(self, packages: list[str]) -> list[str]:
        """Check which packages from a list are importable. Returns missing ones."""
        missing = []
        for pkg in packages:
            try:
                __import__(pkg)
            except ImportError:
                missing.append(pkg)
        return missing
