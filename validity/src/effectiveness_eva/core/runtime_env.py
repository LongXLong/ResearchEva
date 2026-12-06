"""Local runtime environment preparation for script execution."""

from __future__ import annotations

import os
import subprocess
import venv
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None


IMPORT_NAME_OVERRIDES = {
    "GitPython": "git",
    "opencv-python": "cv2",
    "pillow": "PIL",
    "pyyaml": "yaml",
    "scikit-learn": "sklearn",
}


def prepare_runtime_environment(code_root: Path, output_dir: Path) -> dict[str, Any]:
    """Create/use a project-local venv and install missing target dependencies."""
    env_root = output_dir / "runtime_env"
    python_path = _venv_python(env_root)
    created = False
    if not python_path.exists():
        env_root.parent.mkdir(parents=True, exist_ok=True)
        venv.EnvBuilder(with_pip=True, clear=False).create(env_root)
        created = True

    packages = _declared_packages(code_root)
    missing = _missing_packages(packages, python_path)
    install_targets = list(missing)
    editable_installed = False
    if any((code_root / marker).exists() for marker in ("pyproject.toml", "setup.py", "setup.cfg")):
        install_targets.insert(0, "-e")
        install_targets.insert(1, str(code_root))
        editable_installed = True

    install_result = {"returncode": 0, "stdout": "", "stderr": ""}
    if install_targets:
        completed = subprocess.run(
            [str(python_path), "-m", "pip", "install", *install_targets],
            cwd=str(code_root),
            env=_pip_env(),
            text=True,
            capture_output=True,
            timeout=600,
            check=False,
        )
        install_result = {
            "returncode": completed.returncode,
            "stdout": completed.stdout[-4000:],
            "stderr": completed.stderr[-4000:],
        }

    return {
        "venv_path": str(env_root),
        "python_executable": str(python_path),
        "created": created,
        "declared_packages": packages,
        "missing_packages": missing,
        "editable_installed": editable_installed,
        "install_result": install_result,
    }


def _venv_python(env_root: Path) -> Path:
    if os.name == "nt":
        return env_root / "Scripts" / "python.exe"
    return env_root / "bin" / "python"


def _declared_packages(code_root: Path) -> list[str]:
    packages: list[str] = []
    pyproject = code_root / "pyproject.toml"
    if pyproject.exists() and tomllib is not None:
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            packages.extend(_package_name(req) for req in data.get("project", {}).get("dependencies", []) or [])
        except Exception:
            pass
    for req_file in sorted(code_root.glob("requirements*.txt")):
        for line in req_file.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith(("-", "git+")):
                continue
            packages.append(_package_name(stripped))
    return sorted(set(package for package in packages if package))


def _package_name(requirement: str) -> str:
    return requirement.split(";")[0].split("[")[0].replace("_", "-").strip().split("==")[0].split(">=")[0].split("<=")[0].split("~=")[0].split(">")[0].split("<")[0]


def _missing_packages(packages: list[str], python_path: Path) -> list[str]:
    missing: list[str] = []
    for package in packages:
        import_name = IMPORT_NAME_OVERRIDES.get(package, package).replace("-", "_")
        completed = subprocess.run(
            [str(python_path), "-c", f"import {import_name}"],
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if completed.returncode != 0:
            missing.append(package)
    return missing


def _pip_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env
