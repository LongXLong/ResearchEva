"""Keep evaluator imports bound to the workspace and its source directories read-only."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for module in ('fidelity', 'validity', 'novelty'):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / module / 'src'))


def _load_local_env() -> None:
    """Load integration/local.env (optional project-level config).

    Runs on import so both `scripts/start.ps1` and a manual
    `python -m uvicorn research_eva.api:app` get the same configuration.
    Rules (mirrored by scripts/common.ps1 for the PowerShell helpers):
      * UTF-8, with or without BOM; `KEY=VALUE` lines, `#` comments.
      * Values may be quoted with single or double quotes; blanks are trimmed.
      * Variables already present in the process environment win; the file
        never overrides them and values are never printed or logged.
      * Uploaded task material is never scanned for .env files.
    """
    path = Path(__file__).resolve().parents[1] / 'local.env'
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding='utf-8-sig').splitlines()
    except OSError:
        return
    for line in lines:
        text = line.strip()
        if not text or text.startswith('#'):
            continue
        sep = text.find('=')
        if sep < 1:
            continue
        key = text[:sep].strip()
        value = text[sep + 1:].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if not key or not key.replace('_', 'a').isalnum() or key[0].isdigit():
            continue
        os.environ.setdefault(key, value)


_load_local_env()


def module_entry(name: str) -> str | None:
    """Resolve a module console-script entry from THIS interpreter's environment.

    Manual starts may not have the project venv on PATH (the docs even
    recommend calling ``.venv/Scripts/python`` directly), and a developer
    machine may carry stale global installs of the same command names.  The
    backend must therefore ONLY launch entries that live next to the running
    interpreter; PATH is deliberately not consulted so a wrong-environment
    module can never be picked up silently.  A missing entry surfaces as an
    explicit installation error instead.
    """
    exe = Path(sys.executable).parent / (name + ('.exe' if os.name == 'nt' else ''))
    return str(exe) if exe.is_file() else None
