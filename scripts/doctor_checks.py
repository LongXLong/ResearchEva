"""Deep checks for doctor.ps1, executed by the project virtual environment.

Usage:
  python doctor_checks.py --repo <repoRoot> --check entry
  python doctor_checks.py --repo <repoRoot> --check pdf
  python doctor_checks.py --repo <repoRoot> --check parser
  python doctor_checks.py --repo <repoRoot> --check crypto --data-dir <temporary-directory>
  python doctor_checks.py --repo <repoRoot> --check llm --data-dir <runtime-data-directory>

Output: one JSON object. Never print keys, tokens, or the complete process environment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _json_ready(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def check_entry(repo: Path) -> dict:
    """Verify module imports resolve to this repository's editable installations.

    Import the three module packages before research_eva: its __init__ inserts
    module src paths into sys.path, which could mask an incorrect installation.
    """
    import importlib
    import shutil

    result: dict = {"ok": True, "modules": {}, "entries": {}}
    for pkg in ("fidelity_eva", "effectiveness_eva", "novelty_eva"):
        try:
            mod = importlib.import_module(pkg)
            path = str(Path(mod.__file__).resolve())
            result["modules"][pkg] = {
                "ok": True,
                "path": path,
                "in_repo": path.startswith(str(repo)),
            }
        except Exception as exc:  # noqa: BLE001 - Collect all diagnostic failures.
            result["modules"][pkg] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            result["ok"] = False
    try:
        import research_eva  # noqa: F401

        result["modules"]["research_eva"] = {"ok": True, "path": str(Path(research_eva.__file__).resolve()), "in_repo": True}
    except Exception as exc:  # noqa: BLE001
        result["modules"]["research_eva"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        result["ok"] = False

    venv_scripts = str((Path(sys.executable).parent)).lower()
    for cmd in ("fidelity-eva", "effectiveness-eva", "novelty-eva"):
        found = shutil.which(cmd)
        entry = {"found_path": found or "", "in_this_venv": bool(found) and Path(found).parent.resolve().as_posix().lower() == Path(venv_scripts).resolve().as_posix().lower()}
        if not found:
            entry["in_this_venv"] = False
        result["entries"][cmd] = entry
        if not entry["in_this_venv"]:
            result["ok"] = False
    return result


def check_pdf() -> dict:
    """Test parsing with a synthetic single-page PDF without reading real files."""
    result: dict = {"ok": False}
    try:
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "ResearchEva doctor PDF check")
        pdf_bytes = doc.tobytes()
        result["pymupdf"] = pymupdf.__version__ if hasattr(pymupdf, "__version__") else pymupdf.VersionBind
        try:
            import pymupdf4llm

            text = pymupdf4llm.to_markdown(doc)
            result["pymupdf4llm"] = True
            result["roundtrip_ok"] = "ResearchEva" in text
        except ImportError:
            # pymupdf4llm is a fidelity dependency; its absence does not block other modules.
            result["pymupdf4llm"] = False
            result["roundtrip_ok"] = False
        # Also verify basic parsing from a byte stream.
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as reopened:
            result["basic_parse_ok"] = "ResearchEva" in reopened[0].get_text()
        doc.close()
        result["ok"] = bool(result["basic_parse_ok"])
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def check_parser() -> dict:
    """Parse minimal synthetic code with tree-sitter instead of only checking installation."""
    result: dict = {"ok": False}
    sample = b"def doctor_probe(value):\n    total = value + 1\n    return total\n"
    try:
        import tree_sitter  # noqa: F401

        result["tree_sitter"] = True
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"tree_sitter import failed {type(exc).__name__}: {exc}"
        return result
    try:
        from tree_sitter_language_pack import get_parser

        parser = get_parser("python")
        tree = parser.parse(sample)
        root = tree.root_node
        func_nodes = [n for n in root.children if n.type == "function_definition"]
        result["parse_ok"] = root.type == "module" and not root.has_error and len(func_nodes) == 1
        result["language_pack"] = True
        result["ok"] = bool(result["parse_ok"])
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def check_crypto(data_dir: str) -> dict:
    """Test encryption/decryption in a temporary directory without reading real keys."""
    result: dict = {"ok": False}
    probe = "doctor-roundtrip-probe-2718"
    try:
        os_env = __import__("os").environ
        os_env["RESEARCH_EVA_DATA"] = data_dir
        from research_eva import credentials

        blob, cipher = credentials.seal(probe)
        recovered = credentials.unseal(blob, cipher)
        result["cipher"] = cipher  # Backend name only: dpapi / fernet.
        result["roundtrip_ok"] = recovered == probe
        result["ok"] = bool(result["roundtrip_ok"])
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        __import__("os").environ.pop("RESEARCH_EVA_DATA", None)
    return result


def check_llm(data_dir: str) -> dict:
    """Report configuration presence without model calls or plaintext key access."""
    result: dict = {"ok": True, "profiles": {}, "execution": {}}
    try:
        os_env = __import__("os").environ
        os_env["RESEARCH_EVA_DATA"] = data_dir
        from research_eva import execution, model_config

        for name, profile in model_config.profiles().items():
            result["profiles"][name] = {
                "configured": bool(profile.get("configured")),
                "missing": [str(m) for m in profile.get("missing", [])],
            }
        result["execution"] = execution.status()
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["ok"] = False
    finally:
        __import__("os").environ.pop("RESEARCH_EVA_DATA", None)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--check", required=True, choices=["entry", "pdf", "parser", "crypto", "llm"])
    parser.add_argument("--data-dir", default="")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()

    import contextlib
    import io

    # Suppress third-party stdout (e.g., pymupdf/mupdf) so that
    # this script emits only its final JSON object.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if args.check == "entry":
            payload = check_entry(repo)
        elif args.check == "pdf":
            payload = check_pdf()
        elif args.check == "parser":
            payload = check_parser()
        elif args.check == "crypto":
            if not args.data_dir:
                payload = {"ok": False, "error": "crypto check requires --data-dir pointing to a temporary directory"}
                print(_json_ready(payload))
                return 2
            payload = check_crypto(args.data_dir)
        else:
            if not args.data_dir:
                payload = {"ok": False, "error": "llm check requires --data-dir pointing to the runtime data directory"}
                print(_json_ready(payload))
                return 2
            payload = check_llm(args.data_dir)

    print(_json_ready(payload))
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
