"""Execution-mode boundary for scripts imported from uploaded materials.

The current effectiveness module only provides:
  * ``subprocess``: the generated script inherits the host environment,
    including every model credential available to the evaluator process;
  * ``docker``: declared but not implemented in the module CLI.

Because uploaded code would run in the same security boundary as the model
credentials, the integration layer marks script execution unavailable.  Paper
assessment and plan generation do not execute uploaded code and remain usable.
"""
from __future__ import annotations

ISOLATED_EXECUTOR = False
REASON = (
    "Script execution is unavailable: the current subprocess executor inherits "
    "the host environment, including model credentials. An isolated executor "
    "with restricted file access and no model credentials is required. "
    "Paper assessment and plan generation remain available."
)


def status() -> dict:
    return {
        "available": ISOLATED_EXECUTOR,
        "mode": "script_execution",
        "reason": REASON,
        "required": [
            "Available container or separate execution account",
            "Only task materials and explicitly allowed variables in the script environment",
            "No model credentials in the script process or accessible credential files",
        ],
    }


def require() -> None:
    if not ISOLATED_EXECUTOR:
        raise ValueError(REASON)


def environment_errors(module: str, settings: dict | None = None) -> list[str]:
    settings = settings or {}
    if module == "effectiveness" and settings.get("mode") == "execute":
        return [REASON]
    return []
