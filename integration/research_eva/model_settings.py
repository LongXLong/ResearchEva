"""Browser-safe, read-only model settings for the main API.

Credential *management* lives on a separate loopback-only listener
(``admin_api``): a browser on another machine resolves ``127.0.0.1`` to itself,
so it cannot reach that listener even when it can reach this API through a
proxy or tunnel.  This module only ever exposes names, sanitized addresses,
the key-set flag and model candidates.
"""
from __future__ import annotations

import os

from fastapi import APIRouter

from . import credentials, literature
from .model_config import SERVICE_DEFAULT_LABEL

router = APIRouter(prefix="/api/model-settings", tags=["model-settings"])


def admin_base() -> str:
    port = int(os.environ.get("RESEARCH_EVA_ADMIN_PORT", "8011") or 0)
    return f"http://127.0.0.1:{port}" if port else ""


def management_state() -> dict:
    from . import admin_api
    running = admin_api.running_port()
    return {
        "admin_base": admin_base() if running else "",
        "management_enabled": bool(running),
        "management_scope": "loopback_only",
        "management_note": (
            "Credentials can be created, edited, disabled, or tested only through local administration. "
            "LAN and public visitors can select available credentials by name only."
        ),
        "service_default_label": SERVICE_DEFAULT_LABEL,
    }


@router.get("")
def settings():
    payload = {
        "credentials": credentials.public_list(),
        "defaults": credentials.public_defaults(),
        "literature": literature.public(),
    }
    payload.update(management_state())
    return payload


@router.get("/credentials")
def credential_list():
    return {"credentials": credentials.public_list(), **management_state()}
