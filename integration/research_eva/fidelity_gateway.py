"""Compatibility facade for the shared model configuration resolver."""
from __future__ import annotations

from .model_config import fidelity_checks, fidelity_cli_options


def checks():
    return fidelity_checks()


def cli_options():
    return fidelity_cli_options()
