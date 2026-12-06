"""Proxy environment helpers for network-dependent subprocesses."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass


@dataclass(frozen=True)
class ProxyConfig:
    """Resolved proxy settings for the current pipeline run."""

    url: str
    source: str


_DEFAULT_PROXY_CANDIDATES = (
    "http://127.0.0.1:7890",
    "http://127.0.0.1:7897",
    "http://127.0.0.1:7899",
    "http://127.0.0.1:1087",
    "http://127.0.0.1:1080",
)


def configure_proxy_environment(
    proxy_url: str | None = None,
    *,
    disabled: bool = False,
) -> ProxyConfig | None:
    """Populate proxy env vars for Python, pip, requests, and subprocesses.

    Existing HTTP(S)_PROXY variables win unless proxy_url is explicitly passed.
    When disabled, NO_PROXY=* also bypasses macOS system proxy discovery.
    When no env var is present, common local proxy ports are probed. This keeps
    pipeline commands simple while still allowing users to override or disable
    proxy behavior from the CLI.
    """
    if disabled:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy", "PIP_PROXY"):
            os.environ.pop(key, None)
        os.environ["NO_PROXY"] = "*"
        os.environ["no_proxy"] = "*"
        return None

    resolved = ""
    source = ""
    if proxy_url:
        resolved = proxy_url
        source = "cli"
    else:
        for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            value = os.environ.get(key, "").strip()
            if value:
                resolved = value
                source = f"env:{key}"
                break
    if not resolved:
        resolved = _detect_local_proxy()
        source = "auto" if resolved else ""
    if not resolved:
        return None

    _apply_proxy_env(resolved)
    return ProxyConfig(url=resolved, source=source)


def _apply_proxy_env(proxy_url: str) -> None:
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ[key] = proxy_url
    for key in ("http_proxy", "https_proxy", "all_proxy"):
        os.environ[key] = proxy_url
    os.environ["PIP_PROXY"] = proxy_url
    os.environ.setdefault("PIP_DEFAULT_TIMEOUT", "60")
    os.environ.setdefault("PIP_RETRIES", "5")


def _detect_local_proxy() -> str:
    for candidate in _DEFAULT_PROXY_CANDIDATES:
        host, port = _parse_host_port(candidate)
        if host and port and _can_connect(host, port):
            return candidate
    return ""


def _parse_host_port(url: str) -> tuple[str, int]:
    without_scheme = url.split("://", 1)[-1]
    host_port = without_scheme.rsplit("@", 1)[-1].split("/", 1)[0]
    if ":" not in host_port:
        return "", 0
    host, port_text = host_port.rsplit(":", 1)
    try:
        return host.strip("[]"), int(port_text)
    except ValueError:
        return "", 0


def _can_connect(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False
