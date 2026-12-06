"""OpenAI-compatible LLM client."""

import os
import sys
import time

import httpx
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

from novelty_eva.utils.exceptions import LLMConfigurationError


class LLMClient:
    """Small wrapper around the OpenAI Python SDK."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str | None = None):
        load_dotenv()
        self.api_key = api_key or _get_env("OPENAI_API_KEY")
        self.base_url = base_url or _get_env("OPENAI_BASE_URL")
        self.model = model or _get_env("OPENAI_MODEL") or "gpt-4.1"
        self.max_retries = _get_int_env("NOVELTY_GRAPH_LLM_RETRIES", 2)
        self.retry_base_seconds = _get_float_env("NOVELTY_GRAPH_LLM_RETRY_BASE_SECONDS", 2.0)
        self.timeout_seconds = _get_float_env("NOVELTY_GRAPH_LLM_TIMEOUT_SECONDS", 180.0)
        self.trust_environment_proxy = _get_bool_env("NOVELTY_GRAPH_LLM_TRUST_ENV", False)
        if not self.api_key:
            raise LLMConfigurationError("OPENAI_API_KEY is required for LLM extraction")
        client_options = {
            "api_key": self.api_key,
            "base_url": self.base_url,
            "timeout": self.timeout_seconds,
            "max_retries": 0,
        }
        if self.base_url:
            # Explicitly configured OpenAI-compatible endpoints are expected
            # to be independently reachable.  A dedicated transport prevents
            # unrelated shell proxy settings from changing their route.  A
            # deployment that requires an environment proxy can opt in with
            # NOVELTY_GRAPH_LLM_TRUST_ENV=1.
            client_options["http_client"] = httpx.Client(
                timeout=self.timeout_seconds,
                trust_env=self.trust_environment_proxy,
            )
        self.client = OpenAI(**client_options)
        

    def complete(
        self,
        prompt: str,
        text: str,
        *,
        timeout_seconds: float | None = None,
        max_tokens: int | None = None,
        retries: int | None = None,
    ) -> str:
        """Return model text for a prompt and user text."""
        last_error: Exception | None = None
        attempts = max(1, (self.max_retries if retries is None else retries) + 1)
        for attempt in range(1, attempts + 1):
            try:
                request_client = self.client.with_options(timeout=timeout_seconds) if timeout_seconds else self.client
                request = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": prompt + "\n\n"
                         "Write generated explanations, definitions, labels, and summaries in English, "
                         "regardless of the input language. Preserve schema keys, enum values, IDs, "
                         "mathematical notation, publication titles, proper names, and verbatim evidence "
                         "quotations. Do not translate quoted evidence and present it as verbatim."},
                        {"role": "user", "content": text},
                    ],
                }
                if max_tokens is not None:
                    request["max_tokens"] = max_tokens
                if self.model.lower().startswith("spark-x"):
                    request["extra_body"] = {"thinking": {"type": "disabled"}}
                result = request_client.chat.completions.create(**request)
                return result.choices[0].message.content or ""
            except RETRYABLE_OPENAI_ERRORS as exc:
                last_error = exc
                if attempt >= attempts or not _should_retry(exc):
                    raise
                delay = self.retry_base_seconds * (2 ** (attempt - 1))
                time.sleep(delay)
        if last_error:
            raise last_error
        raise RuntimeError("LLM completion failed without an exception")


def _get_env(name: str) -> str | None:
    """Read environment values from process or Windows User/Machine registry."""
    value = os.getenv(name)
    if value:
        return value
    if sys.platform != "win32":
        return None
    try:
        import winreg

        locations = [
            (winreg.HKEY_CURRENT_USER, "Environment"),
            (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        ]
        for root, subkey in locations:
            try:
                with winreg.OpenKey(root, subkey) as key:
                    registry_value, _ = winreg.QueryValueEx(key, name)
                    if registry_value:
                        return str(registry_value)
            except OSError:
                continue
    except Exception:
        return None
    return None


RETRYABLE_OPENAI_ERRORS = (APIConnectionError, APITimeoutError, RateLimitError, APIStatusError)


def _should_retry(exc: Exception) -> bool:
    """Return whether an OpenAI SDK exception is safe to retry."""
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in {408, 409, 429} or exc.status_code >= 500
    return False


def _get_int_env(name: str, default: int) -> int:
    value = _get_env(name)
    if not value:
        return default
    try:
        return max(0, int(value))
    except ValueError:
        return default


def _get_float_env(name: str, default: float) -> float:
    value = _get_env(name)
    if not value:
        return default
    try:
        return max(0.0, float(value))
    except ValueError:
        return default


def _get_bool_env(name: str, default: bool) -> bool:
    value = _get_env(name)
    if not value:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}
