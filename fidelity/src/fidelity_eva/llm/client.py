"""LLM transport abstraction.

The default implementation uses only the standard library so the package can
remain installable before the real model access details are finalized.
"""

from __future__ import annotations

import json
import http.client
import os
import time
import threading
from copy import deepcopy
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from fidelity_eva.llm.config import LLMConfig
from fidelity_eva.llm.parsing import parse_json_object
from fidelity_eva.llm.cancellable_http import urlopen
from fidelity_eva.llm.hedging import race_requests, _HTTP_SLOTS


# A big prompt takes longer than the default request timeout to prefill and
# answer. Cutting such a call off at the default retried the same request three
# times and then split the batch -- three payments for one slow answer. The
# allowance scales with the payload it carries, under a ceiling so a request
# that really is stuck still fails.
PAYLOAD_CHARS_PER_SECOND = 2_000
# Above this size, allow more prefill time when no explicit timeout is supplied.
# Transient failures still follow the configured retry count and total deadline.
OVERSIZED_PAYLOAD_CHARS = 150_000
OVERSIZED_PAYLOAD_CHARS_PER_SECOND = 500
# The gateway generates ~20 t/s under load (case6 run17: a 12k-token
# repo analysis took 9m36s) and input is cached, so a healthy request
# can legitimately run for tens of minutes before its JSON completes.
MAX_REQUEST_TIMEOUT_SECONDS = 1_800.0


def _request_timeout(payload_chars: int, base_seconds: float) -> float:
    rate = (
        OVERSIZED_PAYLOAD_CHARS_PER_SECOND
        if payload_chars >= OVERSIZED_PAYLOAD_CHARS
        else PAYLOAD_CHARS_PER_SECOND
    )
    return min(
        MAX_REQUEST_TIMEOUT_SECONDS,
        max(base_seconds, payload_chars / rate),
    )


class LLMCallError(RuntimeError):
    """Raised when an LLM endpoint cannot return a usable response."""

    # HTTP status a gateway answered with, and any Retry-After hint it sent:
    # the retry loop backs off harder for rate-limit responses instead of
    # re-entering the queue every 4 seconds.
    status_code: int | None = None
    retry_after_seconds: float | None = None


class LLMBudgetError(LLMCallError):
    """A local run budget stopped a request before provider dispatch."""

    def __init__(self, message: str, *, reason_code: str = "budget_limit") -> None:
        super().__init__(message)
        self.reason_code = reason_code


class LLMPayloadError(LLMCallError):
    """Raised when the endpoint rejects the request itself (e.g. prompt too large).

    Retrying an oversized request cannot succeed, so callers should split the
    input instead of retrying.
    """


class LLMIncompleteStreamError(LLMCallError):
    """A started response was interrupted; do not silently regenerate it."""

    response: LLMResponse | None = None


def _error_kind(error: Exception) -> str:
    """Classify failures without depending on a formatted outer message."""
    if isinstance(error, LLMBudgetError):
        return "budget_limited"
    if isinstance(error, LLMPayloadError):
        return "payload_rejected"
    nested = getattr(error, "reason", None) or error.__cause__
    if isinstance(error, TimeoutError) or isinstance(nested, TimeoutError):
        return "timeout"
    message = str(error).lower()
    if any(value in message for value in ("timed out", "timeout", "deadline exceeded", "total deadline")):
        return "timeout"
    if isinstance(error, LLMIncompleteStreamError):
        return "incomplete_stream"
    status = getattr(error, "status_code", None)
    if status == 429:
        return "rate_limited"
    if status is not None:
        return "http_error"
    if isinstance(error, (urllib.error.URLError, OSError, http.client.HTTPException)):
        return "connection_error"
    if isinstance(error, ValueError):
        return "invalid_response"
    if nested is not None and nested is not error:
        return _error_kind(nested)
    return "transport_error"


_PAYLOAD_ERROR_MARKERS = (
    "context length",
    "context_length",
    "maximum context",
    "too large",
    "too long",
    "token limit",
    "request too large",
    "payload too large",
)


def _is_payload_error(status: int, detail: str) -> bool:
    if status == 413:
        return True
    if status != 400:
        return False
    text = detail.lower()
    return any(marker in text for marker in _PAYLOAD_ERROR_MARKERS)


def _response_truncated(response: LLMResponse) -> bool:
    choices = response.raw.get("choices") if isinstance(response.raw, dict) else None
    if not choices:
        return False
    try:
        return choices[0].get("finish_reason") == "length"
    except (AttributeError, IndexError, KeyError, TypeError):
        return False


@dataclass
class LLMResponse:
    """Normalized response from any LLM transport."""

    content: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    request_timeout_seconds: float = 0.0
    timeout_count: int = 0
    raw: dict[str, Any] = field(default_factory=dict)
    request_metrics: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    """Minimal interface required by future fidelity stages."""

    def complete_json(
        self,
        prompt: str,
        *,
        system: str = "",
        schema_hint: str = "",
        max_tokens: int | None = None,
        max_attempts: int | None = None,
        request_timeout_seconds: float | None = None,
        request_total_timeout_seconds: float | None = None,
    ) -> Any: ...

    def complete_text(
        self,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int | None = None,
    ) -> str: ...


class DisabledLLMClient:
    """Fails fast if an LLM-dependent stage is accidentally invoked."""

    def complete_json(self, *_args: Any, **_kwargs: Any) -> Any:
        raise LLMCallError("LLM integration is disabled for this run")

    def complete_text(self, *_args: Any, **_kwargs: Any) -> str:
        raise LLMCallError("LLM integration is disabled for this run")


class MockLLMClient:
    """Deterministic client for tests and dry-run wiring."""

    def __init__(self, responses: list[Any] | dict[str, Any] | None = None) -> None:
        if responses is None:
            responses = []
        self.responses = responses
        self._index = 0
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []

    def complete_json(
        self,
        prompt: str,
        *,
        system: str = "",
        schema_hint: str = "",
        max_tokens: int | None = None,
        max_attempts: int | None = None,
        request_timeout_seconds: float | None = None,
        request_total_timeout_seconds: float | None = None,
    ) -> Any:
        with self._lock:
            self.calls.append({
                "prompt": prompt,
                "system": system,
                "schema_hint": schema_hint,
                "max_tokens": max_tokens,
                "max_attempts": max_attempts,
                "request_timeout_seconds": request_timeout_seconds,
                "request_total_timeout_seconds": request_total_timeout_seconds,
            })
        if isinstance(self.responses, dict):
            return dict(self.responses)
        with self._lock:
            if self._index >= len(self.responses):
                return {}
            value = self.responses[self._index]
            self._index += 1
        return value

    def complete_text(
        self,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int | None = None,
    ) -> str:
        value = self.complete_json(prompt, system=system, max_tokens=max_tokens)
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


class OpenAICompatClient:
    """Small OpenAI-compatible chat client using only ``urllib``.

    ``base_url`` may point to a vendor gateway such as an internal gateway or
    a self-hosted endpoint.  The API key is read from ``api_key_env`` at call
    time and is never written into reports or logs.
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._endpoint = self._chat_endpoint(config.base_url)
        # Batches are extracted concurrently, so the response a caller reads
        # back for its token counts has to be its own.
        self._local = threading.local()

    @property
    def last_response(self) -> LLMResponse | None:
        return getattr(self._local, "response", None)

    @last_response.setter
    def last_response(self, value: LLMResponse | None) -> None:
        self._local.response = value

    @property
    def last_call_metrics(self) -> dict[str, Any]:
        """A snapshot for this thread's entire logical call, including fallback."""
        attempts = deepcopy(getattr(self._local, "attempts", []))
        return {
            "attempts": attempts,
            "http_attempts": len(attempts),
            "failed_attempts": sum(item["execution_status"] != "completed" for item in attempts),
            "timeout_count": sum(item["timed_out"] for item in attempts),
            "input_tokens": sum(item["input_tokens"] for item in attempts),
            "output_tokens": sum(item["output_tokens"] for item in attempts),
            "output_chars": sum(item["output_chars"] for item in attempts),
            # Two distinct signals. `usage_known` stays false whenever any attempt
            # died without reporting usage: a timed-out or cancelled request may
            # still have incurred provider-side usage that nothing can measure,
            # so the cost of the whole call is not known for certain. Whether the
            # totals actually rest on a measured winner is recorded separately,
            # because 17 of 4,421 completed rows on a real batch had a fully
            # measured winner yet read as unknown, which hid that their numbers
            # were grounded.
            "usage_known": all(item["usage_known"] for item in attempts),
            "usage_measured": any(
                item["usage_known"] and item["execution_status"] == "completed"
                for item in attempts) if attempts else False,
            "transport_metrics_available": True,
        }

    def _record_attempt(self, *, started: float, json_mode: bool,
                        response: LLMResponse | None = None, error: Exception | None = None) -> None:
        if getattr(self._local, "request_dispatched", None) is False:
            return
        attempts = getattr(self._local, "attempts", None)
        if attempts is None:
            attempts = self._local.attempts = []
        response = response or getattr(error, "response", None)
        raw = getattr(response, "raw", {}) or {}
        usage = raw.get("usage") or {}
        kind = _error_kind(error) if error is not None else ""
        attempts.append({
            "attempt_index": len(attempts) + 1,
            "json_mode": json_mode,
            "execution_status": "failed" if error is not None else "completed",
            "error_kind": kind,
            "status_code": getattr(error, "status_code", None),
            "elapsed_seconds": time.perf_counter() - started,
            "timed_out": kind == "timeout" or (error is not None and bool(getattr(response, "timeout_count", 0))),
            "usage_known": all(usage.get(key) is not None for key in ("prompt_tokens", "completion_tokens")),
            "input_tokens": int(getattr(response, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(response, "completion_tokens", 0) or 0),
            "output_chars": len(getattr(response, "content", "") or ""),
            "request_timeout_seconds": float(getattr(response, "request_timeout_seconds", 0) or 0),
        })

    def _mark_response_invalid(self, error: Exception) -> None:
        attempts = getattr(self._local, "attempts", [])
        if attempts and attempts[-1]["execution_status"] == "completed":
            attempts[-1]["execution_status"] = "failed"
            attempts[-1]["error_kind"] = "truncated" if "truncat" in str(error).lower() or "finish_reason is length" in str(error) else "invalid_json"

    def _attach_metrics(self, error: Exception | None = None) -> None:
        metrics = self.last_call_metrics
        if error is not None:
            error.request_metrics = metrics
            error.http_attempts = metrics["http_attempts"]
            error.timeout_count = metrics["timeout_count"]
        if self.last_response is not None:
            self.last_response.request_metrics = metrics
            self.last_response.timeout_count = metrics["timeout_count"]

    @staticmethod
    def _chat_endpoint(base_url: str) -> str:
        root = (base_url or "https://api.openai.com/v1").rstrip("/")
        return f"{root}/chat/completions"

    def complete_json(
        self,
        prompt: str,
        *,
        system: str = "",
        schema_hint: str = "",
        max_tokens: int | None = None,
        max_attempts: int | None = None,
        request_timeout_seconds: float | None = None,
        request_total_timeout_seconds: float | None = None,
        temperature: float | None = None,
    ) -> Any:
        self.last_response = None
        self._local.attempts = []
        self._local.expect_json = True
        self._local.call_deadline = time.monotonic() + float(request_total_timeout_seconds or self.config.request_total_timeout_seconds)
        try:
            value = self._complete_json_impl(
                prompt, system=system, schema_hint=schema_hint, max_tokens=max_tokens,
                max_attempts=max_attempts, request_timeout_seconds=request_timeout_seconds,
                request_total_timeout_seconds=request_total_timeout_seconds, temperature=temperature,
            )
        except Exception as exc:
            if isinstance(exc, ValueError):
                self._mark_response_invalid(exc)
            self._attach_metrics(exc)
            raise
        self._attach_metrics()
        return value

    def _complete_json_impl(
        self, prompt: str, *, system: str = "", schema_hint: str = "",
        max_tokens: int | None = None, max_attempts: int | None = None,
        request_timeout_seconds: float | None = None,
        request_total_timeout_seconds: float | None = None,
        temperature: float | None = None,
    ) -> Any:
        response: LLMResponse | None = None
        try:
            response = self._complete(
                prompt,
                system=system,
                json_mode=True,
                schema_hint=schema_hint,
                max_tokens=max_tokens,
                max_attempts=max_attempts,
                request_timeout_seconds=request_timeout_seconds,
                request_total_timeout_seconds=request_total_timeout_seconds,
                temperature=temperature,
            )
            self.last_response = response
            if _response_truncated(response):
                raise ValueError("response finish_reason is length")
            return parse_json_object(response.content)
        except ValueError as exc:
            self._mark_response_invalid(exc)
            if response is None:
                raise
            if _response_truncated(response):
                # A truncated response cannot contain the full JSON object,
                # and resending with the same max_tokens would truncate again.
                raise ValueError(
                    f"LLM output truncated at max_tokens={max_tokens} "
                    f"before the JSON object completed ({exc})"
                ) from exc
            if max_attempts == 1:
                if not response.content.strip():
                    raise LLMCallError("LLM returned an empty response body") from exc
                # The caller will split this batch. A plain-mode fallback would
                # secretly send the same expensive request a second time.
                raise ValueError(f"LLM returned invalid JSON on its single attempt: {exc}") from exc
            # Some gateways/models ignore or mishandle JSON mode on long
            # prompts. Retry once with a plain completion and parse locally.
            response = self._complete(
                prompt,
                system=system,
                json_mode=False,
                max_tokens=max_tokens,
                max_attempts=max_attempts,
                request_timeout_seconds=request_timeout_seconds,
                request_total_timeout_seconds=request_total_timeout_seconds,
                temperature=temperature,
            )
            self.last_response = response
            try:
                if _response_truncated(response):
                    raise ValueError(f"LLM output truncated at max_tokens={max_tokens}")
                return parse_json_object(response.content)
            except ValueError as final_exc:
                if not response.content.strip() and not _response_truncated(response):
                    raise LLMCallError("LLM returned an empty response body") from final_exc
                raise ValueError(
                    f"{final_exc}; response content preview: "
                    f"{response.content[:300]!r}"
                ) from final_exc

    def complete_text(
        self,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int | None = None,
    ) -> str:
        self.last_response = None
        self._local.attempts = []
        self._local.expect_json = False
        self._local.call_deadline = time.monotonic() + self.config.request_total_timeout_seconds
        try:
            response = self._complete(prompt, system=system, json_mode=False, max_tokens=max_tokens)
        except Exception as exc:
            self._attach_metrics(exc)
            raise
        self.last_response = response
        self._attach_metrics()
        return response.content

    def _complete(
        self,
        prompt: str,
        *,
        system: str,
        json_mode: bool,
        schema_hint: str = "",
        max_tokens: int | None = None,
        max_attempts: int | None = None,
        request_timeout_seconds: float | None = None,
        request_total_timeout_seconds: float | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        english_contract = (
            "Write all generated explanations, summaries, labels, and report prose in English, "
            "even when input materials use another language. Preserve required JSON keys, enum "
            "values, identifiers, code, filenames, mathematical notation, and verbatim evidence "
            "quotations exactly. Do not translate a quotation and present it as verbatim evidence."
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": (system + "\n\n" + english_contract).strip()}
        ]
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": self.config.stream,
            "temperature": (
                self.config.temperature if temperature is None else temperature
            ),
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.config.stream:
            if self.config.stream_include_usage:
                payload["stream_options"] = {"include_usage": True}
        for extra_key, extra_value in (self.config.extra_request_body or {}).items():
            # setdefault keeps the client's own controls authoritative; extra
            # fields only add vendor-specific options such as thinking switches.
            payload.setdefault(extra_key, extra_value)

        last_error: Exception | None = None
        attempts = self._attempts_for(payload)
        if max_attempts is not None:
            attempts = min(attempts, max(1, max_attempts))
        if not self.config.stream and attempts > 1:
            return self._complete_racing(
                payload, json_mode=json_mode, attempts=attempts,
                hedge_after=float(request_timeout_seconds or self.config.timeout_seconds),
                total_timeout=float(request_total_timeout_seconds or self.config.request_total_timeout_seconds),
            )
        for attempt in range(attempts):
            deadline = getattr(self._local, "call_deadline", None)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LLMCallError("LLM logical request total deadline exceeded across retries")
                request_total_timeout_seconds = min(float(request_total_timeout_seconds or self.config.request_total_timeout_seconds), remaining)
                if request_timeout_seconds is not None:
                    request_timeout_seconds = min(float(request_timeout_seconds), remaining)
            started = time.perf_counter()
            self._local.request_dispatched = None
            try:
                with _HTTP_SLOTS:
                    if request_timeout_seconds is None and (
                        request_total_timeout_seconds is None
                    ):
                        response = self._request(payload)
                    else:
                        response = self._request(
                            payload, timeout_seconds=request_timeout_seconds,
                            total_timeout_seconds=request_total_timeout_seconds,
                        )
                # Record the response before parsing: a JSON parse failure must
                # not lose the token counts the caller needs to settle budgets.
                self.last_response = response
                self._record_attempt(started=started, json_mode=json_mode, response=response)
                return response
            except LLMIncompleteStreamError as exc:
                # Some output may already have been billed. Let the stage
                # recover with smaller context instead of restarting this call.
                self._record_attempt(started=started, json_mode=json_mode, error=exc)
                raise
            except LLMPayloadError as exc:
                # Keep the payload subtype: the service layer needs it to tell
                # a deterministic rejection (never retryable, safe to record
                # as a negative cache entry) from a transient transport error.
                self._record_attempt(started=started, json_mode=json_mode, error=exc)
                error = LLMPayloadError(
                    f"LLM rejected the request payload, splitting input is required: {exc}"
                )
                error.status_code = getattr(exc, "status_code", None)
                raise error from exc
            except (LLMCallError, urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                last_error = exc
                self._record_attempt(started=started, json_mode=json_mode, error=exc)
                if attempt >= attempts - 1:
                    break
                delay = self._retry_delay(exc, attempt)
                if deadline is not None and delay >= deadline - time.monotonic():
                    break
                time.sleep(delay)
            except (ValueError, TypeError) as exc:
                self._record_attempt(started=started, json_mode=json_mode, error=exc)
                raise
        error = LLMCallError(f"LLM request failed after {attempts} attempt(s): {last_error}")
        error.status_code = getattr(last_error, "status_code", None)
        raise error from last_error

    def _complete_racing(self, payload, *, json_mode, attempts, hedge_after, total_timeout):
        deadline = min(getattr(self._local, "call_deadline", float("inf")),
                       time.monotonic() + total_timeout)
        expect_json = getattr(self._local, "expect_json", json_mode)
        extra_reservations = []

        def admit(attempt):
            budget = self.config.run_budget
            if budget is None or attempt.index == 1:
                return
            from fidelity_eva.llm.service import estimate_llm_input_tokens
            estimate = estimate_llm_input_tokens("\n".join(row["content"] for row in payload["messages"]))
            output = int(payload.get("max_tokens") or 4_000)
            if not budget.reserve(estimate, output):
                raise LLMBudgetError("No token budget available for another racing attempt", reason_code="token_budget_exhausted")
            extra_reservations.append((budget, estimate, output))

        def operation(attempt, remaining):
            self._local.attempts = []
            self._local.request_dispatched = None
            self._local.cancellation = attempt.cancellation
            self.last_response = None
            response = None
            started = time.perf_counter()
            try:
                response = self._request(payload, timeout_seconds=remaining, total_timeout_seconds=remaining)
                self.last_response = response
                if _response_truncated(response):
                    raise LLMPayloadError("LLM output truncated before the response completed")
                if expect_json:
                    parse_json_object(response.content)
                attempt.response = response
                self._record_attempt(started=started, json_mode=json_mode, response=response)
            except Exception as exc:
                if response is not None:
                    exc.response = response
                attempt.error = exc
                self._record_attempt(started=started, json_mode=json_mode, response=response, error=exc)
            finally:
                attempt.records = deepcopy(self._local.attempts)
                self._local.cancellation = None

        try:
            winner, error, dispatched = race_requests(
                operation, attempts=attempts, hedge_after=hedge_after, deadline=deadline,
                fatal_error=lambda exc: isinstance(exc, LLMPayloadError), retry_delay=self._retry_delay,
                admit=admit,
            )
        finally:
            # The service settles cumulative observed usage after this method returns.
            for budget, estimate, output in extra_reservations:
                budget.release(estimate, output)
        records = getattr(self._local, "attempts", [])
        for attempt in dispatched:
            if not attempt.dispatched.is_set():
                continue
            if attempt.finished.is_set():
                rows = deepcopy(attempt.records)
            else:
                rows = [{"json_mode": json_mode, "execution_status": "cancelled",
                         "error_kind": "race_lost" if winner else "timeout", "status_code": None,
                         "elapsed_seconds": time.monotonic() - attempt.started,
                         "timed_out": not bool(winner), "usage_known": False,
                         "input_tokens": 0, "output_tokens": 0, "output_chars": 0,
                         "request_timeout_seconds": total_timeout}]
            for row in rows:
                if attempt.cancel_reason:
                    row.update(execution_status="cancelled", error_kind=attempt.cancel_reason)
                row.update(attempt_index=len(records) + 1, race_attempt=attempt.index,
                           hedge_after_seconds=hedge_after, soft_timeout=attempt.soft_timeout)
                records.append(row)
        self._local.attempts = records
        if winner is not None:
            self.last_response = winner.response
            return winner.response
        if isinstance(error, ValueError) and getattr(error, "response", None) is not None:
            # Preserve the existing plain-JSON fallback after format failures.
            self.last_response = error.response
            return error.response
        if isinstance(error, LLMPayloadError):
            failure = LLMPayloadError(f"LLM rejected the request payload, splitting input is required: {error}")
            failure.status_code = getattr(error, "status_code", None)
            raise failure from error
        if isinstance(error, LLMBudgetError):
            raise error
        failure = LLMCallError(f"LLM request failed after {len(records)} attempt(s): {error}")
        failure.status_code = getattr(error, "status_code", None)
        raise failure from error

    def _retry_delay(self, exc: Exception, attempt: int) -> float:
        """Backoff that respects a gateway's rate-limit hints.

        A 429/5xx means the endpoint is shedding load: wait exponentially (up
        to 30s) and honour Retry-After when the response carried one, instead
        of re-entering the queue every 4 seconds -- six throttled requests
        doing that is what made the late batches crawl (case6 run17).
        """
        status = getattr(exc, "status_code", None)
        retry_after = getattr(exc, "retry_after_seconds", None)
        if retry_after is not None and retry_after > 0:
            return min(retry_after, 60.0)
        # 429 and 5xx shed load; 520/522/524 are edge timeouts, and this
        # gateway answers a busy channel with 402/403 rather than 503, so all
        # of them are worth waiting out instead of failing the stage outright.
        if status in {402, 403, 429, 500, 502, 503, 504, 520, 522, 524}:
            return min(4.0 * (2 ** attempt), 30.0)
        return min(2.0 ** attempt, 4.0)

    def _attempts_for(self, payload: dict[str, Any]) -> int:
        """Honor configured retries; payload size alone is not a rejection."""
        return max(1, self.config.max_retries + 1)

    def _request(
        self, payload: dict[str, Any], *, timeout_seconds: float | None = None,
        total_timeout_seconds: float | None = None,
    ) -> LLMResponse:
        self._local.request_dispatched = False
        api_key = os.environ.get(self.config.api_key_env, "")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json" if payload.get("stream") else "application/json",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        request = urllib.request.Request(
            self._endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        request._fidelity_cancellation = getattr(self._local, "cancellation", None)
        read_timeout = (
            min(MAX_REQUEST_TIMEOUT_SECONDS, max(1.0, timeout_seconds))
            if timeout_seconds is not None else _request_timeout(
                len(json.dumps(payload, ensure_ascii=False)),
                self.config.timeout_seconds,
            )
        )
        total_timeout = max(0.001, self.config.request_total_timeout_seconds)
        if total_timeout_seconds is not None:
            # A caller may bound the whole call, not just each read: a summary
            # that trickles in for the full 900s default would stall delivery.
            total_timeout = min(total_timeout, max(0.001, total_timeout_seconds))
        deadline = time.monotonic() + total_timeout
        try:
            self._local.request_dispatched = True
            with urlopen(
                request,
                timeout=min(read_timeout, total_timeout),
            ) as response:
                content_type = str(getattr(response, "headers", {}).get("Content-Type", "")).lower()
                if "text/event-stream" in content_type:
                    idle_timeout = min(read_timeout, max(1.0, self.config.stream_idle_timeout_seconds))
                    return self._read_stream(response, idle_timeout, deadline)
                # Some compatible gateways ignore stream=true and return JSON.
                # Keep that response usable without dispatching a second call.
                body = b"".join(self._response_chunks(response, read_timeout, deadline)).decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if _is_payload_error(exc.code, detail):
                error = LLMPayloadError(f"HTTP {exc.code}: {detail}")
                error.status_code = exc.code
                raise error from exc
            error = LLMCallError(f"HTTP {exc.code}: {detail}")
            error.status_code = exc.code
            headers = exc.headers or {}
            try:
                error.retry_after_seconds = float(headers.get("Retry-After", ""))
            except (TypeError, ValueError):
                error.retry_after_seconds = None
            raise error from exc

        try:
            data = json.loads(body)
            content = data["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMCallError("LLM response did not match the chat completion schema") from exc
        if not isinstance(content, str):
            # HTTP 200 with content: null (empty or filtered completion, some
            # gateways) used to be stringified to "None", fail JSON parsing,
            # and be classified as a deterministic failure -- the negative
            # cache then replayed it on every later run of the same input.
            # It is a transport-class anomaly, so it must stay retryable.
            raise LLMCallError(
                "LLM response contained no message content: "
                f"{str(content)[:120]!r}"
            )
        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            model=data.get("model", self.config.model),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            request_timeout_seconds=read_timeout,
            raw=data,
        )

    @staticmethod
    def _response_chunks(response: Any, idle_timeout: float, deadline: float):
        """Read available bytes, never wait for a full chunk to fill."""
        size = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("LLM response total deadline exceeded")
            # urllib HTTPResponse exposes its socket through the buffered file.
            # Bound each blocking receive by both inactivity and remaining time.
            sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
            if sock is not None:
                sock.settimeout(min(idle_timeout, remaining))
            if hasattr(response, "read1"):
                chunk = response.read1(65536)
            else:
                # File-like test responses and non-HTTP handlers may only read().
                chunk = response.read()
            if time.monotonic() >= deadline:
                raise TimeoutError("LLM response total deadline exceeded")
            if not chunk:
                return
            size += len(chunk)
            if size > 32 * 1024 * 1024:
                raise LLMCallError("LLM response exceeded the 32 MiB delivery limit")
            yield chunk
            if not hasattr(response, "read1"):
                return

    def _read_stream(self, response: Any, idle_timeout: float, deadline: float) -> LLMResponse:
        """Assemble SSE deltas; EOF or a parseable JSON prefix is not completion."""
        fragments: list[str] = []
        usage: dict[str, Any] = {}
        model = self.config.model
        finish_reason = None
        done = False
        pending = b""
        event_lines: list[bytes] = []

        def event() -> None:
            nonlocal done, usage, model, finish_reason
            if not event_lines:
                return
            data = b"\n".join(event_lines).decode("utf-8")
            event_lines.clear()
            if data.strip() == "[DONE]":
                done = True
                return
            # Gateways differ in what they send between events: comment lines,
            # keep-alive pings, or SSE fields. Those are not payloads, and a
            # complete answer must not be discarded because of them.
            if not data.strip() or data.lstrip().startswith((":")):
                return
            try:
                value = json.loads(data)
            except json.JSONDecodeError:
                return
            if not isinstance(value, dict):
                return
            if value.get("error"):
                raise LLMCallError(f"LLM stream error: {str(value['error'])[:300]}")
            model = value.get("model") or model
            if isinstance(value.get("usage"), dict):
                usage = value["usage"]
            for choice in value.get("choices") or []:
                if choice.get("index", 0) != 0:
                    continue
                content = (choice.get("delta") or {}).get("content")
                if isinstance(content, str):
                    fragments.append(content)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]

        try:
            for chunk in self._response_chunks(response, idle_timeout, deadline):
                pending += chunk
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    line = line.rstrip(b"\r")
                    if not line:
                        event()
                    elif line.startswith(b"data:"):
                        event_lines.append(line[5:].removeprefix(b" "))
                    if done:
                        break
                if done:
                    break
            # Either end marker is sufficient evidence of a complete answer: the
            # [DONE] sentinel is the OpenAI convention, while some gateways send
            # only a terminal finish_reason and close. Requiring both discarded
            # complete answers from the second kind of gateway.
            if finish_reason is None and not done:
                raise LLMCallError("stream ended without finish_reason and [DONE]")
        except (LLMCallError, OSError, http.client.HTTPException, ValueError, TypeError, AttributeError) as exc:
            self.last_response = LLMResponse(
                content="".join(fragments), model=model,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                request_timeout_seconds=idle_timeout,
                timeout_count=int(isinstance(exc, TimeoutError)),
                raw={"usage": usage, "stream": True},
            )
            error = LLMIncompleteStreamError(
                f"LLM stream interrupted after {sum(map(len, fragments))} content characters: {exc}"
            )
            error.response = self.last_response
            raise error from exc
        return LLMResponse(
            content="".join(fragments), model=model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            request_timeout_seconds=idle_timeout,
            raw={"choices": [{"finish_reason": finish_reason}], "usage": usage, "stream": True},
        )


def build_client(config: LLMConfig) -> LLMClient:
    """Build the appropriate client for a configured run."""
    if not config.is_active:
        return DisabledLLMClient()
    if config.provider == "openai_compat":
        return OpenAICompatClient(config)
    if config.provider == "mock":
        return MockLLMClient()
    raise ValueError(f"Unsupported LLM provider: {config.provider}")
