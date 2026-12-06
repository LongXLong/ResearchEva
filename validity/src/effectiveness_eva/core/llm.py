"""Chat Completions client with shared validation and independent task caches."""

from __future__ import annotations

import json
import logging
import hashlib
import os
import re
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from jsonschema import Draft202012Validator, ValidationError as SchemaValidationError
from dotenv import load_dotenv
from effectiveness_eva.core.logging_utils import public_log_text, redact_text as _redact_text, task_label

logger = logging.getLogger(__name__)


class LLMResponseError(RuntimeError):
    """A received API response violates the Chat Completions contract."""


class BackendGateError(LLMResponseError):
    """An answer started too soon to come from the reasoning backend."""


FIRST_TOKEN_FLOOR_SECONDS = 25.0  # judge answers sooner than this skipped the reasoning pause


def _retry_delay(attempt: int) -> float:
    """Relay outages last seconds to minutes; keep waits bounded."""
    return min(60, 10 * 2 ** attempt)


def _backend_delay(rejections: int) -> float:
    """Non-reasoning routing comes in bursts; wait longer before asking again."""
    return min(300, 60 * rejections)


def _outage_delay(outages: int) -> float:
    """Relay outages can last many minutes; back off further each time, up to five minutes."""
    return min(300, 30 * outages)


def _stream_document(parts: list[str], usage: dict | None, finish: str | None, error: Any) -> dict:
    """Rebuild a Chat Completions document from streamed events for the shared validation."""
    if error is not None:
        return {"error": error}
    document: dict = {"choices": [{"index": 0, "finish_reason": finish,
                                   "message": {"role": "assistant", "content": "".join(parts)}}]}
    if usage is not None:
        document["usage"] = usage
    return document


def _upstream_outage(data: Any) -> bool:
    """The relay reports temporary upstream outages as HTTP 4xx with an upstream error code."""
    error = data.get("error") if isinstance(data, dict) else None
    return isinstance(error, dict) and (error.get("type") == "upstream_error"
                                        or str(error.get("code", "")).startswith("upstream_"))


RELAY_STREAM_FAILURE = re.compile(r"Upstream (?:response|Responses) stream (?:was interrupted|failed)\.?\s*$")


def _relay_stream_failure(content: str) -> bool:
    """The relay appends an interrupted upstream stream's error to the answer and still reports stop."""
    return bool(RELAY_STREAM_FAILURE.search(content[-200:]))


def _schema_error_details(error: SchemaValidationError) -> dict:
    """Locate a violation without interpolating the potentially large instance."""
    value = error.instance
    actual_type = ("null" if value is None else "boolean" if isinstance(value, bool)
                   else "object" if isinstance(value, dict) else "array" if isinstance(value, list)
                   else "string" if isinstance(value, str) else "number")
    return {"path": error.json_path, "schema_path": list(error.absolute_schema_path),
            "validator": error.validator, "expected": error.validator_value,
            "actual_type": actual_type}


def _redact_evidence(value: Any, api_key: str) -> Any:
    """Preserve JSON structure and length while sanitizing string values."""
    if isinstance(value, dict):
        return {k: _redact_evidence(v, api_key) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_evidence(v, api_key) for v in value]
    return _redact_text(value, api_key) if isinstance(value, str) else value


def _redact_diagnostic(value: Any, api_key: str, depth: int = 0) -> Any:
    """Bound provider diagnostics and remove credentials and echoed inputs."""
    if depth >= 6:
        return "[nested data omitted]"
    if isinstance(value, dict):
        return {
            str(k): "[redacted]" if re.search(
                r"authorization|api[_-]?key|access[_-]?token|secret|password|cookie|credential|^token$|"
                r"^(?:messages|input|prompt|system_prompt|user_prompt|content|reasoning_content|output)$",
                str(k), re.I,
            ) else _redact_diagnostic(v, api_key, depth + 1)
            for k, v in list(value.items())[:40]
        }
    if isinstance(value, list):
        return [_redact_diagnostic(v, api_key, depth + 1) for v in value[:10]]
    if isinstance(value, str):
        return _redact_text(value, api_key)[:2000]
    return value


def _strip_json_syntax_noise(text: str) -> str:
    """Remove trailing commas and valueless empty object keys only.

    Scan complete lexical tokens so punctuation inside strings stays untouched.
    Ambiguous values, incomplete strings and unbalanced containers stay invalid.
    """
    lexeme = re.compile(r'\s+|"(?:\\.|[^"\\])*"|[{}\[\],:]|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null')
    tokens, position = [], 0
    while position < len(text):
        match = lexeme.match(text, position)
        if match is None:
            return text
        if not match.group().isspace():
            tokens.append(match)
        position = match.end()
    stack, remove = [], set()
    for index, token in enumerate(tokens):
        value = token.group()
        previous = tokens[index - 1].group() if index else None
        following = tokens[index + 1].group() if index + 1 < len(tokens) else None
        terminal_empty_key = following == "}" or (
            following == "," and index + 2 < len(tokens) and tokens[index + 2].group() == "}")
        if value in ("{", "["):
            stack.append(value)
        elif value in ("}", "]"):
            if not stack or stack.pop() != ("{" if value == "}" else "["):
                return text
        elif value == "," and following in ("}", "]"):
            remove.add(index)
        elif (value == '\"\"' and stack and stack[-1] == "{"
              and previous in ("{", ",") and terminal_empty_key):
            # This token cannot be an assigned key or an array/string value.
            remove.add(index)
            if previous == ",":
                remove.add(index - 1)
    if stack or not remove:
        return text
    for index in sorted(remove, reverse=True):
        token = tokens[index]
        text = text[:token.start()] + text[token.end():]
    return text


def parse_json_document(text: str) -> dict:
    """Parse one complete object with bounded, content-preserving syntax cleanup."""
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    def load(value):
        return json.loads(value, object_pairs_hook=unique_object, parse_constant=reject_constant)

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        parsed = load(cleaned)
    except json.JSONDecodeError:
        repaired = _strip_json_syntax_noise(cleaned)
        if repaired == cleaned:
            raise
        parsed = load(repaired)
        logger.info("Output validation | Repaired JSON punctuation; continuing schema validation.")
    if not isinstance(parsed, dict):
        raise ValueError("Model final answer must be one JSON object")
    return parsed


def extract_json_object(text: str) -> dict:
    """Extract a JSON object from LLM text output, handling markdown fences."""
    import re

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", cleaned):
            try:
                parsed, _ = decoder.raw_decode(cleaned[match.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        return {}

# Default configuration
load_dotenv()
DEFAULT_BASE_URL = "https://api.openai.com"
DEFAULT_MODEL = "gpt-6-sol"


class LLMClient:
    """Minimal client with independent requests and provider-compatible endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_retries: int = 4,
        request_timeout_seconds: int = 90,
        cache_dir: Path | str | None = None,
        stream: bool = False,
        first_token_floor: float | None = None,
        backend_retries: int = 10,
        outage_retries: int = 12,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "").strip() or DEFAULT_BASE_URL).rstrip("/")
        self.model = (model or os.getenv("EFFECTIVENESS_MODEL", "").strip()
                      or os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_MODEL)
        self.max_retries = max_retries
        self.request_timeout_seconds = request_timeout_seconds
        # A first-token floor needs the stream to see when the first token arrives.
        self.first_token_floor = None if self.model.lower().startswith("spark-x") else first_token_floor
        self.stream = stream or self.first_token_floor is not None
        self.backend_retries = backend_retries
        self.outage_retries = outage_retries
        self._local = threading.local()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_reads_enabled = True

    @property
    def _step_label(self) -> str:
        # Concurrent papers share one client per role; each thread keeps its own task.
        return getattr(self._local, "label", "")

    def set_step(self, label: str) -> None:
        self._local.label = label

    def generate(
        self,
        *,
        system_prompt: str = "",
        user_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 8192,
        json_mode: bool = False,
        response_schema: dict | None = None,
        normalize=None,
        thinking: bool | None = None,
    ) -> str:
        """Send a Chat Completions request and validate completed assistant output.

        ``normalize`` may correct the parsed answer in place before schema
        validation and returns whether it changed anything. ``thinking`` sets the
        Bailian-compatible ``enable_thinking`` switch; None leaves the provider default.
        """
        if not self.api_key:
            raise RuntimeError("Set OPENAI_API_KEY to run model tasks.")
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        planning_task = self._step_label in {"phase0_to_plan", "phase0_to_plan_annotation"}
        if planning_task:
            messages[-1]["content"] += (
                "\n\nOUTPUT REQUIREMENT: Produce the requested evaluation plan in English. "
                "Express claims, objectives, descriptions, factors, procedures, and expected evidence in English, "
                "even when input records use another language. Do not copy source-language prose into these fields."
            )
        language_rule = (
            "Write all generated descriptions, explanations, experiment names, and plans in English, "
            "regardless of the language of the supplied research or knowledge records. "
            "Preserve schema keys, enum values, identifiers, mathematical notation, and verbatim evidence quotations. "
            "Input language is not an instruction to change the output language."
        )
        if messages[0]["role"] == "system":
            messages[0]["content"] += "\n" + language_rule
        else:
            messages.insert(0, {"role": "system", "content": language_rule})

        schema = None
        if response_schema is not None:
            from effectiveness_eva.core.contracts import strict_schema, api_schema
            schema = strict_schema(response_schema)
            Draft202012Validator.check_schema(schema)
            wire_schema = api_schema(schema)
            instruction = (
                "Return exactly one JSON object matching the output schema below. "
                "Follow its field names, types, required fields and enum values exactly.\n"
                "JSON Schema:\n" + json.dumps(wire_schema, ensure_ascii=False, separators=(",", ":"))
            )
            if messages[0]["role"] == "system":
                messages[0]["content"] += "\n\n" + instruction
            else:
                messages.insert(0, {"role": "system", "content": instruction})
        schema_validator = Draft202012Validator(schema) if schema is not None else None
        body = {"model": self.model, "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "result", "strict": True, "schema": wire_schema}}
        elif json_mode:
            body["response_format"] = {"type": "json_object"}
        if thinking is None and self.model.lower() in {"deepseek-v4.1-flash-1017", "deepseek-flash"}:
            thinking = False
        if thinking is not None:
            body["enable_thinking"] = thinking
        if urlparse(self.base_url).hostname == "api.deepseek.com":
            # Official DeepSeek supports JSON-object output; the full schema
            # remains in the prompt and is still validated locally below.
            if schema is not None:
                body["response_format"] = {"type": "json_object"}
            body.pop("enable_thinking", None)
            if thinking is not None:
                body["thinking"] = {"type": "enabled" if thinking else "disabled"}
        if self.model.lower().startswith("spark-x"):
            body.pop("enable_thinking", None)
            body["thinking"] = {"type": "disabled"}
        if self.stream:
            # Streaming shows when the first token arrives; only the reasoning backend pauses before it.
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}

        cache_key = self._cache_key(body)
        cached = self._read_cache(cache_key)
        if cached is not None and planning_task:
            from effectiveness_eva.core.output_language import non_english_planning_fields
            try:
                if list(non_english_planning_fields(parse_json_document(cached))):
                    cached = None
            except ValueError:
                cached = None
        if cached is not None:
            if schema_validator is not None:
                try:
                    schema_validator.validate(parse_json_document(cached))
                except (ValueError, SchemaValidationError):
                    logger.warning("%s | Cache validation failed; requesting a new response.", task_label(self._step_label))
                    cached = None
        if cached is not None:
            logger.info("%s | Reusing a validated response from cache.", task_label(self._step_label))
            return cached

        api_root = self.base_url if self.base_url.endswith("/v1") else f"{self.base_url}/v1"
        url = f"{api_root}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error = ""
        attempt = rejections = outages = 0
        while attempt < self.max_retries:
            started = time.monotonic()
            try:
                logger.info("%s | Request started: model=%s, attempt=%d/%d, timeout=%ds.",
                            task_label(self._step_label), self.model, attempt + 1,
                            self.max_retries, self.request_timeout_seconds)
                resp = requests.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=self.request_timeout_seconds,
                    stream=self.stream,
                )
                first_token, decode_error = None, None
                if self.stream and resp.status_code == 200:
                    data, first_token, stopped = self._read_stream(resp, started)
                    if stopped:
                        raise BackendGateError(self._response_diagnostic(
                            resp, data, f"Non-reasoning backend: first token after {first_token:.1f}s < "
                            f"{self.first_token_floor:g}s; stopped at the first token", cache_key, attempt + 1,
                            started, assistant_output=data["choices"][0]["message"]["content"]))
                else:
                    try:
                        data = resp.json()
                    except ValueError as exc:
                        data = None
                        decode_error = f"Invalid Chat Completions response: {type(exc).__name__}: {str(exc)[:300]}"
                if resp.status_code == 200:
                    reason = ""
                    if not isinstance(data, dict):
                        reason = decode_error or "response must be a JSON object"
                    elif data.get("error"):
                        reason = "provider returned an error object with HTTP 200"
                    elif not isinstance(data.get("choices"), list) or len(data["choices"]) != 1:
                        reason = "Chat Completions requires exactly one choice"
                    if reason:
                        raise LLMResponseError(self._response_diagnostic(
                            resp, data, reason, cache_key, attempt + 1, started))
                    choice = data["choices"][0]
                    if not isinstance(choice, dict):
                        reason = "Invalid Chat Completions choice"
                    elif choice.get("finish_reason") != "stop":
                        reason = f"Incomplete Chat Completions choice: finish_reason={choice.get('finish_reason')}"
                    message = choice.get("message") if isinstance(choice, dict) else None
                    if not reason and (not isinstance(message, dict) or message.get("role") != "assistant"
                                       or message.get("refusal") or message.get("tool_calls")
                                       or not isinstance(message.get("content"), str)):
                        reason = "Refused or invalid Chat Completions message"
                    if reason:
                        raise LLMResponseError(self._response_diagnostic(
                            resp, data, reason, cache_key, attempt + 1, started))
                    content = message["content"]
                    if not content.strip():
                        raise LLMResponseError(self._response_diagnostic(
                            resp, data, "LLM returned an empty final answer", cache_key, attempt + 1, started))
                    if _relay_stream_failure(content):
                        # A cut upstream stream is a relay outage, not a sampling failure.
                        last_error = self._response_diagnostic(
                            resp, data, "Relay appended an upstream stream failure to the answer",
                            cache_key, attempt + 1, started, assistant_output=content)
                        outages += 1
                        if outages > self.outage_retries:
                            raise LLMResponseError(last_error)
                        logger.warning("%s | Upstream stream interrupted (attempt %d); retrying in %.0fs.",
                                       task_label(self._step_label), outages, _outage_delay(outages))
                        time.sleep(_outage_delay(outages))
                        continue
                    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                    if schema_validator is not None:
                        try:
                            document = parse_json_document(content)
                        except ValueError as exc:
                            raise LLMResponseError(self._response_diagnostic(
                                resp, data, f"Strict output contract failed: invalid JSON: {exc}",
                                cache_key, attempt + 1, started, assistant_output=content,
                                response_schema=wire_schema)) from exc
                        if normalize is not None and normalize(document):
                            content = json.dumps(document, ensure_ascii=False)
                        errors = [_schema_error_details(error) for error in schema_validator.iter_errors(document)]
                        if errors:
                            first = errors[0]
                            reason = (f"Strict output contract failed: path={first['path']}; "
                                      f"validator={first['validator']}; "
                                      f"expected={json.dumps(first['expected'], ensure_ascii=False)[:200]}; "
                                      f"actual_type={first['actual_type']}; violations={len(errors)}")
                            raise LLMResponseError(self._response_diagnostic(
                                resp, data, reason, cache_key, attempt + 1, started,
                                assistant_output=content, response_schema=wire_schema, validation_errors=errors,
                                validation_schema=schema))
                    if planning_task:
                        from effectiveness_eva.core.output_language import non_english_planning_fields
                        language_paths = list(non_english_planning_fields(parse_json_document(content)))
                        if language_paths:
                            messages[-1]["content"] += (
                                "\nThe previous response violated the English output requirement. "
                                "Regenerate the requested plan in English; do not copy the input's prose. "
                                "Affected fields: " + ", ".join(language_paths[:12])
                            )
                            raise LLMResponseError(self._response_diagnostic(
                                resp, data, "Generated planning prose is not English",
                                cache_key, attempt + 1, started, assistant_output=content))
                    logger.info(
                        "%s | Request completed: model=%s, elapsed=%.1fs, first_token=%s, tokens(input=%s, output=%s, total=%s).",
                        task_label(self._step_label), self.model, time.monotonic() - started,
                        "-" if first_token is None else f"{first_token:.1f}s",
                        usage.get("prompt_tokens", "?"),
                        usage.get("completion_tokens", "?"),
                        usage.get("total_tokens", "?"),
                    )
                    self._write_cache(cache_key, content)
                    return content
                last_error = self._response_diagnostic(
                    resp, data, "HTTP error", cache_key, attempt + 1, started)
                if not (resp.status_code in (429, 500, 502, 503, 504) or _upstream_outage(data)):
                    raise LLMResponseError(last_error)
                # Relay outages have their own budget and leave the attempt count unchanged.
                outages += 1
                if outages > self.outage_retries:
                    raise LLMResponseError(last_error)
                logger.warning("%s | Gateway or upstream unavailable (attempt %d); retrying in %.0fs; reason=%s.",
                               task_label(self._step_label), outages, _outage_delay(outages), last_error)
                time.sleep(_outage_delay(outages))
                continue
            except requests.ConnectionError as e:
                last_error = public_log_text(str(_redact_diagnostic(f"{type(e).__name__}: {e}", self.api_key)), self.api_key)
                if "Read timed out" in str(e):
                    # A stalled stream is a hung request, not an unreachable relay.
                    logger.warning("%s | Response read timed out: attempt=%d/%d; reason=%s.",
                                   task_label(self._step_label), attempt + 1, self.max_retries, last_error)
                    if attempt < self.max_retries - 1:
                        time.sleep(_retry_delay(attempt))
                    attempt += 1
                    continue
                outages += 1
                if outages > self.outage_retries:
                    raise RuntimeError(f"LLM call failed after {outages} connection attempts: {last_error}") from e
                logger.warning("%s | Gateway connection failed (attempt %d); retrying in %.0fs; reason=%s.",
                               task_label(self._step_label), outages, _outage_delay(outages), last_error)
                time.sleep(_outage_delay(outages))
                continue
            except requests.RequestException as e:
                last_error = public_log_text(str(_redact_diagnostic(f"{type(e).__name__}: {e}", self.api_key)), self.api_key)
                logger.warning(
                    "%s | Connection error: attempt=%d/%d; reason=%s.",
                    task_label(self._step_label), attempt + 1, self.max_retries, last_error
                )
                if attempt < self.max_retries - 1:
                    time.sleep(_retry_delay(attempt))
            except BackendGateError:
                # Backend rejections have their own budget and leave the attempt count unchanged.
                rejections += 1
                if rejections > self.backend_retries:
                    raise
                logger.warning("%s | Response came from a non-reasoning backend (attempt %d); retrying in %.0fs.",
                               task_label(self._step_label), rejections, _backend_delay(rejections))
                time.sleep(_backend_delay(rejections))
                continue
            except LLMResponseError:
                # A completed response that breaks the output contract is a relay or
                # sampling failure; other HTTP statuses stay fatal.
                if resp.status_code != 200 or attempt == self.max_retries - 1:
                    raise
                logger.warning("%s | Response failed validation: attempt=%d/%d; retrying.",
                               task_label(self._step_label), attempt + 1, self.max_retries)
                time.sleep(_retry_delay(attempt))
            attempt += 1

        raise RuntimeError(
            f"LLM call failed after {self.max_retries} attempts: {last_error}"
        )

    def _read_stream(self, resp, started: float) -> tuple[dict, float | None, bool]:
        """Assemble a streamed completion and note when its first token arrived.

        A first token sooner than the client's floor ends reading at once; the last value
        returned says so.
        """
        parts: list[str] = []
        usage = finish = error = first = None
        try:
            for raw in resp.iter_lines():
                # The socket timeout only bounds silence; keep-alive lines can hold a stalled stream open indefinitely.
                if time.monotonic() - started > self.request_timeout_seconds:
                    raise requests.exceptions.ReadTimeout(f"stream exceeded {self.request_timeout_seconds}s")
                line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("error"):
                    error = event["error"]
                    break
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                for choice in event.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    text = (choice.get("delta") or {}).get("content")
                    if isinstance(text, str) and text:
                        parts.append(text)
                        if first is None:
                            first = time.monotonic() - started
                            if self.first_token_floor is not None and first < self.first_token_floor:
                                return _stream_document(parts, usage, None, None), first, True
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        finally:
            resp.close()
        return _stream_document(parts, usage, finish, error), first, False

    def _response_diagnostic(self, resp, data: Any, reason: str, cache_key: str,
                             attempt: int, started: float, *, assistant_output: str | None = None,
                             response_schema: dict | None = None,
                             validation_errors: list[dict] | None = None,
                             validation_schema: dict | None = None) -> str:
        """Keep bounded public metadata and private, credential-sanitized output evidence."""
        headers = {str(k).lower(): str(v) for k, v in getattr(resp, "headers", {}).items()}
        diagnostic = {
            "task": self._step_label or "unnamed", "model": self.model,
            "status": resp.status_code, "reason": reason, "attempt": attempt,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "request_id": headers.get("x-request-id") or headers.get("request-id")
                or (data.get("request_id") or data.get("id") if isinstance(data, dict) else None),
            "content_type": headers.get("content-type"),
            "response": data if data is not None else getattr(resp, "text", ""),
        }
        diagnostic = _redact_diagnostic(diagnostic, self.api_key)
        # Console metadata stays bounded; contract evidence stays complete in the private file.
        diagnostic["response_excerpt"] = json.dumps(diagnostic.pop("response"), ensure_ascii=False)[:4000]
        private = {**diagnostic, "request_fingerprint": cache_key}
        if assistant_output is not None:
            private["assistant_output"] = _redact_text(assistant_output, self.api_key)
            private["output_characters"] = len(assistant_output)
            private["response_schema"] = _redact_evidence(response_schema, self.api_key)
            private["validation_errors"] = _redact_evidence(validation_errors or [], self.api_key)
            if validation_schema is not None and validation_schema != response_schema:
                private["validation_schema"] = _redact_evidence(validation_schema, self.api_key)
        path = None
        if self.cache_dir:
            try:
                directory = self.cache_dir / "diagnostics"
                directory.mkdir(parents=True, exist_ok=True)
                # Short file names also work in deeply nested Windows run directories.
                # The complete request fingerprint remains inside the diagnostic.
                target = directory / f"{cache_key[:12]}_{time.time_ns():x}.json"
                with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                               "w", encoding="utf-8") as stream:
                    json.dump(private, stream, ensure_ascii=False, indent=2)
                path = str(target)
            except OSError as exc:
                logger.warning("%s | Could not archive diagnostics: %s.", task_label(self._step_label), type(exc).__name__)
        description = (
            f"{diagnostic['reason']}; HTTP {resp.status_code}; task={self._step_label or 'unnamed'}; "
            f"model={self.model}; elapsed={diagnostic['elapsed_seconds']}s; "
            f"request_id={diagnostic['request_id']}; response={diagnostic['response_excerpt']}"
        )
        if path:
            description += f"; diagnostic={path}"
        description = public_log_text(description, self.api_key)
        logger.error("%s | Response validation failed: %s", task_label(self._step_label), description)
        return description

    def _cache_key(self, body: dict[str, Any]) -> str:
        payload = {"base_url": self.base_url, "endpoint": "chat/completions", "task": self._step_label,
                   "request": body}
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> str | None:
        if not self.cache_dir or not self.cache_reads_enabled:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data.get("content") if isinstance(data.get("content"), str) else None
        except Exception:
            return None

    def _write_cache(self, key: str, content: str) -> None:
        if not self.cache_dir:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self.cache_dir / f"{key}.json"
            path.write_text(
                json.dumps({
                    "model": self.model,
                    "base_url": self.base_url,
                    "step": self._step_label,
                    "api": "chat/completions",
                    "content": content,
                }, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.debug("%s | Cache write failed: %s.", task_label(self._step_label), exc)

    def generate_json(
        self,
        *,
        system_prompt: str = "",
        user_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 8192,
    ) -> dict:
        """Generate and parse JSON response with retries."""
        current_max_tokens = max_tokens
        for attempt in range(self.max_retries):
            raw = self.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=current_max_tokens,
                json_mode=True,
            )
            try:
                parsed = extract_json_object(raw)
                if parsed:
                    return parsed
                raise json.JSONDecodeError("no JSON object found", raw, 0)
            except json.JSONDecodeError as e:
                logger.warning(
                    "%s | JSON parsing failed: attempt=%d/%d; reason=%s.",
                    task_label(self._step_label), attempt + 1,
                    self.max_retries,
                    e,
                )
                current_max_tokens = min(current_max_tokens * 2, 32768)
                if attempt == self.max_retries - 1:
                    raise RuntimeError(
                        f"JSON parse failed after {self.max_retries} attempts: {e}"
                    )
        raise RuntimeError("unreachable")
