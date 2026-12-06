"""Loopback-only management listener for stored model credentials.

Why a second listener: the workbench has no accounts and may be reached over
LAN or a tunnel (Vite is bound to 0.0.0.0 and forwards ``/api``).  A request
forwarded by that proxy arrives from 127.0.0.1, so “loopback peer” alone
cannot tell a local operator from a remote visitor.  This listener is bound to
127.0.0.1 and is *not* proxied: a browser on another host resolves
``127.0.0.1`` to itself, so management calls from that browser can never reach
the real server.  Local operators get it automatically.

Loopback is still not enough: any web page open in the operator's browser can
send requests to ``127.0.0.1``.  This listener therefore

1. accepts only the trusted workbench origins (``RESEARCH_EVA_ADMIN_ORIGINS``,
   default local dev ports), so a page from another site gets 403 even with a
   preflight;
2. requires a management token (kept in ``<DATA>/admin.token``, 0600) for every
   write, delivered to the trusted page by ``GET …/token``; a foreign page can
   neither read that response (no CORS grant) nor guess the token;
3. validates the ``Host`` header, so a DNS-rebinding domain that resolves to
   127.0.0.1 is refused.

The listener carries no credential read-back: responses contain names,
sanitized addresses, the key-set flag and model names only.
"""
from __future__ import annotations

import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import credentials, literature

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_PAGE_ORIGINS = (
    "http://127.0.0.1:5174", "http://localhost:5174",
    "http://127.0.0.1:5175", "http://localhost:5175",
    "http://127.0.0.1:5173", "http://localhost:5173",
    "http://127.0.0.1:4173", "http://localhost:4173",
)
TOKEN_HEADER = "X-Research-Eva-Admin-Token"


def trusted_origins() -> set[str]:
    raw = os.environ.get("RESEARCH_EVA_ADMIN_ORIGINS", "")
    if raw.strip():
        return {item.strip().rstrip("/") for item in raw.split(",") if item.strip()}
    result = set(DEFAULT_PAGE_ORIGINS)
    port = os.environ.get("RESEARCH_EVA_ADMIN_PORT", "8011") or ""
    if port.isdigit() and int(port) > 0:
        result.update({f"http://127.0.0.1:{port}", f"http://localhost:{port}"})
    # The workbench page itself may run on a custom port: RESEARCH_EVA_FRONTEND_PORT
    # is the same variable the docs/scripts use for Vite, and the backend picks it
    # up from the process environment or integration/local.env.  Trust that origin
    # so a custom-port page can still reach the loopback management API.
    frontend_port = os.environ.get("RESEARCH_EVA_FRONTEND_PORT", "") or ""
    if frontend_port.isdigit() and int(frontend_port) > 0:
        result.update({f"http://127.0.0.1:{frontend_port}", f"http://localhost:{frontend_port}"})
    return result


def _token_path() -> "os.PathLike[str]":
    from . import storage as s
    path = s.DATA / "admin.token"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(secrets.token_urlsafe(32), encoding="utf-8")
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return path


_token_cache: dict = {"path": "", "value": ""}


def admin_token() -> str:
    path = str(_token_path())
    if _token_cache["path"] != path:
        with open(path, encoding="utf-8") as handle:
            _token_cache.update(path=path, value=handle.read().strip())
    return _token_cache["value"]


@asynccontextmanager
async def lifespan(app):
    credentials.ensure()
    admin_token()
    yield


app = FastAPI(title="ResearchEva model settings", docs_url=None, redoc_url=None, lifespan=lifespan)
# Only the trusted workbench pages may read management responses.  The listener
# itself is unreachable from other hosts, but a local browser could still open
# a foreign page, which is exactly what this allowlist blocks.
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(trusted_origins()),
    allow_methods=["GET", "POST", "PATCH", "PUT", "OPTIONS"],
    allow_headers=["Content-Type", TOKEN_HEADER],
    allow_credentials=False,
)

TEST_TIMEOUT = 20.0
TEST_PROMPT = [{"role": "user", "content": "Reply with the single word: ok"}]


@app.put('/api/admin/literature-settings')
def save_literature(request: Request, body: dict):
    _guard(request, write=True)
    return literature.save(body)


@app.post('/api/admin/literature-settings/check')
def check_literature(request: Request):
    _guard(request, write=True)
    return literature.check_and_save()


@app.exception_handler(ValueError)
async def invalid(request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _peer_is_local(request: Request) -> bool:
    host = (request.client.host if request.client else "") or ""
    # "testclient" only appears through the in-process ASGI test transport.
    return host in LOOPBACK_HOSTS | {"testclient"}


def _guard(request: Request, *, write: bool = False) -> None:
    """Reject foreign web origins and unauthenticated management writes."""
    if not _peer_is_local(request):
        raise HTTPException(status_code=403, detail="Model settings are accessible only through the local administration endpoint")
    host = (request.headers.get("host") or "").strip()
    hostname = host.rsplit(":", 1)[0] if host and not host.endswith("]") else host
    allowed_hosts = LOOPBACK_HOSTS | ({"testserver"} if (request.client.host if request.client else "") == "testclient" else set())
    if host and hostname.strip("[]").lower() not in allowed_hosts:
        raise HTTPException(status_code=403, detail="Model settings require a local hostname")
    origin = (request.headers.get("origin") or "").strip().rstrip("/")
    if origin and origin not in trusted_origins():
        raise HTTPException(status_code=403, detail="Administration rejected this page origin; open model settings from the local workbench")
    if (request.headers.get("sec-fetch-site") or "") == "cross-site" and not origin:
        raise HTTPException(status_code=403, detail="Administration rejects cross-site requests")
    if write:
        supplied = (request.headers.get(TOKEN_HEADER) or "").strip()
        expected = admin_token()
        if not supplied or not expected or not secrets.compare_digest(supplied, expected):
            raise HTTPException(status_code=403, detail="An administration token is required; reload local model settings")


@app.get("/api/admin/model-settings/token")
def issue_token(request: Request):
    """Hand the (already origin-checked) page its write token."""
    _guard(request)
    return {"token": admin_token()}


@app.get("/api/admin/model-settings/health")
def health(request: Request):
    _guard(request)
    return {"ok": True, "scope": "loopback_only", "port": running_port(), "token_required": True}


@app.post("/api/admin/model-settings/credentials")
def create_credential(request: Request, body: dict):
    _guard(request, write=True)
    item = credentials.create(body or {})
    return {"created": True, "credential": credentials.lookup_public(item["id"])}


@app.patch("/api/admin/model-settings/credentials/{cid}")
def update_credential(request: Request, cid: str, body: dict):
    _guard(request, write=True)
    item = credentials.update(cid, body or {})
    return {"updated": True, "credential": credentials.lookup_public(item["id"])}


@app.post("/api/admin/model-settings/credentials/{cid}/test")
def test_credential(request: Request, cid: str, body: dict):
    """Explicit user-triggered connectivity test for address + key + model."""
    _guard(request, write=True)
    item = credentials.by_id(cid)
    if not item:
        raise ValueError("Credential not found")
    if not item["active"]:
        raise ValueError(f"Credential '{item['name']}' is disabled and cannot be tested")
    model = str((body or {}).get("model") or "").strip()
    if not model:
        raise ValueError("Enter a model name to test")
    key = credentials.secret_of(cid)
    if not key:
        raise ValueError(f"Credential '{item['name']}' has no available key")
    # A new attempt invalidates any earlier verdict for another model.
    credentials.clear_verified(cid)
    result = probe(item["raw_base_url"], key, model)
    result["credential_id"] = cid
    result["credential_name"] = item["name"]
    result["model"] = model
    if result.get("ok"):
        credentials.remember_model(cid, model)
        credentials.mark_verified(cid, model)
    return result


@app.put("/api/admin/model-settings/defaults")
def save_defaults(request: Request, body: dict):
    _guard(request, write=True)
    return {"defaults": credentials.save_defaults(body or {})}


# Isolated checks may shorten RESEARCH_EVA_CATALOG_TIMEOUT; default: 15 seconds.
CATALOG_TIMEOUT = float(os.environ.get("RESEARCH_EVA_CATALOG_TIMEOUT", "15") or 15)
# Fetch the catalog with the saved endpoint and key by appending /models to the normalized root.
# If the root lacks /v1, also try /v1/models, matching the connection test's candidate endpoints.
def _catalog_candidates(base_url: str) -> list[str]:
    base = base_url.rstrip("/")
    paths = [base + "/models"]
    if not base.endswith("/v1"):
        paths.append(base + "/v1/models")
    return paths


def _catalog_models(response: httpx.Response) -> tuple[list[str], str]:
    """Return ``(model_ids, error)`` from a 2xx response body."""
    content_type = (response.headers.get("content-type") or "").split(";")[0].strip()
    try:
        payload = response.json()
    except ValueError:
        return [], f"Response is not JSON ({content_type or 'unknown type'}); not a valid model catalog"
    if not isinstance(payload, dict):
        return [], "Response JSON is not an object; not a valid model catalog"
    data = payload.get("data")
    if not isinstance(data, list):
        # Some gateways return the list at the top level or in models; accept both for compatibility.
        data = payload.get("models") if isinstance(payload.get("models"), list) else None
        if data is None and isinstance(payload.get("object"), str) and payload.get("object") != "list":
            return [], "Response has no data model array; not a valid model catalog"
        if data is None:
            return [], "Response has no data model array; not a valid model catalog"
    result: list[str] = []
    for entry in data:
        model = entry.get("id") if isinstance(entry, dict) else entry
        text = str(model or "").strip()
        if text and text not in result:
            result.append(text)
    return result, ""


@app.post("/api/admin/model-settings/credentials/{cid}/models/refresh")
def refresh_models(request: Request, cid: str):
    """Fetch the remote model catalog with this connection's saved address + key."""
    _guard(request, write=True)
    item = credentials.by_id(cid)
    if not item:
        raise ValueError("Credential not found")
    base_url = item["raw_base_url"]
    key_gen = int(item["key_gen"] or 0)
    key = credentials.secret_of(cid)
    if not key:
        raise ValueError(f"Connection '{item['name']}' has no available key; configure an API key first")
    started = time.monotonic()
    last_error = ""
    status = 0
    for url in _catalog_candidates(base_url):
        try:
            response = httpx.get(
                url,
                headers={"Authorization": f"Bearer {key}"},
                timeout=CATALOG_TIMEOUT,
                trust_env=False,
                follow_redirects=False,
            )
        except httpx.TimeoutException:
            last_error = (f"Request timed out: model catalog did not respond within {CATALOG_TIMEOUT:.0f}s. "
                          "Check endpoint reachability and retry")
            credentials.mark_catalog_failed(cid, last_error, base_url, key_gen)
            return {"ok": False, "status": 0, "endpoint": urlsplit(url).path, "detail": last_error}
        except httpx.HTTPError as exc:
            last_error = _redact(f"{exc.__class__.__name__}: {exc}", key)
            continue
        status = response.status_code
        elapsed = int((time.monotonic() - started) * 1000)
        if 200 <= response.status_code < 300:
            models, error = _catalog_models(response)
            if error:
                credentials.mark_catalog_failed(cid, f"HTTP {status}，{error}", base_url, key_gen)
                return {"ok": False, "status": status, "endpoint": urlsplit(url).path,
                        "detail": f"HTTP {status}，{error}"}
            # A late response must not republish an older catalog onto a newer
            # address/key: commit_catalog refuses when the config changed mid-fetch.
            committed = credentials.commit_catalog(cid, models, base_url, key_gen)
            if not committed:
                return {"ok": False, "stale_response": True, "status": status,
                        "endpoint": urlsplit(url).path,
                        "detail": "Connection settings changed during retrieval; result discarded. Fetch again"}
            return {
                "ok": True,
                "status": status,
                "latency_ms": elapsed,
                "endpoint": urlsplit(url).path,
                "count": len(models),
                "models": models,
                "detail": (f"Found {len(models)} models" if models
                           else "The service returned an empty model list (0 models). You can add an exact model ID manually"),
            }
        if response.status_code == 401:
            last_error = "Authentication failed (HTTP 401): API key may be invalid or expired"
        elif response.status_code == 403:
            last_error = "Access denied (HTTP 403): this key may lack model-list permissions"
        elif response.status_code == 404:
            last_error = ("Model catalog unavailable (HTTP 404): the service may not expose /models. "
                          "Add the exact model ID manually and use Test selected model")
            continue
        else:
            try:
                payload = response.json()
                message = str(payload.get("error", {}).get("message") or payload.get("message") or "")
            except (ValueError, AttributeError):
                message = response.text[:200]
            last_error = _redact(f"HTTP {response.status_code}: {message}", key)
        break
    if not last_error:
        last_error = "All candidate endpoints returned 404; no /models catalog is available. Add an exact model ID manually"
    credentials.mark_catalog_failed(cid, last_error, base_url, key_gen)
    return {"ok": False, "status": status, "detail": last_error}


@app.post("/api/admin/model-settings/credentials/{cid}/models")
def add_model(request: Request, cid: str, body: dict):
    """Record a hand-typed model ID under this connection."""
    _guard(request, write=True)
    models = credentials.add_manual_model(cid, str((body or {}).get("model") or ""))
    return {"added": True, "models": models}


def _endpoint_candidates(base_url: str) -> list[str]:
    base = base_url.rstrip("/")
    paths = [base + "/chat/completions"]
    if not base.endswith("/v1"):
        paths.append(base + "/v1/chat/completions")
    return paths


def _redact(text: str, key: str) -> str:
    if key and key in text:
        text = text.replace(key, "[redacted]")
    return text[:600]


def _model_reply(response: httpx.Response) -> tuple[str, str]:
    """Return ``(detail, error)`` for a successful-status payload.

    A 2xx alone proves nothing: proxies answer 204, gateways answer an empty
    body, and some services answer a JSON envelope without a completion.  Only
    a parsed chat completion with a usable message counts as success.  Reasoning
    models may spend a small ``max_tokens`` budget entirely on their thinking
    field (``reasoning_content``) with an empty ``content`` — that is still a
    genuine model reply and must not be judged a failure.
    """
    if not response.content:
        return "", f"HTTP {response.status_code} with an empty body; cannot confirm model acceptance"
    content_type = (response.headers.get("content-type") or "").split(";")[0].strip()
    try:
        payload = response.json()
    except ValueError:
        return "", f"Response is not JSON ({content_type or 'unknown type'}); cannot confirm a model reply"
    if not isinstance(payload, dict):
        return "", "Response JSON is not an object; cannot confirm a model reply"
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", "Response has no choices; cannot confirm a model reply"
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else None
    if message is not None:
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return "The model returned a valid reply", ""
        if message.get("tool_calls"):
            return "The model returned a tool call, accepted as a valid reply", ""
        if isinstance(message.get("reasoning_content"), str) and message["reasoning_content"].strip():
            return "The model returned reasoning content, accepted as a valid reply", ""
    delta = first.get("delta") if isinstance(first.get("delta"), dict) else None
    if delta and isinstance(delta.get("content"), str) and delta["content"].strip():
        return "The model returned a streaming delta, accepted as a valid reply", ""
    if delta and isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"].strip():
        return "The model returned streaming reasoning content, accepted as a valid reply", ""
    if isinstance(first.get("text"), str) and first["text"].strip():
        return "The model returned a text completion, accepted as a valid reply", ""
    return "", "Response includes choices but no recognizable reply content"


def probe(base_url: str, api_key: str, model: str) -> dict:
    """Send one minimal chat request and report only non-sensitive facts."""
    started = time.monotonic()
    last_error = ""
    status = 0
    payload = {"model": model, "messages": TEST_PROMPT, "max_tokens": 8, "stream": False}
    if model.lower().startswith("spark-x"):
        payload["thinking"] = {"type": "disabled"}
    for url in _endpoint_candidates(base_url):
        try:
            response = httpx.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=TEST_TIMEOUT,
                trust_env=False,
                follow_redirects=False,
            )
        except httpx.HTTPError as exc:
            last_error = _redact(f"{exc.__class__.__name__}: {exc}", api_key)
            continue
        status = response.status_code
        elapsed = int((time.monotonic() - started) * 1000)
        if 300 <= response.status_code < 400:
            location = (response.headers.get("location") or "")[:120]
            last_error = _redact(f"HTTP {response.status_code} redirected to {location or 'an unknown address'}; "
                                 "enter the final API root endpoint", api_key)
            return {
                "ok": False,
                "status": status,
                "latency_ms": elapsed,
                "endpoint": urlsplit(url).path,
                "detail": last_error,
            }
        if 200 <= response.status_code < 300:
            detail, error = _model_reply(response)
            if error:
                return {
                    "ok": False,
                    "status": status,
                    "latency_ms": elapsed,
                    "endpoint": urlsplit(url).path,
                    "detail": f"HTTP {status}, but {error}",
                }
            try:
                echoed = str(response.json().get("model") or "")
            except (ValueError, AttributeError):
                echoed = ""
            return {
                "ok": True,
                "status": status,
                "latency_ms": elapsed,
                "endpoint": urlsplit(url).path,
                "service_model": echoed,
                "detail": f"Endpoint returned success and {detail}. Only the endpoint/key/model combination was checked; no assessment artifact was created.",
            }
        if response.status_code == 404:
            continue
        try:
            payload = response.json()
            message = str(payload.get("error", {}).get("message") or payload.get("message") or "")
        except (ValueError, AttributeError):
            message = response.text[:200]
        last_error = _redact(f"HTTP {response.status_code}: {message}", api_key)
        return {
            "ok": False,
            "status": status,
            "latency_ms": elapsed,
            "endpoint": urlsplit(url).path,
            "detail": last_error,
        }
    return {
        "ok": False,
        "status": status,
        "latency_ms": int((time.monotonic() - started) * 1000),
        "detail": last_error or "All candidate endpoints returned 404; check the API root path",
    }


_state: dict = {"server": None, "thread": None, "port": 0}


def running_port() -> int:
    server = _state.get("server")
    return int(_state["port"]) if server is not None and getattr(server, "started", False) else 0


def _port_free(port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def start() -> int:
    """Start the listener once per process. Returns 0 when it is unavailable."""
    if running_port():
        return int(_state["port"])
    port = int(os.environ.get("RESEARCH_EVA_ADMIN_PORT", "8011") or 0)
    if port <= 0 or not _port_free(port):
        return 0
    try:
        from . import storage as s
        s.init()
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, name="research-eva-model-settings", daemon=True)
        thread.start()
    except Exception:
        return 0
    for _ in range(100):
        if getattr(server, "started", False):
            _state.update(server=server, thread=thread, port=port)
            return port
        if not thread.is_alive():
            break
        time.sleep(0.02)
    server.should_exit = True
    return 0


def stop() -> None:
    server = _state.get("server")
    if server is not None:
        server.should_exit = True
    _state.update(server=None, thread=None, port=0)


def self_check() -> dict:
    port = running_port()
    if not port:
        return {"ok": False, "detail": "Administration endpoint is not running"}
    try:
        response = httpx.get(f"http://127.0.0.1:{port}/api/admin/model-settings/health", timeout=5, trust_env=False)
        return {"ok": response.status_code == 200, "status": response.status_code, "body": response.json()}
    except httpx.HTTPError as exc:
        return {"ok": False, "detail": _redact(str(exc), "")}
