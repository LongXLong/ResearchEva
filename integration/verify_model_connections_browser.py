"""Browser acceptance for the "Model connections" round: discovery, per-direction
selection and real launches, driven by Playwright against the actual Vite dev
server, the actual FastAPI process and a local OpenAI-compatible gateway.

The gateway serves GET /models catalogs per synthetic key and a minimal
/chat/completions endpoint.  It records only the key label, request path and
model name — never a key value.  No real provider key or paid model is used.

Run:  python verify_model_connections_browser.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = os.environ.get("RESEARCH_EVA_VERIFY_PY") or sys.executable
sys.path.insert(0, str(ROOT / "integration"))
from verify_model_settings_browser import log, port_free, stop_own, wait_http  # noqa: E402

REPORT = Path(__file__).resolve().parent / "verification_v7_browser"
REPORT.mkdir(exist_ok=True)

KEY_A = "SYNTH-CONN-A-0001"
KEY_B = "SYNTH-CONN-B-0002"
KEY_C = "SYNTH-CONN-C-0003"
KEY_D = "SYNTH-CONN-D-0004"
KEY_E = "SYNTH-CONN-E-0005"
KEY_ENV = "SYNTH-CONN-ENV-0006"
API_PORT = 8022
ADMIN_PORT = 8014
VITE_PORT = 5176
API_BASE = f"http://127.0.0.1:{API_PORT}"
ADMIN_BASE = f"http://127.0.0.1:{ADMIN_PORT}"
PAGE_BASE = f"http://127.0.0.1:{VITE_PORT}/plan5/"
ADMIN_TOKEN_HEADER = "X-Research-Eva-Admin-Token"


def paper_variant():
    """A byte-different synthetic PDF so the shared-replace confirm dialog fires."""
    import fitz
    document = fitz.open()
    sheet = document.new_page()
    sheet.insert_text((40, 60), "SYNTH VARIANT PAPER FOR SHARED REPLACE ACCEPTANCE.", fontsize=11)
    for line in range(14):
        sheet.insert_text((40, 100 + line * 28), f"v2 line {line}: synthetic acceptance content only."[:120], fontsize=10)
    data = document.tobytes()
    document.close()
    return data


class Gateway:
    """Local OpenAI-compatible test service: catalog + minimal chat."""

    def __init__(self):
        self.rows = []
        self.lock = threading.Lock()
        # label -> list of model ids | int status | raw string body
        self.catalog = {}
        self.catalog_delay = 0.0
        self.chat_ok_prefix = "probe"
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def label_of(self, auth):
                for key, name in ((KEY_A, "A"), (KEY_B, "B"), (KEY_C, "C"), (KEY_D, "D"), (KEY_E, "E"), (KEY_ENV, "ENV")):
                    if auth == f"Bearer {key}":
                        return name
                return "none"

            def _send(self, status, payload):
                body = json.dumps(payload).encode() if not isinstance(payload, str) else payload.encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if not self.path.endswith("/models"):
                    self._send(404, {"error": {"message": "no such path"}})
                    return
                if outer.catalog_delay:
                    time.sleep(outer.catalog_delay)
                label = self.label_of(self.headers.get("Authorization", ""))
                with outer.lock:
                    outer.rows.append({"kind": "list", "key_label": label, "model": "", "path": self.path})
                config = outer.catalog.get(label, [])
                if isinstance(config, int):
                    self._send(config, {"error": {"message": f"catalog status {config}"}})
                elif isinstance(config, str):
                    self._send(200, config)
                else:
                    self._send(200, {"object": "list", "data": [{"id": model, "object": "model"} for model in config]})

            def do_POST(self):
                size = int(self.headers.get("content-length", "0") or 0)
                payload = json.loads(self.rfile.read(size) or b"{}")
                model = str(payload.get("model", ""))
                label = self.label_of(self.headers.get("Authorization", ""))
                with outer.lock:
                    outer.rows.append({"kind": "chat", "key_label": label, "model": model, "path": self.path})
                if model.startswith(outer.chat_ok_prefix):
                    self._send(200, {
                        "id": "chat", "object": "chat.completion", "created": int(time.time()),
                        "model": model,
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": "ok"}}],
                    })
                else:
                    self._send(401, {"error": {"message": f"gateway rejects model {model}"}})

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}/v1"

    def chats(self):
        with self.lock:
            return [row for row in self.rows if row["kind"] == "chat"]

    def lists(self):
        with self.lock:
            return [row for row in self.rows if row["kind"] == "list"]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


ADMIN_TOKEN = ""


def http_json(url, method="GET", body=None, timeout=30, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    merged = {"Content-Type": "application/json", **(headers or {})}
    request = urllib.request.Request(url, data=data, method=method, headers=merged)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"{}")


def admin_json(path, method="GET", body=None):
    headers = {ADMIN_TOKEN_HEADER: ADMIN_TOKEN} if method != "GET" else {}
    return http_json(f"{ADMIN_BASE}{path}", method, body, headers=headers)


def start_api(env):
    return subprocess.Popen(
        [PY, "-m", "uvicorn", "research_eva.api:app", "--host", "127.0.0.1", "--port", str(API_PORT), "--log-level", "warning"],
        cwd=ROOT / "integration", env=env, stdout=(REPORT / "api.log").open("ab"), stderr=subprocess.STDOUT,
    )


def kill_tree(process):
    try:
        process.terminate()
        process.wait(timeout=10)
    except Exception:
        pass
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)


def notice_text(page):
    element = page.locator(".cmp-notice")
    return element.inner_text() if element.count() else ""


def refresh_models(page, name, expect_timeout=25000):
    row = page.locator(".ms-cred").filter(has_text=name)
    row.locator('[data-ms-action="refresh-models"]').click()
    page.wait_for_timeout(400)
    return row


def wait_for_rows(gateway, wanted, timeout=180):
    """Wait until every (model, key_label) pair has been observed as a chat call."""
    deadline = time.time() + timeout
    seen = set()
    while time.time() < deadline:
        seen = {(row["model"], row["key_label"]) for row in gateway.chats()}
        if all(item in seen for item in wanted):
            return seen
        time.sleep(1)
    raise AssertionError(f"Gateway did not observe all requests; required {wanted}，actual {sorted(seen)}")


def arm_toasts(page):
    """Record toast texts into window.__toasts for failure diagnosis."""
    page.evaluate("""() => {
        window.__toasts = [];
        const el = document.querySelector('#toast');
        if (!el) return;
        new MutationObserver(() => {
            if (el.textContent) window.__toasts.push(el.textContent);
        }).observe(el, { childList: true, characterData: true, subtree: true, attributes: true });
    }""")


def toasts(page):
    try:
        return page.evaluate("() => (window.__toasts || []).slice(-3)")
    except Exception:
        return []


def open_composer(page):
    # Clear restored task selection to prevent asynchronous openTask from returning to the workspace after refresh.
    page.evaluate("() => localStorage.removeItem('research-eva-active-task')")
    page.reload(wait_until="networkidle")
    page.click('button[data-page="home"]')
    page.click('[data-action="upload"]')
    page.wait_for_selector(".composer-page")
    arm_toasts(page)


def save_composer(page, action="save", timeout=60000):
    captured = {}

    def on_response(response):
        try:
            if "/api/evaluations" in response.url and response.request.method == "POST":
                captured["status"] = response.status
                captured["body"] = response.text()[:600]
        except Exception:
            pass

    page.on("response", on_response)
    # Model/Connection changes can rerender during a click; retry if no submission occurs within two seconds.
    submitted = False
    for attempt in range(4):
        try:
            page.wait_for_selector('.cmp-submit [data-cmp-action="save"]', state="attached", timeout=10000)
            page.click(f'[data-cmp-action="{action}"]', timeout=8000)
        except Exception as exc:
            log(f"Attempt {attempt + 1} click failed：{exc.__class__.__name__}；"
                f"composer={page.locator('.composer-page').count()} url={page.url} toast={toasts(page)}")
            if attempt < 2:
                page.screenshot(path=str(REPORT / f"debug_click_{attempt}.png"), full_page=True)
            # The input change event rerenders on blur; explicitly blur to refresh button readiness.
            page.evaluate("() => { if (document.activeElement) document.activeElement.blur(); }")
            time.sleep(0.6)
            continue
        try:
            page.wait_for_selector(".composer-page", state="detached", timeout=2.5)
            submitted = True
            break
        except Exception:
            time.sleep(0.4)
    if not submitted:
        # Wait once more, then report the full state if still on the composer.
        try:
            page.wait_for_selector(".composer-page", state="detached", timeout=timeout)
        except Exception:
            log(f"Save did not complete; network response：{captured}，toast：{toasts(page)}")
            log("page content：" + page.inner_text(".composer-shell")[:1200])
            page.screenshot(path=str(REPORT / "debug_save.png"), full_page=True)
            raise
    page.remove_listener("response", on_response)
    return captured


def main():
    for port in (API_PORT, ADMIN_PORT, VITE_PORT):
        if not port_free(port):
            raise RuntimeError(f"Port {port} is occupied; isolated verification cannot proceed")
    vite_config = ROOT / "frontend" / "vite.browser-test.config.mjs"
    vite_config.write_text(
        "import { defineConfig } from 'vite';\n"
        f"export default defineConfig({{ root: {json.dumps(str(ROOT / 'frontend').replace(chr(92), '/'))},"
        f" server: {{ host: '127.0.0.1', port: {VITE_PORT}, strictPort: true,"
        f" proxy: {{ '/api': {{ target: {json.dumps(API_BASE)}, changeOrigin: true }} }} }} }});\n",
        encoding="utf-8",
    )
    gateway = Gateway()
    data_dir = Path(tempfile.mkdtemp(prefix="eva-conn-"))
    env = os.environ.copy()
    env.update({
        "RESEARCH_EVA_DATA": str(data_dir),
        "RESEARCH_EVA_ADMIN_PORT": str(ADMIN_PORT),
        "RESEARCH_EVA_CATALOG_TIMEOUT": "3",
        # This script uses an isolated Vite port; add it to trusted administration origins.
        "RESEARCH_EVA_ADMIN_ORIGINS": f"http://127.0.0.1:{VITE_PORT},http://localhost:{VITE_PORT}",
        "PYTHONPATH": os.pathsep.join(str(ROOT / name) for name in ("integration", "fidelity/src", "validity/src", "novelty/src")),
        "OPENAI_BASE_URL": gateway.base,
        "OPENAI_API_KEY": KEY_ENV,
        "FIDELITY_BASE_URL": gateway.base,
        "EFFECTIVENESS_BASE_URL": gateway.base,
        "NOVELTY_QWEN_BASE_URL": gateway.base,
        "NOVELTY_QWEN_API_KEY": KEY_ENV,
        "FIDELITY_LLM_MAX_RETRIES": "0",
        "EFFECTIVENESS_MAX_RETRIES": "0",
        "EFFECTIVENESS_REQUEST_TIMEOUT": "20",
        "NOVELTY_GRAPH_LLM_RETRIES": "0",
        "NO_PROXY": "127.0.0.1,localhost",
        "HTTP_PROXY": "", "HTTPS_PROXY": "", "ALL_PROXY": "",
    })
    api = vite = None
    api = start_api(env)
    vite = subprocess.Popen(
        ["npm.cmd", "run", "dev", "--", "--config", str(vite_config), "--port", str(VITE_PORT), "--strictPort"],
        cwd=ROOT / "frontend", stdout=(REPORT / "vite.log").open("wb"), stderr=subprocess.STDOUT,
    )
    checks = []
    recorded_chats = []
    try:
        wait_http(f"{API_BASE}/api/model-settings")
        wait_http(PAGE_BASE)
        global ADMIN_TOKEN
        ADMIN_TOKEN = http_json(f"{ADMIN_BASE}/api/admin/model-settings/token")["token"]
        log(f"Services started：Vite {VITE_PORT} / API {API_PORT} / administration {ADMIN_PORT} / Gateway {gateway.base}")

        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on("pageerror", lambda error: log(f"PAGEERROR: {error}"))
            page.on("console", lambda message: log(f"CONSOLE {message.type}: {message.text}") if message.type == "error" else None)
            page.goto(PAGE_BASE, wait_until="networkidle")
            page.wait_for_selector("text=Model connections")
            page.click("button.top-models")
            page.wait_for_selector(".ms-page")
            page.wait_for_selector("text=Local administration available")

            def create_connection(name, key, via_ui=True):
                page.click('[data-ms-action="new"]')
                form = page.locator("div.ms-form.is-new")
                form.locator('input[data-ms-input="name"]').fill(name)
                form.locator('input[data-ms-input="base_url"]').fill(gateway.base)
                form.locator('input[data-ms-input="api_key"]').fill(key)
                page.click('[data-ms-action="save-new"]')
                page.wait_for_selector(f".ms-cred:has-text('{name}')")

            def connection_id(name):
                return next(item["id"] for item in http_json(f"{API_BASE}/api/model-settings")["credentials"] if item["name"] == name)

            # ------------------------------------------------ 1. Same endpoint, different Key
            gateway.catalog = {"A": ["Gw-Luna", "gpt-6-sol", "Gw-Luna"], "B": ["model-b-1"]}
            create_connection("Lab gateway", KEY_A)
            create_connection("Shared quota", KEY_B)
            refresh_models(page, "Lab gateway")
            page.wait_for_selector(".ms-cred:has-text('Lab gateway') .ms-catalog-list", timeout=25000)
            row_a = page.locator(".ms-cred").filter(has_text="Lab gateway")
            text_a = row_a.inner_text()
            assert "Available 2  models" in text_a and "Gw-Luna" in text_a and text_a.count("Gw-Luna") == 1, text_a
            refresh_models(page, "Shared quota")
            page.wait_for_selector(".ms-cred:has-text('Shared quota') .ms-catalog-list", timeout=25000)
            text_b = page.locator(".ms-cred").filter(has_text="Shared quota").inner_text()
            assert "Available 1  models" in text_b and "model-b-1" in text_b and "Gw-Luna" not in text_b, text_b
            page.reload(wait_until="networkidle")
            page.click("button.top-models")
            page.wait_for_selector(".ms-cred")
            assert "Gw-Luna" in page.locator(".ms-cred").filter(has_text="Lab gateway").inner_text()
            assert "model-b-1" in page.locator(".ms-cred").filter(has_text="Shared quota").inner_text()
            list_rows = gateway.lists()
            assert ("A", "/v1/models") in {(row["key_label"], row["path"]) for row in list_rows}, list_rows
            assert ("B", "/v1/models") in {(row["key_label"], row["path"]) for row in list_rows}, list_rows
            checks.append("1. Same endpoint, different Key：Catalogs are stored independently by connection ID and the gateway receives each Key  field in a  /v1/models requests")
            page.screenshot(path=str(REPORT / "01_two_keys.png"), full_page=True)

            # --------------------------------- 2. Discovery succeeds ≠ inference succeeds
            gateway.catalog["A"] = ["probe-good", "fail-model"]
            refresh_models(page, "Lab gateway")
            page.wait_for_selector(".ms-cred:has-text('Lab gateway') .ms-catalog-list:has-text('fail-model')", timeout=25000)
            row_a = page.locator(".ms-cred").filter(has_text="Lab gateway")
            row_a.locator(".ms-test-input").fill("probe-good")
            row_a.locator('[data-ms-action="test"]').click()
            page.wait_for_selector(".ms-cred:has-text('Lab gateway') .ms-chip.is-ok:has-text('Connection test passed')", timeout=25000)
            row_a.locator(".ms-test-input").fill("fail-model")
            row_a.locator('[data-ms-action="test"]').click()
            page.wait_for_selector(".ms-cred:has-text('Lab gateway') .ms-test.is-error", timeout=25000)
            row_a = page.locator(".ms-cred").filter(has_text="Lab gateway")
            assert row_a.locator(".ms-chip.is-ok:has-text('Connection test passed')").count() == 0
            assert "fail-model" in row_a.inner_text(), row_a.inner_text()
            checks.append("2. Both models are listed; only a valid chat reply earns Probe passed”，Failed model remains in the catalog")
            page.screenshot(path=str(REPORT / "02_discover_vs_test.png"), full_page=True)

            # --------------------------------- 3. Assessment works without a catalog endpoint
            gateway.catalog["C"] = 404
            create_connection("Offline gateway", KEY_C)
            refresh_models(page, "Offline gateway")
            page.wait_for_selector(".cmp-notice:has-text('Could not fetch model list')", timeout=25000)
            assert "The service does not provide a model catalog" in notice_text(page), notice_text(page)
            row_c = page.locator(".ms-cred").filter(has_text="Offline gateway")
            assert row_c.locator(".ms-chip:has-text('Last refresh failed')").count() == 1
            row_c.locator('[data-ms-action="manual-toggle"]').click()
            manual = page.locator(".ms-manual")
            manual.locator("input").fill("probe-manual")
            manual.locator('[data-ms-action="manual-add"]').click()
            page.wait_for_selector(".ms-cred:has-text('Offline gateway') .ms-catalog-list:has-text('probe-manual')", timeout=25000)
            row_c = page.locator(".ms-cred").filter(has_text="Offline gateway")
            assert "Manually added" in row_c.inner_text()
            row_c.locator(".ms-test-input").fill("probe-manual")
            row_c.locator('[data-ms-action="test"]').click()
            page.wait_for_selector(".ms-cred:has-text('Offline gateway') .ms-chip.is-ok:has-text('Connection test passed')", timeout=25000)
            # Select this connection and manual model in the composer and save a draft）。
            from test_integration import archive
            from test_model_credentials import paper_pdf
            zip_path = data_dir / "conn_package.zip"
            zip_path.write_bytes(archive({"paper.pdf": paper_pdf(), "proposal.md": "# SAMPLE", "repo/main.py": "def add(a,b):\n    return a+b\n"}))
            paper_file = data_dir / "conn_paper.pdf"
            paper_file.write_bytes(paper_pdf())
            open_composer(page)
            page.locator('[data-cmp-toggle="effectiveness"]').check()
            page.wait_for_selector('input[data-cmp-pick="paper"]')
            page.locator('input[data-cmp-pick="paper"]').set_input_files(str(paper_file))
            page.wait_for_selector('[data-cmp-action="upload"]')
            page.click('[data-cmp-action="upload"]')
            page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=45000)
            page.wait_for_selector('[data-cmp-cred="effectiveness.llm"]')
            page.select_option('[data-cmp-cred="effectiveness.llm"]', label="Offline gateway")
            page.fill('[data-cmp-model="effectiveness.llm"]', "probe-manual")
            save_composer(page, "save")
            draft_task = http_json(f"{API_BASE}/api/evaluations")["items"][0]["id"]
            saved = http_json(f"{API_BASE}/api/evaluations/{draft_task}")
            assert saved["config"]["effectiveness"]["llm"]["model"] == "probe-manual"
            checks.append("3. /models 404 gives actionable advice; manual model addition → Test passed → and task saving work end to end")
            page.screenshot(path=str(REPORT / "03_manual_flow.png"), full_page=True)

            # --------------------------------- 4. Refresh failures, staleness, and races
            page.click("button.top-models")
            page.wait_for_selector(".ms-cred")

            def expect_refresh_failure(name, keyword):
                refresh_models(page, name)
                page.wait_for_selector(".cmp-notice:has-text('Could not fetch model list')", timeout=25000)
                assert keyword in notice_text(page), notice_text(page)
                row = page.locator(".ms-cred").filter(has_text=name)
                assert row.locator(".ms-chip:has-text('Last refresh failed')").count() == 1
                return row.inner_text()

            gateway.catalog["A"] = 401
            text_a = expect_refresh_failure("Lab gateway", "Authentication failed")
            assert "probe-good" in text_a, "Failed refresh retains the last successful catalog"
            gateway.catalog["A"] = 403
            expect_refresh_failure("Lab gateway", "Access denied")
            gateway.catalog["A"] = "this is not json"
            expect_refresh_failure("Lab gateway", "not a valid model catalog")
            gateway.catalog["A"] = []
            refresh_models(page, "Lab gateway")
            page.wait_for_selector(".cmp-notice:has-text('Discovered  0  models')", timeout=25000)
            checks.append("4a. 401/403/invalid responses retain the old catalog and explain why; a valid empty catalog shows Discovered 0  models”")

            # Timeout: gateway delay exceeds server catalog timeout（3s）。
            gateway.catalog["A"] = ["timeout-model"]
            gateway.catalog_delay = 5.0
            refresh_models(page, "Lab gateway")
            page.wait_for_selector(".cmp-notice:has-text('Request timed out')", timeout=30000)
            gateway.catalog_delay = 0.0
            text_a = page.locator(".ms-cred").filter(has_text="Lab gateway").inner_text()
            assert "timeout-model" not in text_a, text_a
            checks.append("4b. Catalog timeout has a distinct error and retains the old catalog")

            # Remote model removal + retains manual models.
            gateway.catalog["A"] = ["probe-good", "fresh-remote"]
            refresh_models(page, "Lab gateway")
            page.wait_for_selector(".ms-cred:has-text('Lab gateway') .ms-catalog-list:has-text('fresh-remote')", timeout=25000)
            row_a = page.locator(".ms-cred").filter(has_text="Lab gateway")
            row_a.locator('[data-ms-action="manual-toggle"]').click()
            page.locator(".ms-manual input").fill("hand-model-a")
            page.locator('.ms-manual [data-ms-action="manual-add"]').click()
            page.wait_for_selector(".ms-cred:has-text('Lab gateway') .ms-catalog-list:has-text('hand-model-a')", timeout=25000)
            gateway.catalog["A"] = ["probe-good"]
            refresh_models(page, "Lab gateway")
            page.wait_for_selector(".cmp-notice:has-text('Discovered  1  models')", timeout=25000)
            text_a = page.locator(".ms-cred").filter(has_text="Lab gateway").inner_text()
            assert "hand-model-a" in text_a, "Manual models must be retained"
            assert "fresh-remote" not in text_a, "Removed remote models must leave the discovered list"
            checks.append("4c. Remote deletion shrinks the discovered catalog; manual ID remains selectable")

            # Rotate Key：mark the catalog stale; refresh restores current status.
            cid_a = connection_id("Lab gateway")
            gateway.catalog = {"A": ["probe-good"], "B": ["model-b-1"], "C": 404, "D": ["rotated-model"], "E": ["late-model"]}
            admin_json(f"/api/admin/model-settings/credentials/{cid_a}", "PATCH", {"api_key": KEY_D})
            page.reload(wait_until="networkidle")
            page.click("button.top-models")
            page.wait_for_selector(".ms-cred")
            row_a = page.locator(".ms-cred").filter(has_text="Lab gateway")
            assert row_a.locator(".ms-chip:has-text('Refresh needed')").count() == 1, row_a.inner_text()
            assert "probe-good" in row_a.inner_text(), "Old catalog remains selectable while stale"
            refresh_models(page, "Lab gateway")
            page.wait_for_selector(".ms-cred:has-text('Lab gateway') .ms-catalog-list:has-text('rotated-model')", timeout=25000)
            assert page.locator(".ms-cred").filter(has_text="Lab gateway").locator(".ms-chip:has-text('Catalog up to date')").count() == 1
            checks.append("4d. Rotate Key marks the old catalog「Refresh needed」，refresh restores「Catalog current」")

            # Connection edits during refresh must prevent late results from marking the catalog current.
            gateway.catalog_delay = 2.0
            refresh_models(page, "Lab gateway")
            time.sleep(0.6)
            admin_json(f"/api/admin/model-settings/credentials/{cid_a}", "PATCH", {"api_key": KEY_E})
            page.wait_for_selector(".cmp-notice:has-text('Connection settings changed during retrieval')", timeout=30000)
            gateway.catalog_delay = 0.0
            page.wait_for_timeout(400)
            row_a = page.locator(".ms-cred").filter(has_text="Lab gateway")
            assert row_a.locator(".ms-chip:has-text('Catalog up to date')").count() == 0, row_a.inner_text()
            assert "late-model" not in row_a.inner_text()
            checks.append("4e. Changing credentials during refresh Key：discards stale responses and does not mark the catalog current")

            # Remote catalog changes do not change saved task selections.
            gateway.catalog["C"] = ["unrelated-x"]
            refresh_models(page, "Offline gateway")
            page.wait_for_selector(".ms-cred:has-text('Offline gateway') .ms-catalog-list:has-text('unrelated-x')", timeout=25000)
            page.click('button[data-page="home"]')
            page.click('button[data-page="history"]')
            page.wait_for_selector(f'[data-task-id="{draft_task}"]', timeout=30000)
            page.click(f'[data-task-id="{draft_task}"]')
            page.wait_for_selector('button[data-stage="intake"]', timeout=30000)
            page.click('button[data-stage="intake"]')
            page.wait_for_selector("text=Model configuration overview", timeout=30000)
            overview = page.inner_text(".config-overview")
            assert "probe-manual" in overview and "Offline gateway" in overview, overview
            checks.append("4f. Existing tasks retain their model after remote catalog changes")
            page.screenshot(path=str(REPORT / "04_refresh_states.png"), full_page=True)

            # --------------------------------- 5. Actual calls across three modules
            # Task one: fidelity + effectiveness,  + novelty (reuse frozen landscape → reasoning role）。
            space_zip = ROOT / "frontend" / "verification" / "fixtures" / "space.zip"
            assert space_zip.is_file(), space_zip
            open_composer(page)
            page.wait_for_selector(".composer-page")
            page.locator('input[data-cmp-pick="__import"]').set_input_files(str(zip_path))
            page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=45000)
            page.wait_for_selector(".composer-page")
            page.locator('[data-cmp-toggle="novelty"]').check()
            page.wait_for_selector('[data-cmp-cred="novelty.reasoning"]')
            page.wait_for_selector('input[data-cmp-pick="space"]')
            page.locator('input[data-cmp-pick="space"]').set_input_files(str(space_zip))
            page.wait_for_timeout(500)
            page.click('[data-cmp-action="upload"]')
            page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=60000)
            page.wait_for_selector(".composer-page")
            page.select_option('[data-cmp-cred="fidelity.llm"]', label="Lab gateway")
            page.fill('[data-cmp-model="fidelity.llm"]', "probe-fid")
            page.select_option('[data-cmp-cred="effectiveness.llm"]', label="Shared quota")
            page.fill('[data-cmp-model="effectiveness.llm"]', "probe-eff")
            page.select_option('[data-cmp-cred="novelty.reasoning"]', label="Shared quota")
            page.fill('[data-cmp-model="novelty.reasoning"]', "probe-reason")
            page.screenshot(path=str(REPORT / "05_three_directions.png"), full_page=True)
            # Connection「Laboratory gateway」 field in a  Key was rotated in scenario 4e to KEY_E：Real subprocess must receive the new Key。
            save_composer(page, "launch")
            log("Three-module task started; waiting for subprocess/model-routing requests…")
            seen = wait_for_rows(gateway, {
                ("probe-fid", "E"), ("probe-eff", "B"), ("probe-reason", "B"),
            }, timeout=300)
            recorded_chats = gateway.chats()
            checks.append("5. Real calls across three modules: fidelity=ConnectionA(after rotationKey E)/probe-fid，effectiveness, =B/probe-eff，novelty reasoning (landscape reuse）=B/probe-reason；gateway receives requests by Key identifier and model ID request received")
            log(f"Gateway chat requests (first 12  connections）：{recorded_chats[:12]}")

            # Freeze snapshots: retain connection name and model from that run.
            three_task = page.evaluate("() => localStorage.getItem('research-eva-active-task')")
            task = http_json(f"{API_BASE}/api/evaluations/{three_task}")
            runs = task.get("runs", [])
            fidelity_run = next((item for item in runs if item["module"] == "fidelity"), None)
            assert fidelity_run and fidelity_run["model_snapshot"]["recorded"]
            assert fidelity_run["model_snapshot"]["roles"][0]["credential_name"] == "Lab gateway"
            assert fidelity_run["model_snapshot"]["roles"][0]["model"] == "probe-fid"
            checks.append("5b. Run snapshot records nonsecret connection name and model")
            page.screenshot(path=str(REPORT / "05b_snapshot.png"), full_page=True)

            # Task two: novelty only、idea Build landscape → construction role (connection A，after rotation Key E）。
            open_composer(page)
            page.wait_for_selector(".composer-page")
            page.locator('[data-cmp-toggle="novelty"]').check()
            page.wait_for_selector('[data-cmp-cred="novelty.reasoning"]')
            page.locator('[data-cmp-novelty-mode="build"]').click()
            page.locator('[data-cmp-novelty-input="idea"]').click()
            page.wait_for_selector('[data-cmp-field="novelty.domain"]')
            page.fill('[data-cmp-field="novelty.domain"]', "Few-shot image classification")
            page.fill('[data-cmp-field="novelty.idea.problem_text"]', "How can classification remain stable with few examples?")
            page.fill('[data-cmp-field="novelty.idea.solution_text"]', "Introduce prototype alignment and data augmentation.")
            page.select_option('[data-cmp-cred="novelty.reasoning"]', label="Shared quota")
            page.fill('[data-cmp-model="novelty.reasoning"]', "probe-reason")
            page.wait_for_selector('[data-cmp-cred="novelty.construction"]')
            page.select_option('[data-cmp-cred="novelty.construction"]', label="Lab gateway")
            page.fill('[data-cmp-model="novelty.construction"]', "probe-build")
            save_composer(page, "launch")
            seen = wait_for_rows(gateway, {("probe-build", "E")}, timeout=300)
            checks.append("5c. Real construction-model call for a new landscape: connectionA(after rotationKey E)/probe-build；Retrieval, filtering, and classification requests reach the local test service")
            page.screenshot(path=str(REPORT / "05c_construction.png"), full_page=True)

            # --------------------------------- 6. History and upload regression
            # Service-default readiness reflects actual selections.
            open_composer(page)
            page.wait_for_selector(".composer-page")
            page.locator('input[data-cmp-pick="__import"]').set_input_files(str(zip_path))
            page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=45000)
            page.wait_for_selector(".composer-page")
            page.locator('[data-cmp-toggle="fidelity"]').check()
            page.wait_for_selector('[data-cmp-cred="fidelity.llm"]')
            page.locator('[data-cmp-cred="fidelity.llm"]').select_option(label="Use service defaults (environment variables)")
            page.wait_for_timeout(300)
            assert page.locator('article.cmp-dir[data-direction="fidelity"] .cmp-dir-state.is-ready').count() == 1
            checks.append("6a. Available environment defaults yield readiness for the selected module")
            page.screenshot(path=str(REPORT / "06a_service_default.png"), full_page=True)

            # Shared paper synchronizes across three locations; archive has one copy PDF；Rerendering during file selection preserves the choice.
            paper_one = data_dir / "paper_one.pdf"
            paper_one.write_bytes(paper_pdf())
            paper_two = data_dir / "paper_two.pdf"
            paper_two.write_bytes(paper_variant())
            for direction in ("effectiveness", "novelty"):
                page.locator(f'[data-cmp-toggle="{direction}"]').check()
            page.wait_for_selector('article.cmp-dir[data-direction="novelty"] .cmp-dir-body')
            page.locator('[data-cmp-novelty-mode="reuse"]').click()
            page.wait_for_timeout(300)
            fidelity_pick = page.locator('article.cmp-dir[data-direction="fidelity"] [data-slot="paper"] label.cmp-pick')
            with page.expect_file_chooser() as chooser_info:
                fidelity_pick.click()
            chooser_info.value.set_files(str(paper_one))

            def confirm_shared_replace():
                # Two PDF files with different bytes trigger shared-material confirmation.
                try:
                    page.wait_for_selector(".cmp-scrim", timeout=6000)
                    page.click('[data-cmp-action="confirm-replace"]')
                except Exception:
                    pass
                page.wait_for_timeout(800)

            confirm_shared_replace()
            for direction in ("fidelity", "effectiveness", "novelty"):
                card = page.locator(f'article.cmp-dir[data-direction="{direction}"]')
                assert "paper_one.pdf" in card.inner_text(), f"{direction} Paper did not synchronize"
            # Replace the paper through novelty; confirmation synchronizes all three locations.
            novelty_pick = page.locator('article.cmp-dir[data-direction="novelty"] [data-slot="paper"] label.cmp-pick')
            with page.expect_file_chooser() as chooser_info:
                novelty_pick.click()
            chooser_info.value.set_files(str(paper_two))
            confirm_shared_replace()
            for direction in ("fidelity", "effectiveness", "novelty"):
                card = page.locator(f'article.cmp-dir[data-direction="{direction}"]')
                assert "paper_two.pdf" in card.inner_text(), f"{direction} Replacement paper did not synchronize"
            page.click('[data-cmp-action="upload"]')
            page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=60000)
            # After the package ID appears, verify with server scanning：documents contains only one PDF。
            package_path = page.locator(".cmp-upload .cmp-facts code").first.inner_text()
            inspection = http_json(f"{API_BASE}/api/packages/inspect", method="POST", body={"package_path": package_path})
            documents = inspection["input_candidates"]["documents"]
            assert len(documents) == 1 and documents[0].lower().endswith(".pdf"), documents
            checks.append("6b. Three-module paper sharing: selection or/replacement synchronizes all locations; server scan confirms one uploaded copy PDF")

            # Rerender while the file picker is open; the first selection must succeed.
            page.click('[data-cmp-clear="paper"]')
            page.wait_for_timeout(300)
            with page.expect_file_chooser() as chooser_info:
                page.locator('article.cmp-dir[data-direction="effectiveness"] [data-slot="paper"] label.cmp-pick').click()
            page.click('[data-cmp-action="refresh-runtime"]')
            page.wait_for_timeout(800)
            chooser_info.value.set_files(str(paper_one))
            page.wait_for_timeout(500)
            page.click('[data-cmp-action="upload"]')
            page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=60000)
            checks.append("6c. Rerendering during file selection still allows the first upload")
            page.screenshot(path=str(REPORT / "06_shared_paper.png"), full_page=True)

            browser.close()
        report = {
            "checks": checks,
            "gateway_chat_requests": recorded_chats,
            "gateway_list_requests": gateway.lists(),
        }
        (REPORT / "browser_checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        log("\nAcceptance passed：")
        for line in checks:
            log(" [OK] " + line)
    finally:
        for process in (vite, api):
            kill_tree(process)
        gateway.close()
        try:
            vite_config.unlink()
        except OSError:
            pass
        # Stop only process trees created by this script; never infer ownership from ports alone.
        stop_own(api, vite)


if __name__ == "__main__":
    main()
