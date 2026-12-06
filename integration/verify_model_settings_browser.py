"""Browser acceptance for model settings, run with real Vite + real API.

The page is driven by Playwright against the actual dev server, the actual
FastAPI process and a local recorder endpoint.  The recorder accepts a
synthetic key and records only model names and credential labels.

Run:  python verify_model_settings_browser.py
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The driver needs Playwright, the API child needs the project packages; they
# may live in different interpreters, so the API python can be overridden.
PY = os.environ.get("RESEARCH_EVA_VERIFY_PY") or sys.executable
REPORT = Path(__file__).resolve().parent / "verification_v6_browser"
REPORT.mkdir(exist_ok=True)

KEY_A = "SYNTH-BROWSER-A-11"
KEY_B = "SYNTH-BROWSER-B-22"
ENV_KEY = "SYNTH-BROWSER-ENV-33"
# Dedicated ports: the operator may already be running the live workbench on
# 8010/5174 with real data, which this acceptance must not touch.
API_PORT = 8020
ADMIN_PORT = 8012
VITE_PORT = 5175
API_BASE = f"http://127.0.0.1:{API_PORT}"
ADMIN_BASE = f"http://127.0.0.1:{ADMIN_PORT}"
PAGE_BASE = f"http://127.0.0.1:{VITE_PORT}/plan5/"


def log(message):
    print(message, flush=True)


def import_with_open_chooser(page, zip_path, report, tag):
    """Open the real file chooser, force a re-render, then pick the file once.

    Regression for the reported timing bug: a background update (runtime
    readiness / model settings) used to replace the file input while its dialog
    was open, so the first selection never reached the page.
    """
    with page.expect_file_chooser() as chooser_info:
        page.click("label.cmp-import")
    chooser = chooser_info.value
    page.click('[data-cmp-action="refresh-runtime"]')
    page.wait_for_timeout(800)
    chooser.set_files(str(zip_path))
    try:
        page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=45000)
    except Exception:
        page.screenshot(path=str(report / f"import-{tag}-chooser.png"), full_page=True)
        log(f"{tag} File-picker rerender regression failed：" + page.inner_text(".composer-shell")[:600])
        raise


def import_package(page, zip_path, report, tag):
    """Import a package and wait for the server scan, retrying once on a flake."""
    for attempt in range(2):
        page.wait_for_selector(".cmp-upload")
        time.sleep(0.3)
        page.set_input_files('input[data-cmp-pick="__import"]', str(zip_path))
        try:
            page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=45000)
            return
        except Exception:
            page.screenshot(path=str(report / f"import-{tag}-{attempt + 1}.png"), full_page=True)
            if attempt == 1:
                log(f"{tag} Import did not finish：" + page.inner_text(".composer-shell")[:600])
    raise RuntimeError(f"{tag} Import failed")


class Recorder:
    def __init__(self):
        self.rows = []
        self.lock = threading.Lock()
        # label -> model list / status int / raw body string for GET /models.
        self.catalog = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def label_of(self, auth):
                for key, name in ((KEY_A, "A"), (KEY_B, "B"), (ENV_KEY, "ENV")):
                    if auth == f"Bearer {key}":
                        return name
                return "none"

            def do_POST(self):
                size = int(self.headers.get("content-length", "0") or 0)
                payload = json.loads(self.rfile.read(size) or b"{}")
                model = payload.get("model", "")
                auth = self.headers.get("Authorization", "")
                label = self.label_of(auth)
                with outer.lock:
                    outer.rows.append({"model": model, "key_label": label, "path": self.path})
                if model.startswith("probe"):
                    body = json.dumps({
                        "id": "probe", "object": "chat.completion", "created": int(time.time()),
                        "model": model, "choices": [{"index": 0, "finish_reason": "stop",
                                                     "message": {"role": "assistant", "content": "ok"}}],
                    }).encode()
                    self.send_response(200)
                else:
                    body = json.dumps({"error": {"message": "local browser recorder"}}).encode()
                    self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if not self.path.endswith("/models"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                auth = self.headers.get("Authorization", "")
                with outer.lock:
                    outer.rows.append({"model": "", "key_label": self.label_of(auth), "path": self.path})
                config = outer.catalog.get(self.label_of(auth), [])
                if isinstance(config, int):
                    body = json.dumps({"error": {"message": f"catalog status {config}"}}).encode()
                    self.send_response(config)
                elif isinstance(config, str):
                    body = config.encode()
                    self.send_response(200)
                else:
                    body = json.dumps({"object": "list", "data": [{"id": model} for model in config]}).encode()
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


ADMIN_TOKEN = ""
ADMIN_TOKEN_HEADER = "X-Research-Eva-Admin-Token"


def http_json(url, method="GET", body=None, timeout=30, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    merged = {"Content-Type": "application/json", **(headers or {})}
    request = urllib.request.Request(url, data=data, method=method, headers=merged)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"{}")


def admin_json(path, method="GET", body=None):
    headers = {ADMIN_TOKEN_HEADER: ADMIN_TOKEN} if method != "GET" else {}
    return http_json(f"{ADMIN_BASE}{path}", method, body, headers=headers)


def wait_http(url, timeout=40):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"Service not ready：{url}")


def port_free(port):
    with socket.socket() as probe:
        probe.settimeout(0.4)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def stop_own(*processes):
    """Only ever kill process trees this script started itself; never guess by port."""
    try:
        import psutil
    except ImportError:
        for proc in processes:
            if proc:
                proc.terminate()
        return
    for proc in processes:
        if not proc:
            continue
        try:
            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                child.kill()
            parent.kill()
        except psutil.Error:
            try:
                proc.terminate()
            except Exception:
                pass


def start_api(env):
    return subprocess.Popen(
        [PY, "-m", "uvicorn", "research_eva.api:app", "--host", "127.0.0.1", "--port", str(API_PORT), "--log-level", "warning"],
        cwd=ROOT / "integration", env=env, stdout=(REPORT / "api.log").open("ab"), stderr=subprocess.STDOUT,
    )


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
    recorder = Recorder()
    data_dir = Path(tempfile.mkdtemp(prefix="eva-browser-"))
    env = os.environ.copy()
    env.update({
        "RESEARCH_EVA_DATA": str(data_dir),
        "RESEARCH_EVA_ADMIN_PORT": str(ADMIN_PORT),
        "PYTHONPATH": os.pathsep.join(str(ROOT / name) for name in ("integration", "fidelity/src", "validity/src", "novelty/src")),
        "OPENAI_BASE_URL": recorder.base,
        "OPENAI_API_KEY": ENV_KEY,
        "FIDELITY_BASE_URL": recorder.base,
        "EFFECTIVENESS_BASE_URL": recorder.base,
        "NOVELTY_QWEN_BASE_URL": recorder.base,
        "NOVELTY_QWEN_API_KEY": ENV_KEY,
        "FIDELITY_LLM_MAX_RETRIES": "0",
        "EFFECTIVENESS_MAX_RETRIES": "0",
        "NO_PROXY": "127.0.0.1,localhost",
        "HTTP_PROXY": "", "HTTPS_PROXY": "", "ALL_PROXY": "",
    })
    spawned = []
    api = start_api(env)
    spawned.append(api)
    vite = subprocess.Popen(
        ["npm.cmd", "run", "dev", "--", "--config", str(vite_config), "--port", str(VITE_PORT), "--strictPort"],
        cwd=ROOT / "frontend", stdout=(REPORT / "vite.log").open("wb"), stderr=subprocess.STDOUT,
    )
    checks = []
    try:
        wait_http(f"{API_BASE}/api/model-settings")
        wait_http(PAGE_BASE)
        global ADMIN_TOKEN
        ADMIN_TOKEN = http_json(f"{ADMIN_BASE}/api/admin/model-settings/token")["token"]
        log(f"Services started：Vite {VITE_PORT} / API {API_PORT} / administration {ADMIN_PORT}")

        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on("pageerror", lambda error: log(f"PAGEERROR: {error}"))
            page.on("console", lambda message: log(f"CONSOLE {message.type}: {message.text}") if message.type == "error" else None)
            page.goto(PAGE_BASE, wait_until="networkidle")
            page.wait_for_selector("text=Model connections")

            # 1. Create two connections on the same address with different keys,
            #    then discover each key's own model catalog.
            recorder.catalog = {"A": ["probe-echo", "model-a"], "B": ["probe-echo", "model-b"]}
            page.click('button.top-models')
            page.wait_for_selector(".ms-page")
            page.wait_for_selector("text=Local administration available")
            for name, key in (("Lab gateway", KEY_A), ("Personal quota", KEY_B)):
                page.click('[data-ms-action="new"]')
                form = page.locator("div.ms-form.is-new")
                form.locator('input[data-ms-input="name"]').fill(name)
                form.locator('input[data-ms-input="base_url"]').fill(recorder.base)
                form.locator('input[data-ms-input="api_key"]').fill(key)
                page.click('[data-ms-action="save-new"]')
                page.wait_for_selector(f".ms-cred:has-text('{name}')")
            rows = page.locator(".ms-cred")
            assert rows.count() == 2, rows.count()
            for name, expected in (("Lab gateway", "model-a"), ("Personal quota", "model-b")):
                row = page.locator(".ms-cred").filter(has_text=name)
                row.locator('[data-ms-action="refresh-models"]').click()
                page.wait_for_selector(f".ms-cred:has-text('{name}') .ms-catalog-list", timeout=20000)
                assert expected in row.inner_text(), row.inner_text()
                assert "Available 2  models" in row.inner_text(), row.inner_text()
            checks.append("Two connections sharing an endpoint but different Key receive independent model catalogs")
            page.reload(wait_until="networkidle")
            page.click('button.top-models')
            page.wait_for_selector(".ms-cred")
            assert page.locator(".ms-cred:has-text('Lab gateway')").count() == 1
            assert page.locator(".ms-cred:has-text('Personal quota')").count() == 1
            assert "model-a" in page.locator(".ms-cred").filter(has_text="Lab gateway").inner_text()
            assert "model-b" in page.locator(".ms-cred").filter(has_text="Personal quota").inner_text()
            checks.append("Catalogs remain independent after page refresh")

            # 2. Edit name with an empty key; the stored key must remain usable.
            row = page.locator(".ms-cred").filter(has_text="Lab gateway")
            row.locator('[data-ms-action="edit"]').click()
            form = page.locator("div.ms-form:not(.is-new)")
            form.locator('input[data-ms-input="name"]').fill("Lab gateway (renamed)")
            assert form.locator('input[data-ms-input="api_key"]').input_value() == ""
            page.click('[data-ms-action="save-edit"]')
            page.wait_for_selector(".ms-cred:has-text('Lab gateway (renamed)')")
            renamed = page.locator(".ms-cred").filter(has_text="Lab gateway (renamed)")
            assert "Key configured" in renamed.inner_text()
            checks.append("Renaming with an empty key retains Key configured”")

            # 3. Connection test is user triggered and reports success.
            renamed.locator(".ms-test-input").fill("probe-echo")
            renamed.locator('[data-ms-action="test"]').click()
            page.wait_for_selector(".ms-cred .ms-chip.is-ok:has-text('Connection test passed')", timeout=20000)
            checks.append("Probe passed appears only after an explicit test”")

            # 4. No key in the page, local storage or in the read API.
            blob = page.evaluate("() => JSON.stringify({l: {...localStorage}, s: {...sessionStorage}, h: document.documentElement.outerHTML})")
            assert KEY_A not in blob and KEY_B not in blob, "Key exposed in browser"
            settings = http_json(f"{API_BASE}/api/model-settings")
            assert KEY_A not in json.dumps(settings, ensure_ascii=False) and KEY_B not in json.dumps(settings)
            checks.append("Page、localStorage、sessionStorage and read-only API contain no keys")
            page.screenshot(path=str(REPORT / "01_model_settings.png"), full_page=True)
            log("Connection settings: create, rename, probe, and no key echo passed")

            # 4b. Pseudo-success responses must never be reported as a working model.
            from test_model_credentials import TrickyServer
            tricky_servers = []
            for name, mode in (("Redirect gateway", "redirect"), ("Empty-response gateway", "nocontent"), ("Blank-body gateway", "empty")):
                tricky = TrickyServer(mode)
                tricky_servers.append(tricky)
                admin_json("/api/admin/model-settings/credentials", "POST",
                           {"name": name, "base_url": tricky.base, "api_key": KEY_A, "models": "probe-good"})
            page.reload(wait_until="networkidle")
            page.click('button.top-models')
            page.wait_for_selector(".ms-cred")
            for name in ("Redirect gateway", "Empty-response gateway", "Blank-body gateway"):
                row = page.locator(".ms-cred").filter(has_text=name)
                row.locator(".ms-test-input").fill("probe-good")
                row.locator('[data-ms-action="test"]').click()
                page.wait_for_selector(f".ms-cred:has-text('{name}') .ms-test", timeout=20000)
                assert row.locator(".ms-chip.is-ok").count() == 0, f"{name} was incorrectly marked as a successful probe"
                assert "Test failed" in row.inner_text(), row.inner_text()
            checks.append("302 Redirect、204 empty response、200 and empty body are all probe failures")
            for tricky in tricky_servers:
                tricky.close()
            for name in ("Redirect gateway", "Empty-response gateway", "Blank-body gateway"):
                item = next(entry for entry in http_json(f"{API_BASE}/api/model-settings")["credentials"] if entry["name"] == name)
                admin_json(f"/api/admin/model-settings/credentials/{item['id']}", "PATCH", {"active": False})

            # 5. Compose a task: a saved service-default + typed model must come
            #    back; then shared key with different models.
            admin_json("/api/admin/model-settings/defaults", "PUT",
                       {"fidelity": {"credential_id": "", "model": "fd-service-model"}})
            page.reload(wait_until="networkidle")
            page.click('button[data-page="home"]')
            page.click('[data-action="upload"]')
            page.wait_for_selector(".composer-page")
            from test_integration import archive
            from test_model_credentials import paper_pdf
            zip_path = data_dir / "browser_package.zip"
            zip_path.write_bytes(archive({"paper.pdf": paper_pdf(), "proposal.md": "# SAMPLE", "repo/main.py": "def add(a,b):\n    return a+b\n"}))
            import_with_open_chooser(page, zip_path, REPORT, "step5")
            checks.append("Rerendering during file selection allows the first upload")
            page.wait_for_selector('[data-cmp-cred="fidelity.llm"]')
            page.wait_for_function("() => document.querySelector('[data-cmp-model=\"fidelity.llm\"]')?.value === 'fd-service-model'", timeout=20000)
            assert "Default service URL · fd-service-model" in page.inner_text(".cmp-model-rail"), page.inner_text(".cmp-model-rail")
            checks.append("Default service URL＋Manually entered model default appears in new tasks")
            page.select_option('[data-cmp-cred="fidelity.llm"]', label="Lab gateway (renamed)")
            page.fill('[data-cmp-model="fidelity.llm"]', "model-fid-x")
            page.select_option('[data-cmp-cred="effectiveness.llm"]', label="Personal quota")
            page.fill('[data-cmp-model="effectiveness.llm"]', "model-eff-y")

            # Switching the credential clears the model and asks for confirmation.
            page.select_option('[data-cmp-cred="fidelity.llm"]', label="Personal quota")
            assert page.input_value('[data-cmp-model="fidelity.llm"]') == ""
            page.wait_for_selector("text=Connection changed; confirm the model again")
            checks.append("Changing credentials clears the model and requests confirmation")
            page.select_option('[data-cmp-cred="fidelity.llm"]', label="Lab gateway (renamed)")
            page.fill('[data-cmp-model="fidelity.llm"]', "model-fid-x")

            # Novelty selection survives unchecking and rechecking the direction.
            toggle = page.locator('[data-cmp-toggle="novelty"]')
            toggle.check()
            page.wait_for_selector('[data-cmp-cred="novelty.reasoning"]')
            page.select_option('[data-cmp-cred="novelty.reasoning"]', label="Lab gateway (renamed)")
            page.fill('[data-cmp-model="novelty.reasoning"]', "model-reason-z")
            toggle.uncheck()
            page.wait_for_selector('[data-cmp-cred="novelty.reasoning"]', state="detached")
            toggle.check()
            page.wait_for_selector('[data-cmp-cred="novelty.reasoning"]')
            assert page.input_value('[data-cmp-model="novelty.reasoning"]') == "model-reason-z"
            assert page.input_value('[data-cmp-model="fidelity.llm"]') == "model-fid-x"
            checks.append("Unchecking/rechecking retains current credentials and model")
            toggle.uncheck()  # do not launch novelty
            page.wait_for_selector('[data-cmp-cred="novelty.reasoning"]', state="detached")
            page.screenshot(path=str(REPORT / "02_composer.png"), full_page=True)

            # 6. Launching saves the task, starts ready directions and persists defaults.
            for scope in ("fidelity", "effectiveness"):
                checkbox = page.locator(f'[data-cmp-save-default="{scope}"]')
                if not checkbox.is_checked():
                    checkbox.click(force=True)
            page.click('[data-cmp-action="launch"]')
            page.wait_for_selector(".composer-page", state="detached", timeout=60000)
            log("Task started; waiting for subprocess requests…")
            time.sleep(1)
            deadline = time.time() + 120
            seen = set()
            while time.time() < deadline:
                with recorder.lock:
                    seen = {(row["model"], row["key_label"]) for row in recorder.rows}
                if ("model-fid-x", "A") in seen and ("model-eff-y", "B") in seen:
                    break
                time.sleep(1)
            with recorder.lock:
                recorded = list(recorder.rows)
            assert ("model-fid-x", "A") in seen, recorded
            assert ("model-eff-y", "B") in seen, recorded
            checks.append("Real subprocess requests: fidelity=shared credentialsA/ModelX，effectiveness, =CredentialB/ModelY")
            log(f"test endpoint records：{recorded}")

            # 7. The run panel shows the frozen snapshot; the task keeps its own choice.
            task_id = page.evaluate("() => localStorage.getItem('research-eva-active-task')")
            assert task_id, "Task was not obtained ID"
            task = http_json(f"{API_BASE}/api/evaluations/{task_id}")
            defaults = http_json(f"{API_BASE}/api/model-settings")["defaults"]
            assert defaults["fidelity"]["model"] == "model-fid-x"
            assert defaults["effectiveness"]["model"] == "model-eff-y"
            checks.append("Task startup also saves selected module defaults")
            assert task["config"]["fidelity"]["llm"]["model"] == "model-fid-x"
            runs = task.get("runs", [])
            fidelity_run = next((item for item in runs if item["module"] == "fidelity"), None)
            assert fidelity_run and fidelity_run["model_snapshot"]["recorded"]
            assert fidelity_run["model_snapshot"]["roles"][0]["credential_name"] == "Lab gateway (renamed)"
            page.click('button[data-stage="fidelity"]')
            page.wait_for_selector("text=Models used in this run", timeout=30000)
            checks.append("Run details show the nonsecret model snapshot")
            page.screenshot(path=str(REPORT / "03_run_snapshot.png"), full_page=True)

            # 8. Reopen the saved task and confirm the restored selections.
            page.click('button[data-page="home"]')
            page.click('button[data-page="history"]')
            page.wait_for_selector(f'[data-task-id="{task_id}"]', timeout=30000)
            page.click(f'[data-task-id="{task_id}"]')
            page.wait_for_selector('button[data-stage="intake"]', timeout=30000)
            page.click('button[data-stage="intake"]')
            page.wait_for_selector("text=Model configuration overview", timeout=30000)
            assert "Lab gateway (renamed)" in page.inner_text(".config-overview")
            checks.append("Reopening a task restores its credential name")

            # 9. Changing direction defaults affects only new tasks.
            credentials_list = admin_json("/api/admin/model-settings/health")
            assert credentials_list["ok"]
            cred_b = next(item for item in http_json(f"{API_BASE}/api/model-settings")["credentials"] if item["name"] == "Personal quota")
            admin_json("/api/admin/model-settings/defaults", "PUT",
                       {"fidelity": {"credential_id": cred_b["id"], "model": "new-default-model"}})
            page.reload(wait_until="networkidle")
            page.click('button[data-page="home"]')
            page.click('[data-action="upload"]')
            page.wait_for_selector(".composer-page")
            import_package(page, zip_path, REPORT, "step9")
            page.wait_for_selector('[data-cmp-cred="fidelity.llm"]')
            page.wait_for_function("() => document.querySelector('[data-cmp-model=\"fidelity.llm\"]')?.value === 'new-default-model'", timeout=20000)
            assert page.input_value('[data-cmp-model="fidelity.llm"]') == "new-default-model"
            old = http_json(f"{API_BASE}/api/evaluations/{task_id}")
            assert old["config"]["fidelity"]["llm"]["model"] == "model-fid-x"
            checks.append("Changed defaults affect only new tasks; existing selections remain")

            # 10. Saving only the effectiveness direction must not overwrite the
            #     fidelity default that was set for another purpose.  The composer
            #     from step 9 is reused so no extra import is involved.
            admin_json("/api/admin/model-settings/defaults", "PUT",
                       {"fidelity": {"credential_id": "", "model": "fd-service-model"}})
            fidelity_toggle = page.locator('[data-cmp-toggle="fidelity"]')
            assert fidelity_toggle.is_checked()
            fidelity_toggle.uncheck()
            page.wait_for_selector('[data-cmp-cred="fidelity.llm"]', state="detached")
            page.wait_for_function("() => document.querySelector('[data-cmp-model=\"effectiveness.llm\"]')?.value === 'model-eff-y'", timeout=20000)
            page.click('[data-cmp-action="save"]')
            page.wait_for_selector(".composer-page", state="detached", timeout=60000)
            defaults_after = http_json(f"{API_BASE}/api/model-settings")["defaults"]
            assert defaults_after["fidelity"] == {"credential_id": "", "model": "fd-service-model"}, defaults_after["fidelity"]
            assert defaults_after["effectiveness"]["model"] == "model-eff-y", defaults_after["effectiveness"]
            checks.append("Only selected defaults change; saving effectiveness does not overwrite fidelity")

            # 11. Disabling the chosen credential breaks only that direction.
            cred_a = next(item for item in http_json(f"{API_BASE}/api/model-settings")["credentials"] if item["name"].startswith("Lab gateway"))
            admin_json(f"/api/admin/model-settings/credentials/{cred_a['id']}", "PATCH", {"active": False})
            try:
                urllib.request.urlopen(urllib.request.Request(
                    f"{API_BASE}/api/evaluations/{task_id}/modules/fidelity/start",
                    data=b'{"rerun": true}', method="POST", headers={"Content-Type": "application/json"}), timeout=10)
                raise AssertionError("A disabled credential unexpectedly allowed startup")
            except urllib.error.HTTPError as error:
                detail = json.loads(error.read()).get("detail", "")
            assert "Disabled" in detail and "Reselect" in detail, detail
            checks.append(f"Disabled credentials block their module with a reason：{detail}")
            page.click('button[data-page="history"]')
            page.wait_for_selector(f'[data-task-id="{task_id}"]')
            page.click(f'[data-task-id="{task_id}"]')
            page.click('button[data-stage="intake"]')
            page.wait_for_selector('[data-action="refresh-runtime"]')
            page.click('[data-action="refresh-runtime"]')
            page.wait_for_selector("text=Disabled", timeout=30000)
            checks.append("Page explains the disabled credential state")
            page.screenshot(path=str(REPORT / "04_disabled.png"), full_page=True)

            # 12. Three directions all render the shared paper slot: after a
            #     re-render each card must keep its own file input, and the
            #     fidelity card must still open a chooser and upload.
            page.click('button[data-page="home"]')
            page.click('[data-action="upload"]')
            page.wait_for_selector(".composer-page")
            for direction in ("fidelity", "effectiveness", "novelty"):
                page.locator(f'[data-cmp-toggle="{direction}"]').check()
            page.wait_for_selector('article.cmp-dir[data-direction="novelty"] .cmp-dir-body')
            page.click('[data-cmp-action="refresh-runtime"]')
            page.wait_for_timeout(800)
            for direction in ("fidelity", "effectiveness", "novelty"):
                count = page.locator(f'article.cmp-dir[data-direction="{direction}"] input[data-cmp-pick="paper"]').count()
                assert count == 1, f"{direction} paper-control count {count}"
            checks.append("Each module retains one paper file control（0/0/1 no longer occurs）")
            paper_file = data_dir / "browser_paper.pdf"
            paper_file.write_bytes(paper_pdf())
            fidelity_paper = page.locator('article.cmp-dir[data-direction="fidelity"] [data-slot="paper"] label.cmp-pick')
            with page.expect_file_chooser() as chooser_info:
                fidelity_paper.click()
            chooser_info.value.set_files(str(paper_file))
            page.wait_for_selector('[data-cmp-action="upload"]')
            page.click('[data-cmp-action="upload"]')
            page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=45000)
            for direction in ("fidelity", "effectiveness", "novelty"):
                count = page.locator(f'article.cmp-dir[data-direction="{direction}"] input[data-cmp-pick="paper"]').count()
                assert count == 1, f"After upload {direction} control count {count}"
            checks.append("Fidelity opens the picker and uploads; all three paper controls remain")
            page.screenshot(path=str(REPORT / "06_three_directions.png"), full_page=True)

            # 13. Explicit credential ready while the service default is missing:
            #     the summary must follow the selection actually in use.
            api.terminate()
            api.wait(timeout=10)
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(api.pid)], capture_output=True)
            env_defaults_off = env.copy()
            for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "FIDELITY_BASE_URL", "EFFECTIVENESS_BASE_URL"):
                env_defaults_off[name] = ""
            api = start_api(env_defaults_off)
            spawned.append(api)
            wait_http(f"{API_BASE}/api/model-settings")
            page.reload(wait_until="networkidle")
            page.click('button[data-page="home"]')
            page.click('[data-action="upload"]')
            page.wait_for_selector(".composer-page")
            page.locator('[data-cmp-toggle="effectiveness"]').check()
            page.wait_for_selector('[data-cmp-cred="effectiveness.llm"]')
            page.set_input_files('input[data-cmp-pick="paper"]', str(paper_file))
            page.wait_for_selector('[data-cmp-action="upload"]')
            page.click('[data-cmp-action="upload"]')
            page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=45000)
            page.select_option('[data-cmp-cred="effectiveness.llm"]', label="Personal quota")
            page.fill('[data-cmp-model="effectiveness.llm"]', "model-eff-y")
            # Check readiness directly on the effectiveness card rather than obsolete summary text.
            page.wait_for_selector('article.cmp-dir[data-direction="effectiveness"] .cmp-dir-state.is-ready', timeout=30000)
            rail = page.inner_text(".cmp-model-rail")
            assert "Configured" in rail, rail
            body = page.inner_text(".composer-shell")
            assert "Some modules have missing model settings" not in body, body
            assert "Use service defaults with missing environment variables" not in body, body
            checks.append("Ready explicit credentials do not inspect unused defaults in summary warnings")
            default_cred = page.locator('[data-cmp-cred="effectiveness.llm"]')
            default_cred.select_option(label="Use service defaults (environment variables)")
            page.wait_for_selector("text=Use service defaults with missing environment variables", timeout=30000)
            assert "Idea Effectiveness" in page.inner_text(".cmp-card"), page.inner_text(".cmp-card")
            checks.append("Missing service defaults identify the affected module")
            page.screenshot(path=str(REPORT / "05_summary.png"), full_page=True)

            browser.close()
        log("\nAcceptance passed：")
        for line in checks:
            log(" [OK] " + line)
        (REPORT / "browser_checks.json").write_text(json.dumps({"checks": checks, "requests": recorded}, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        for process in (vite, api):
            try:
                process.terminate()
                process.wait(timeout=10)
            except Exception:
                pass
            # npm.cmd spawns a node child; kill the whole tree on Windows.
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
        recorder.close()
        try:
            vite_config.unlink()
        except OSError:
            pass
        # Stop only process trees created by this script; never infer ownership from ports alone.
        stop_own(*spawned)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "integration"))
    main()
