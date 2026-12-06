"""Browser acceptance for the novelty space-construction idea source (v8).

Run against the real Vite dev server and the real FastAPI process with an
isolated data directory.  No real model call is made: the recorder endpoint is
only there so service-default model profiles resolve.  This check covers the
creation page and the workbench: idea-source switching, hidden-field rules,
stale-value handling, submit payload consistency and persisted workbench
configuration.

Run:  python verify_idea_source_browser.py
"""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
REPORT = Path(__file__).resolve().parent / "verification_v8_idea_source"
REPORT.mkdir(exist_ok=True)

API_PORT = 8022
ADMIN_PORT = 8014
VITE_PORT = 5177
API_BASE = f"http://127.0.0.1:{API_PORT}"
ADMIN_BASE = f"http://127.0.0.1:{ADMIN_PORT}"
PAGE_BASE = f"http://127.0.0.1:{VITE_PORT}/plan5/"

results = []


def log(message):
    print(message, flush=True)


def record(name, ok, detail=""):
    results.append({"check": name, "ok": bool(ok), "detail": detail})
    log(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


class Recorder(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible endpoint; this acceptance never needs a model reply."""

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            body = json.dumps({"data": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"{}")

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        body = json.dumps({"error": {"message": "recorder: no model replies in UI acceptance"}}).encode()
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def port_free(port):
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0


def wait_http(url, timeout=40):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib_request(url) as response:
                if response.status < 500:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"Service readiness timed out：{url}")


def urllib_request(url):
    import urllib.request

    return urllib.request.urlopen(url, timeout=5)


def paper_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("paper.pdf", b"%PDF-1.4\n% synthetic interface sample, not a real paper\n")
    return buffer.getvalue()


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
    server = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
    recorder_port = server.server_address[1]
    data_dir = Path(tempfile.mkdtemp(prefix="eva-idea-source-"))
    env = os.environ.copy()
    env.update({
        "RESEARCH_EVA_DATA": str(data_dir),
        "RESEARCH_EVA_ADMIN_PORT": str(ADMIN_PORT),
        "PYTHONPATH": os.pathsep.join(str(ROOT / name) for name in ("integration", "fidelity/src", "validity/src", "novelty/src")),
        "OPENAI_BASE_URL": f"http://127.0.0.1:{recorder_port}/v1",
        "OPENAI_API_KEY": "SYNTH-IDEA-SOURCE-44",
        "NOVELTY_QWEN_BASE_URL": f"http://127.0.0.1:{recorder_port}/v1",
        "NOVELTY_QWEN_API_KEY": "SYNTH-IDEA-SOURCE-44",
        "NO_PROXY": "127.0.0.1,localhost",
        "HTTP_PROXY": "", "HTTPS_PROXY": "", "ALL_PROXY": "",
    })
    api = subprocess.Popen(
        [PY, "-m", "uvicorn", "research_eva.api:app", "--host", "127.0.0.1", "--port", str(API_PORT), "--log-level", "warning"],
        cwd=ROOT / "integration", env=env, stdout=(REPORT / "api.log").open("wb"), stderr=subprocess.STDOUT,
    )
    vite = subprocess.Popen(
        ["npm.cmd", "run", "dev", "--", "--config", str(vite_config), "--port", str(VITE_PORT), "--strictPort"],
        cwd=ROOT / "frontend", stdout=(REPORT / "vite.log").open("wb"), stderr=subprocess.STDOUT,
    )
    try:
        wait_http(f"{API_BASE}/api/model-settings")
        wait_http(PAGE_BASE)
        log(f"Services started：Vite {VITE_PORT} / API {API_PORT} / recorder {recorder_port}")
        run_checks(data_dir)
    finally:
        import psutil

        # npm.cmd spawns a node child; kill the whole tree or the pipe stays open.
        for process in (vite, api):
            try:
                parent = psutil.Process(process.pid)
                for child in parent.children(recursive=True):
                    child.kill()
                parent.kill()
            except psutil.Error:
                pass
        try:
            server.shutdown()
        except Exception:
            pass
        vite_config.unlink(missing_ok=True)
        (REPORT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = [item for item in results if not item["ok"]]
    log(f"Complete：{len(results) - len(failed)}/{len(results)} checks passed; report directory {REPORT}")
    if failed:
        raise SystemExit(1)


def run_checks(data_dir):
    from playwright.sync_api import sync_playwright

    zip_path = REPORT / "materials.zip"
    zip_path.write_bytes(paper_zip())

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.set_default_timeout(30000)
        page.on("pageerror", lambda error: log(f"PAGEERROR: {error}"))
        captured = []

        def capture(request):
            # Capture only task-creation JSON requests；multipart uploads without a JSON body are ignored.
            if request.method == "POST" and request.url.endswith("/api/evaluations"):
                try:
                    captured.append(json.loads(request.post_data or "{}"))
                except (TypeError, ValueError):
                    pass

        page.on("request", capture)
        page.goto(PAGE_BASE, wait_until="load")
        page.wait_for_selector(".composer-shell")

        # Task name and material import.
        page.fill("[data-cmp-name]", "idea source browser acceptance")
        page.set_input_files('input[data-cmp-pick="__import"]', str(zip_path))
        page.wait_for_selector('.cmp-upload[data-phase="ready"]', timeout=45000)
        record("Archive imported and scanned", True)

        # Select novelty; reuse of a frozen landscape is the default.
        page.check('input[data-cmp-toggle="novelty"]')
        page.wait_for_selector('.cmp-mat[data-slot="space"]')
        record("Reuse mode shows the uploaded landscape input", page.is_visible('.cmp-mat[data-slot="space"]'))
        record("Reuse mode hides idea source options", not page.is_visible('[data-cmp-novelty-idea-source="paper"]'))
        record("Reuse mode hides manual idea fields", not page.is_visible('[data-cmp-field="novelty.idea.problem_text"]'))

        # Switch to build mode: show idea source options, defaulting to paper extraction.
        page.click('[data-cmp-novelty-mode="build"]')
        page.wait_for_selector('[data-cmp-novelty-idea-source="paper"]')
        record("Build mode shows idea source options", page.is_visible('[data-cmp-novelty-idea-source="paper"]'))
        record("New interface defaults to paper extraction", "is-active" in (page.get_attribute('[data-cmp-novelty-idea-source="paper"]', "class") or ""))
        record("Paper-extraction path shows the paper input", page.is_visible('.cmp-mat[data-slot="paper"]'))
        record("Paper-extraction path hides manual idea fields", not page.is_visible('[data-cmp-field="novelty.idea.problem_text"]'))
        record("Paper-extraction path explains automatic extraction", page.is_visible("text=extract a unique main contribution pair"))
        page.screenshot(path=str(REPORT / "1-build-paper-extraction.png"), full_page=True)

        # When the evaluation target is idea the seed-paper input remains visible.
        page.click('[data-cmp-novelty-input="idea"]')
        page.wait_for_timeout(200)
        record("When the evaluation target is idea the seed-paper input remains visible", page.is_visible('.cmp-mat[data-slot="paper"]'))
        record("When the evaluation target is idea manual idea fields remain hidden", not page.is_visible('[data-cmp-field="novelty.idea.problem_text"]'))

        # Switch to manual input：idea fields appear and paper input disappears.
        page.click('[data-cmp-novelty-idea-source="manual"]')
        page.wait_for_selector('[data-cmp-field="novelty.idea.problem_text"]')
        record("Manual path shows problem and solution fields", page.is_visible('[data-cmp-field="novelty.idea.problem_text"]') and page.is_visible('[data-cmp-field="novelty.idea.solution_text"]'))
        record("Manual path hides the paper input", not page.is_visible('.cmp-mat[data-slot="paper"]'))
        page.fill('[data-cmp-field="novelty.idea.problem_text"]', "Old manual problem (must not be submitted）")
        page.fill('[data-cmp-field="novelty.idea.solution_text"]', "Old manual solution (must not be submitted）")
        page.screenshot(path=str(REPORT / "2-build-manual-idea.png"), full_page=True)

        # Switch back to paper extraction; hidden stale values must not be submitted.
        page.click('[data-cmp-novelty-idea-source="paper"]')
        page.wait_for_timeout(200)
        record("Returning to paper extraction hides manual fields", not page.is_visible('[data-cmp-field="novelty.idea.problem_text"]'))

        # Enter a domain, save the task, and capture its request payload。
        page.fill('[data-cmp-field="novelty.domain"]', "Sample area: few-shot classification")
        captured.clear()
        page.click('[data-cmp-action="save"]')
        page.wait_for_selector("text=Task saved to the task center", timeout=45000)
        page.wait_for_timeout(500)
        payload = captured[-1]["options"]["modules"]["novelty"] if captured else {}
        record("Creation request includes idea_source=paper", payload.get("idea_source") == "paper", json.dumps(payload, ensure_ascii=False)[:300])
        record("Paper-extraction request has empty manual idea value", payload.get("idea", {}).get("problem_text", "x") == "" and payload.get("idea", {}).get("solution_text", "x") == "")
        record("Creation request retains domain and literature-count settings", payload.get("domain") == "Sample area: few-shot classification" and payload.get("min_papers") == 10)

        # Open the workspace and inspect intake configuration form.
        page.wait_for_selector("[data-task-id]")
        page.click("[data-task-id]")
        page.wait_for_selector("text=Materials and module selection", timeout=30000)
        page.click('button[data-stage="intake"]')
        page.wait_for_selector('[data-module-field="novelty.idea_source"]')
        record("Workspace shows idea source selection", page.is_visible('[data-module-field="novelty.idea_source"]'))
        record("Workspace restores paper-extraction source", page.input_value('[data-module-field="novelty.idea_source"]') == "paper")
        record("Paper-extraction workspace requires no manual idea", not page.is_visible('[data-module-field="novelty.idea.problem_text"]'))
        page.screenshot(path=str(REPORT / "3-workbench-paper-extraction.png"), full_page=True)

        # Switch the workspace to manual input and save.
        page.select_option('[data-module-field="novelty.idea_source"]', "manual")
        page.wait_for_selector('[data-module-field="novelty.idea.problem_text"]')
        record("Workspace mode switch shows manual fields", page.is_visible('[data-module-field="novelty.idea.problem_text"]'))
        page.select_option('[data-module-field="novelty.input"]', "idea")
        page.fill('[data-module-field="novelty.idea.problem_text"]', "Problem entered in the workspace")
        page.fill('[data-module-field="novelty.idea.solution_text"]', "Solution entered in the workspace")
        page.click("[data-save-configuration]")
        page.wait_for_selector("text=Configuration saved", timeout=30000)
        page.wait_for_timeout(800)
        page.click('button[data-stage="intake"]')
        page.wait_for_selector('[data-module-field="novelty.idea_source"]')
        record("Workspace restores saved source as manual", page.input_value('[data-module-field="novelty.idea_source"]') == "manual")
        record("Workspace manual path no longer requires a paper", "Missing paper" not in page.inner_text("section.result-stack"))
        page.screenshot(path=str(REPORT / "4-workbench-manual-saved.png"), full_page=True)

        # Verify saved values through the server.
        task_id = page.evaluate("() => fetch('/api/evaluations').then(r => r.json()).then(list => list.items?.[0]?.id)")
        config = json.loads(urllib_request(f"{API_BASE}/api/evaluations/{task_id}").read())["config"]["novelty"]
        record("Server configuration idea_source=manual retains manual idea", config.get("idea_source") == "manual" and config.get("idea", {}).get("problem_text") == "Problem entered in the workspace")
        record("Server configuration retains build mode and assessment input idea", config.get("mode") == "build" and config.get("input") == "idea")

        browser.close()


if __name__ == "__main__":
    main()
