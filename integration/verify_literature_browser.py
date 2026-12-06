"""Browser acceptance for the literature-service settings, run with real Vite + real API.

All scholarly probe requests are answered by a local fake endpoint via the
RESEARCH_EVA_LIT_PROBE_URLS loopback-only override; no real scholarly API and
no LLM is contacted.  Keys used here are synthetic.

Run:  python verify_literature_browser.py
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
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The driver needs Playwright, the API child needs the project packages; they
# may live in different interpreters, so the API python can be overridden.
PY = os.environ.get("RESEARCH_EVA_VERIFY_PY") or sys.executable
REPORT = Path(__file__).resolve().parent / "verification_literature_browser"
REPORT.mkdir(exist_ok=True)

KEY_OA = "SYNTH-LIT-OPENALEX-77"
KEY_S2 = "SYNTH-LIT-S2-88"
EMAIL = "lit-browser@example.org"

API_PORT = 8023
ADMIN_PORT = 8015
VITE_PORT = 5178
API_BASE = f"http://127.0.0.1:{API_PORT}"
PAGE_BASE = f"http://127.0.0.1:{VITE_PORT}/plan5/"

ATOM = '''<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>arXiv</title><entry><id>http://arxiv.org/abs/2401.00001v1</id><title>Synthetic</title><published>2024-01-01T00:00:00Z</published></entry></feed>'''


def log(message):
    # Console encoding may be restricted (e.g., GBK code page）：replace unencodable characters without affecting saved verification results.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    try:
        print(message, flush=True)
    except UnicodeEncodeError:
        print(str(message).encode("ascii", "replace").decode("ascii"), flush=True)


class FakeScholarly:
    """Fixed-behavior stand-in for the four scholarly endpoints."""

    def __init__(self):
        self.hits = []
        self.lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                with outer.lock:
                    outer.hits.append(self.path)
                if self.path.startswith("/openalex"):
                    body = json.dumps({"results": [{"id": "w1"}]}).encode()
                    status = 200
                elif self.path.startswith("/s2"):
                    body = json.dumps({"message": "rate limited"}).encode()
                    status = 429
                elif self.path.startswith("/arxiv"):
                    body = ATOM.encode()
                    status = 200
                else:
                    body = json.dumps({"error": "bad key"}).encode()
                    status = 401
                self.send_response(status)
                self.send_header("Content-Type", "application/xml" if self.path.startswith("/arxiv") else "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def wait_http(url, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"Service not ready：{url}")


def port_free(port):
    with socket.socket() as probe:
        probe.settimeout(0.4)
        return probe.connect_ex(("127.0.0.1", port)) != 0


def stop_own(*processes):
    """Only ever kill process trees this script started itself."""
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


def main():
    for port in (API_PORT, ADMIN_PORT, VITE_PORT):
        if not port_free(port):
            raise RuntimeError(
                f"Port {port} is occupied; isolated verification cannot proceed. This script never stops processes it did not start："
                f"First use scripts\\stop.ps1 to stop this project session, or use "
                f"`netstat -ano | findstr :{port}` to identify and handle the owner before retrying."
            )
    vite_config = ROOT / "frontend" / "vite.browser-test.config.mjs"
    vite_config.write_text(
        "import { defineConfig } from 'vite';\n"
        f"export default defineConfig({{ root: {json.dumps(str(ROOT / 'frontend').replace(chr(92), '/'))},"
        f" server: {{ host: '127.0.0.1', port: {VITE_PORT}, strictPort: true,"
        f" proxy: {{ '/api': {{ target: {json.dumps(API_BASE)}, changeOrigin: true }} }} }} }});\n",
        encoding="utf-8",
    )
    fake = FakeScholarly()
    data_dir = Path(tempfile.mkdtemp(prefix="eva-lit-browser-"))
    env = os.environ.copy()
    env.update({
        "RESEARCH_EVA_DATA": str(data_dir),
        "RESEARCH_EVA_ADMIN_PORT": str(ADMIN_PORT),
        "RESEARCH_EVA_ADMIN_ORIGINS": f"http://127.0.0.1:{VITE_PORT},http://localhost:{VITE_PORT}",
        "RESEARCH_EVA_LIT_PROBE_URLS": json.dumps({
            "openalex": fake.base + "/openalex",
            "semantic_scholar": fake.base + "/s2",
            "arxiv": fake.base + "/arxiv",
            "ieee": fake.base + "/ieee",
        }),
        "PYTHONPATH": os.pathsep.join(str(ROOT / name) for name in ("integration", "fidelity/src", "validity/src", "novelty/src")),
        "OPENAI_BASE_URL": "http://127.0.0.1:9", "OPENAI_API_KEY": "unused",
        "FIDELITY_BASE_URL": "http://127.0.0.1:9", "EFFECTIVENESS_BASE_URL": "http://127.0.0.1:9",
        "NOVELTY_QWEN_BASE_URL": "http://127.0.0.1:9", "NOVELTY_QWEN_API_KEY": "unused",
        "NO_PROXY": "127.0.0.1,localhost",
        "HTTP_PROXY": "", "HTTPS_PROXY": "", "ALL_PROXY": "",
    })
    api = subprocess.Popen(
        [PY, "-m", "uvicorn", "research_eva.api:app", "--host", "127.0.0.1", "--port", str(API_PORT), "--log-level", "warning"],
        cwd=ROOT / "integration", env=env, stdout=(REPORT / "api.log").open("ab"), stderr=subprocess.STDOUT,
    )
    vite = subprocess.Popen(
        ["npm.cmd", "run", "dev", "--", "--config", str(vite_config), "--port", str(VITE_PORT), "--strictPort"],
        cwd=ROOT / "frontend", stdout=(REPORT / "vite.log").open("wb"), stderr=subprocess.STDOUT,
    )
    checks = []
    try:
        wait_http(f"{API_BASE}/api/model-settings")
        wait_http(PAGE_BASE)
        log(f"Services started：Vite {VITE_PORT} / API {API_PORT} / mock literature service {fake.base}")

        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on("pageerror", lambda error: log(f"PAGEERROR: {error}"))
            page.goto(PAGE_BASE, wait_until="networkidle")
            page.click("button.top-models")
            page.wait_for_selector(".ms-literature")

            # 1. Defaults: common sources selected,、IEEE disabled, with anonymous-access information.
            card = page.locator(".ms-literature")
            assert card.locator('input[data-lit-source="openalex"]').is_checked()
            assert card.locator('input[data-lit-source="semantic_scholar"]').is_checked()
            assert card.locator('input[data-lit-source="arxiv"]').is_checked()
            assert not card.locator('input[data-lit-source="ieee"]').is_checked()
            assert "Anonymous access" in card.locator('input[data-lit-key="openalex"]').get_attribute("placeholder")
            assert "independent of" in card.inner_text()
            checks.append("Default sources selected;、IEEE disabled by default; anonymous-access note visible")

            # 2. Enable IEEE without Key：saving is rejected without partial changes.
            card.locator('input[data-lit-source="ieee"]').check()
            card.locator('input[data-lit-key="openalex"]').fill(KEY_OA)
            card.locator('input[data-lit-field="unpaywall_email"]').fill(EMAIL)
            card.locator('input[data-lit-field="start_year"]').fill("2019")
            card.locator('input[data-lit-field="end_year"]').fill("2024")
            page.click('[data-ms-action="lit-save"]')
            page.wait_for_selector("text=IEEE API Key", timeout=10000)
            checks.append("Enable IEEE missing Key is rejected with a specific message")

            # 3. Close IEEE saving succeeds after disabling it;；Key is not echoed.
            card.locator('input[data-lit-source="ieee"]').uncheck()
            page.click('[data-ms-action="lit-save"]')
            try:
                page.wait_for_selector("text=Literature service settings saved", timeout=10000)
            except Exception:
                page.screenshot(path=str(REPORT / "debug_save.png"), full_page=True)
                log("SAVE DEBUG: " + page.locator(".ms-page").inner_text()[:1500])
                raise
            assert page.locator('input[data-lit-key="openalex"]').input_value() == ""
            assert "Configured" in card.locator(".ms-lit-key:has-text('OpenAlex')").inner_text()
            assert "Configuration complete · Connectivity not checked" in card.locator(".cmp-card-head").inner_text()
            checks.append("Save succeeds and Key is not echoed; status is Configured · Connectivity not checked”")

            # 4. Connectivity check against local mock endpoints）：distinguishes source statuses and partial coverage;、Unpaywall not verified.
            page.click('[data-ms-action="lit-check"]')
            page.wait_for_selector(".ms-lit-result", timeout=20000)
            result = card.locator(".ms-lit-result").inner_text()
            assert "Checked at" in result
            assert "Accessible" in result and "Rate limited" in result
            assert "coverage" in result  # partial warning
            assert "Unpaywall" in result and "not independently verified" in result
            assert "does not guarantee sufficient full texts" in result
            checks.append("Results show source status (accessible/rate limited），partial coverage and Unpaywall unverified status are shown")
            page.screenshot(path=str(REPORT / "01_literature_check.png"), full_page=True)

            # 5. Refresh preserves checks; changed settings invalidate old results.
            page.reload(wait_until="networkidle")
            page.click("button.top-models")
            page.wait_for_selector(".ms-lit-result")
            page.locator('input[data-lit-field="start_year"]').fill("2020")
            page.click('[data-ms-action="lit-save"]')
            page.wait_for_selector("text=Literature service settings saved", timeout=10000)
            page.wait_for_selector(".ms-literature .cmp-card-head:has-text('Connectivity not checked')", timeout=10000)
            checks.append("Configuration changes invalidate prior checks immediately")
            # Restore a valid check for the task-composer summary.
            page.click('[data-ms-action="lit-check"]')
            page.wait_for_selector(".ms-lit-result", timeout=20000)

            # 6. Page、storage and read-only interfaces contain no keys.
            blob = page.evaluate("() => JSON.stringify({l: {...localStorage}, s: {...sessionStorage}, h: document.documentElement.outerHTML})")
            assert KEY_OA not in blob and KEY_S2 not in blob, "Literature key exposed in browser"
            settings = json.loads(urllib.request.urlopen(f"{API_BASE}/api/model-settings").read())
            assert KEY_OA not in json.dumps(settings, ensure_ascii=False)
            checks.append("Page, storage, and read-only API contain no literature keys")

            # 7. Narrow-screen layout is usable.
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(300)
            overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
            assert overflow <= 2, f"Narrow-screen horizontal overflow {overflow}px"
            page.screenshot(path=str(REPORT / "02_literature_mobile.png"), full_page=True)
            checks.append("Narrow screen（390px）has no literature-card horizontal overflow")

            # 8. Build mode shows literature settings and configuration link; reuse mode hides them.
            page.set_viewport_size({"width": 1440, "height": 1000})
            page.click('button[data-page="home"]')
            page.click('[data-action="upload"]')
            page.wait_for_selector(".composer-page")
            page.locator('[data-cmp-toggle="novelty"]').check()
            page.wait_for_selector('[data-cmp-novelty-mode="build"]')
            page.click('[data-cmp-novelty-mode="build"]')
            page.wait_for_selector(".cmp-lit-rail")
            rail = page.locator(".cmp-lit-rail").inner_text()
            assert "OpenAlex" in rail and "2020" in rail and "Email configured" in rail
            assert "Check passed" in rail or "Partially passed" in rail
            assert "Configuration complete ≠ Check passed ≠ actual construction completed" in rail
            page.screenshot(path=str(REPORT / "03_composer_literature.png"), full_page=True)
            # Configuration entry is discoverable and navigable.
            page.locator('.cmp-lit-rail [data-page="models"]').click()
            page.wait_for_selector(".ms-literature")
            checks.append("Build summary shows sources,/Years/Email/check status and a working configuration link")

            # 9. Reuse mode has no literature-service requirement.
            page.click('button[data-page="home"]')
            page.click('[data-action="upload"]')
            page.wait_for_selector(".composer-page")
            page.locator('[data-cmp-toggle="novelty"]').check()
            page.wait_for_selector('[data-cmp-novelty-mode="reuse"]')
            assert page.locator(".cmp-lit-rail").count() == 0
            checks.append("Reuse mode hides the literature-services card")

            browser.close()
        log("All checks passed：\n" + "\n".join(f"  [OK] {item}" for item in checks))
    finally:
        # Save reports in finally：so results survive console-output failures.
        with (REPORT / "checks.txt").open("w", encoding="utf-8") as out:
            out.write("\n".join(checks))
        # Stop only process trees created by this script; never infer ownership from ports alone.
        stop_own(api, vite)
        fake.close()
        (ROOT / "frontend" / "vite.browser-test.config.mjs").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
