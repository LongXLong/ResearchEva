"""Acceptance: per-direction model credentials and real launch binding.

Every model request in this file goes to a local recorder endpoint with
synthetic keys.  The recorder stores only the model name and a credential
label derived from the Authorization header; it never prints a key.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from research_eva import admin_api, credentials, model_config, storage as s, runs as r
from research_eva import module_worker
from research_eva.api import app
from sample_contracts import settings_all
from test_integration import archive

KEY_A = "SYNTH-CRED-A-0001"
KEY_B = "SYNTH-CRED-B-0002"
KEY_C = "SYNTH-CRED-C-0003"
KEY_D = "SYNTH-CRED-D-0004"
ENV_KEY = "SYNTH-ENV-FALLBACK-05"


def paper_pdf():
    """A paper long enough for the effectiveness PDF gate, with no model calls."""
    import fitz
    document = fitz.open()
    sentences = [
        "LOCAL RECORDER ACCEPTANCE PAPER. This document is synthetic and only exercises the local pipeline.",
        "We study whether a modular research agent can be evaluated on three independent dimensions.",
        "The method splits work into fidelity, effectiveness and novelty modules with separate model settings.",
        "Each module receives its own credential reference and model name at task creation time.",
        "Experiments compare module outputs against a frozen reference implementation of the same program.",
        "The reference implementation adds two numbers and reports the result with a fixed contract.",
        "We measure agreement between the generated explanation and the executed reference behaviour.",
        "Verification requirements are derived from the paper claims and checked against the code root.",
        "Novelty is assessed by building a taxonomy over the cited literature and matching the proposal.",
        "All requests in this acceptance run target a local recorder endpoint with synthetic credentials.",
    ]
    for index in range(10):
        page = document.new_page()
        for line in range(18):
            text = sentences[(index + line) % len(sentences)]
            page.insert_text((40, 50 + line * 32), f"{index}.{line} {text}"[:150], fontsize=10)
    data = document.tobytes()
    document.close()
    return data


class Recorder:
    """Local OpenAI-compatible endpoint that only records label + model.

    It also serves GET /models: each synthetic key label can be configured with
    its own catalog (or an HTTP status / raw body) so discovery behaviour is
    verified per connection, the way the real gateway would respond.
    """

    def __init__(self):
        self.rows = []
        self.lock = threading.Lock()
        # label -> list of model ids, or an int status, or a raw string body.
        self.catalog = {}
        self.catalog_delay = 0.0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("content-length", "0") or 0)
                body = self.rfile.read(length) if length else b"{}"
                try:
                    payload = json.loads(body or b"{}")
                except ValueError:
                    payload = {}
                auth = self.headers.get("Authorization", "")
                outer.record(auth, payload.get("model", ""), self.path)
                if str(payload.get("model", "")).startswith("probe"):
                    data = json.dumps({
                        "id": "probe", "object": "chat.completion", "model": payload.get("model"),
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": "ok"}}],
                    }).encode()
                    self.send_response(200)
                else:
                    data = json.dumps({"error": {"message": "local recorder: request observed"}}).encode()
                    self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                auth = self.headers.get("Authorization", "")
                if outer.catalog_delay:
                    time.sleep(outer.catalog_delay)
                if not self.path.endswith("/models"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                label = outer.label_of(auth)
                outer.record(auth, "", self.path)
                config = outer.catalog.get(label, [])
                if isinstance(config, int):
                    data = json.dumps({"error": {"message": f"catalog status {config}"}}).encode()
                    self.send_response(config)
                elif isinstance(config, str):
                    data = config.encode()
                    self.send_response(200)
                else:
                    data = json.dumps({"object": "list", "data": [{"id": model} for model in config]}).encode()
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}/v1"

    def label_of(self, auth):
        for key, name in ((KEY_A, "A"), (KEY_B, "B"), (KEY_C, "C"), (KEY_D, "D"), (ENV_KEY, "ENV")):
            if auth == f"Bearer {key}":
                return name
        return "none"

    def record(self, auth, model, path):
        label = self.label_of(auth)
        with self.lock:
            self.rows.append({"key_label": label, "model": model, "path": path})

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class TrickyServer:
    """Endpoint variants that look successful but must not count as a model reply."""

    def __init__(self, mode):
        self.mode = mode
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("content-length", "0") or 0)
                if length:
                    self.rfile.read(length)
                if outer.mode == "redirect":
                    self.send_response(302)
                    self.send_header("Location", "/v1/other")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if outer.mode == "nocontent":
                    self.send_response(204)
                    self.end_headers()
                    return
                if outer.mode == "empty":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if outer.mode == "reasoning":
                    body = json.dumps({
                        "id": "r", "object": "chat.completion", "model": "probe-x",
                        "choices": [{"index": 0, "finish_reason": "length",
                                     "message": {"role": "assistant", "content": "",
                                                 "reasoning_content": "The user wants the word ok"}}],
                    }).encode()
                elif outer.mode == "delta-reasoning":
                    body = json.dumps({
                        "id": "r", "object": "chat.completion.chunk", "model": "probe-x",
                        "choices": [{"index": 0, "delta": {"reasoning_content": "thinking"}, "finish_reason": None}],
                    }).encode()
                else:
                    body = json.dumps({"ok": True, "model": "probe-x"}).encode()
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


class ModelCredentialTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old = s.DATA
        s.DATA = Path(self.temp.name)
        self.old_admin_port = os.environ.get("RESEARCH_EVA_ADMIN_PORT")
        os.environ["RESEARCH_EVA_ADMIN_PORT"] = "0"
        self.client = TestClient(app)
        self.client.__enter__()
        self.admin = TestClient(admin_api.app)
        self.admin.__enter__()
        token_response = self.admin.get("/api/admin/model-settings/token")
        self.assertEqual(token_response.status_code, 200, token_response.text)
        self.token = token_response.json()["token"]
        self.admin_headers = {admin_api.TOKEN_HEADER: self.token}
        self.recorder = Recorder()
        self.env = {
            "OPENAI_API_KEY": ENV_KEY,
            "OPENAI_BASE_URL": self.recorder.base,
            "FIDELITY_BASE_URL": self.recorder.base,
            "EFFECTIVENESS_BASE_URL": self.recorder.base,
            "NOVELTY_QWEN_BASE_URL": self.recorder.base,
            "NOVELTY_QWEN_API_KEY": ENV_KEY,
            "FIDELITY_LLM_MAX_RETRIES": "0",
            "EFFECTIVENESS_MAX_RETRIES": "0",
            "EFFECTIVENESS_REQUEST_TIMEOUT": "5",
            "NOVELTY_GRAPH_LLM_RETRIES": "0",
            "NO_PROXY": "127.0.0.1,localhost",
            "HTTP_PROXY": "",
            "HTTPS_PROXY": "",
            "ALL_PROXY": "",
        }
        for name, value in self.env.items():
            os.environ[name] = value

    def tearDown(self):
        self.admin.__exit__(None, None, None)
        self.client.__exit__(None, None, None)
        self.recorder.close()
        for name in self.env:
            os.environ.pop(name, None)
        if self.old_admin_port is None:
            os.environ.pop("RESEARCH_EVA_ADMIN_PORT", None)
        else:
            os.environ["RESEARCH_EVA_ADMIN_PORT"] = self.old_admin_port
        s.DATA = self.old
        self.temp.cleanup()

    # ------------------------------------------------------------------ helpers
    def admin_post(self, path, body):
        return self.admin.post(path, json=body, headers=self.admin_headers)

    def admin_patch(self, path, body):
        return self.admin.patch(path, json=body, headers=self.admin_headers)

    def admin_put(self, path, body):
        return self.admin.put(path, json=body, headers=self.admin_headers)

    def credential(self, name, key, base=None):
        response = self.admin_post("/api/admin/model-settings/credentials", {
            "name": name, "base_url": base or self.recorder.base, "api_key": key,
            "models": "probe-model",
        })
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["credential"]["id"]

    def create_task(self, modules):
        upload = self.client.post("/api/packages/upload", files={"archive": ("t.zip", archive({
            "paper.pdf": paper_pdf(),
            "proposal.md": "# SAMPLE",
            "repo/main.py": "def add(a,b):\n    return a+b\n",
        }))})
        self.assertEqual(upload.status_code, 200, upload.text)
        created = self.client.post("/api/evaluations", json={
            "package_path": upload.json()["package_path"],
            "options": {"modules": modules},
            "input_overrides": {"paper": "paper.pdf", "proposal": "proposal.md", "code_root": "repo"},
        })
        self.assertEqual(created.status_code, 200, created.text)
        return created.json()["id"]

    def wait(self, tid, module=None, timeout=90):
        deadline = time.time() + timeout
        while time.time() < deadline:
            payload = self.client.get(f"/api/evaluations/{tid}/progress").json()
            active = [x for x in payload.get("runs", []) if x["status"] in {"queued", "running"} and (not module or x["module"] == module)]
            if not active:
                return payload
            time.sleep(0.2)
        raise AssertionError("module run did not finish in time")

    def start(self, tid, module):
        response = self.client.post(f"/api/evaluations/{tid}/modules/{module}/start", json={"rerun": True})
        return response

    # ------------------------------------------------------- credential storage
    def test_store_two_keys_same_address_and_no_plaintext(self):
        first = self.credential("Lab gateway", KEY_A)
        second = self.credential("Personal quota", KEY_B)
        listed = self.client.get("/api/model-settings").json()["credentials"]
        self.assertEqual([item["name"] for item in listed], ["Lab gateway", "Personal quota"])
        self.assertTrue(all(item["key_set"] for item in listed))
        for key in (KEY_A, KEY_B):
            self.assertNotIn(key, json.dumps(listed, ensure_ascii=False))
            self.assertNotIn(key, json.dumps(self.admin.get("/api/admin/model-settings/health").json()))
        # The key is sealed at rest: the raw database bytes carry no plaintext.
        database = (s.DATA / "tasks.sqlite3")
        self.assertTrue(database.is_file())
        raw = database.read_bytes()
        for key in (KEY_A, KEY_B):
            self.assertNotIn(key.encode(), raw)
        self.assertEqual(credentials.secret_of(first), KEY_A)
        self.assertEqual(credentials.secret_of(second), KEY_B)

        # Editing the name with an empty key keeps the stored secret usable.
        renamed = self.admin_patch(f"/api/admin/model-settings/credentials/{first}", {"name": "Lab gateway (renamed)"})
        self.assertEqual(renamed.status_code, 200, renamed.text)
        self.assertNotIn(KEY_A, renamed.text)
        self.assertEqual(credentials.secret_of(first), KEY_A)
        listed = self.client.get("/api/model-settings").json()["credentials"]
        self.assertEqual(listed[0]["name"], "Lab gateway (renamed)")
        # A duplicate name is refused, and deactivation is visible.
        duplicate = self.admin_post("/api/admin/model-settings/credentials", {"name": "Personal quota", "base_url": self.recorder.base, "api_key": KEY_C})
        self.assertEqual(duplicate.status_code, 400)
        disabled = self.admin_patch(f"/api/admin/model-settings/credentials/{second}", {"active": False})
        self.assertFalse(disabled.json()["credential"]["active"])

    def test_defaults_roundtrip(self):
        cid = self.credential("Default credential", KEY_A)
        saved = self.admin_put("/api/admin/model-settings/defaults", {
            "fidelity": {"credential_id": cid, "model": "default-fid"},
            "novelty.reasoning": {"credential_id": cid, "model": "default-nov"},
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        defaults = self.client.get("/api/model-settings").json()["defaults"]
        self.assertEqual(defaults["fidelity"], {"credential_id": cid, "model": "default-fid"})
        self.assertEqual(defaults["novelty.reasoning"]["model"], "default-nov")
        self.assertEqual(defaults["effectiveness"], {"credential_id": "", "model": ""})
        missing_model = self.admin_put("/api/admin/model-settings/defaults", {"fidelity": {"credential_id": cid, "model": ""}})
        self.assertEqual(missing_model.status_code, 400)
        # A service-default address with a hand-typed model is a complete default too.
        service_default = self.admin_put("/api/admin/model-settings/defaults",
                                         {"effectiveness": {"credential_id": "", "model": "service-default-model"}})
        self.assertEqual(service_default.status_code, 200, service_default.text)
        self.assertEqual(service_default.json()["defaults"]["effectiveness"],
                         {"credential_id": "", "model": "service-default-model"})

    # ------------------------------------------------ admin access and test result
    def test_admin_requires_trusted_origin_and_token(self):
        body = {"name": "Cross-site attempt", "base_url": self.recorder.base, "api_key": KEY_C}
        untokened = self.admin.post("/api/admin/model-settings/credentials", json=body)
        self.assertEqual(untokened.status_code, 403, untokened.text)
        wrong = self.admin.post("/api/admin/model-settings/credentials", json=body,
                                headers={admin_api.TOKEN_HEADER: "not-the-token"})
        self.assertEqual(wrong.status_code, 403, wrong.text)
        foreign = self.admin.get("/api/admin/model-settings/token", headers={"Origin": "https://evil.example"})
        self.assertEqual(foreign.status_code, 403, foreign.text)
        foreign_write = self.admin.post("/api/admin/model-settings/credentials", json=body,
                                        headers={"Origin": "https://evil.example", **self.admin_headers})
        self.assertEqual(foreign_write.status_code, 403, foreign_write.text)
        rebound = self.admin.get("/api/admin/model-settings/token", headers={"Host": "evil.example"})
        self.assertEqual(rebound.status_code, 403, rebound.text)
        # The trusted page may read the token and then write.
        trusted = self.admin.get("/api/admin/model-settings/token", headers={"Origin": "http://127.0.0.1:5174"})
        self.assertEqual(trusted.status_code, 200, trusted.text)
        allowed = self.admin.post("/api/admin/model-settings/credentials", json={**body, "name": "Trusted page"},
                                  headers={"Origin": "http://127.0.0.1:5174", **self.admin_headers})
        self.assertEqual(allowed.status_code, 200, allowed.text)
        self.assertNotIn(KEY_C, allowed.text)
        # A credential store never contains the management token.
        raw = (s.DATA / "tasks.sqlite3").read_bytes()
        self.assertNotIn(self.token.encode(), raw)

    def test_connection_test_rejects_pseudo_success(self):
        for mode in ("redirect", "nocontent", "empty", "nochoices"):
            tricky = TrickyServer(mode)
            try:
                result = admin_api.probe(tricky.base, KEY_A, "probe-good")
            finally:
                tricky.close()
            self.assertFalse(result["ok"], f"{mode}: {result}")
            self.assertIn("detail", result)
            self.assertNotIn(KEY_A, json.dumps(result))
        cid = self.credential("False-success gateway", KEY_A)
        for mode in ("redirect", "nocontent", "empty", "nochoices"):
            tricky = TrickyServer(mode)
            try:
                changed = self.admin_patch(f"/api/admin/model-settings/credentials/{cid}", {"base_url": tricky.base})
                self.assertEqual(changed.status_code, 200, changed.text)
                response = self.admin_post(f"/api/admin/model-settings/credentials/{cid}/test", {"model": "probe-good"})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertFalse(response.json()["ok"], f"{mode}: {response.text}")
                self.assertIsNone(credentials.lookup_public(cid)["verified"], mode)
            finally:
                tricky.close()

    def test_reasoning_model_reply_counts_as_success(self):
        for mode, keyword in (("reasoning", "reasoning content"), ("delta-reasoning", "streaming reasoning content")):
            tricky = TrickyServer(mode)
            try:
                result = admin_api.probe(tricky.base, KEY_A, "probe-good")
            finally:
                tricky.close()
            self.assertTrue(result["ok"], f"{mode}: {result}")
            self.assertIn(keyword, result["detail"])

    def test_verdict_is_cleared_when_address_key_or_model_changes(self):
        cid = self.credential("Probe results", KEY_A)
        ok = self.admin_post(f"/api/admin/model-settings/credentials/{cid}/test", {"model": "probe-first"})
        self.assertTrue(ok.json()["ok"], ok.text)
        self.assertEqual(credentials.lookup_public(cid)["verified"]["model"], "probe-first")
        # A failing attempt for another model drops the earlier verdict.
        failed = self.admin_post(f"/api/admin/model-settings/credentials/{cid}/test", {"model": "bad-model"})
        self.assertFalse(failed.json()["ok"], failed.text)
        self.assertIsNone(credentials.lookup_public(cid)["verified"])
        retry = self.admin_post(f"/api/admin/model-settings/credentials/{cid}/test", {"model": "probe-second"})
        self.assertTrue(retry.json()["ok"], retry.text)
        self.assertEqual(credentials.lookup_public(cid)["verified"]["model"], "probe-second")
        # Rotating the key invalidates the verdict even for the same model.
        self.admin_patch(f"/api/admin/model-settings/credentials/{cid}", {"api_key": KEY_B})
        self.assertIsNone(credentials.lookup_public(cid)["verified"])
        rotated = self.admin_post(f"/api/admin/model-settings/credentials/{cid}/test", {"model": "probe-second"})
        self.assertTrue(rotated.json()["ok"], rotated.text)
        self.assertEqual(credentials.lookup_public(cid)["verified"]["model"], "probe-second")
        # Changing the address invalidates it as well.
        self.admin_patch(f"/api/admin/model-settings/credentials/{cid}", {"base_url": self.recorder.base + "/other"})
        self.assertIsNone(credentials.lookup_public(cid)["verified"])

    # ------------------------------------------------------- model discovery
    def refresh(self, cid):
        response = self.admin_post(f"/api/admin/model-settings/credentials/{cid}/models/refresh", {})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def add_model(self, cid, model):
        response = self.admin_post(f"/api/admin/model-settings/credentials/{cid}/models", {"model": model})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_catalog_per_key_same_address_independent(self):
        self.recorder.catalog = {
            "A": ["Gw-Luna", "Gw-Luna", "", "gpt-6-sol", "vendor/qwen3-30b"],
            "B": ["model-b-only"],
        }
        cid_a = self.credential("Catalog A", KEY_A)
        cid_b = self.credential("Catalog B", KEY_B)
        first = self.refresh(cid_a)
        second = self.refresh(cid_b)
        self.assertTrue(first["ok"], first)
        self.assertTrue(second["ok"], second)
        self.assertEqual(first["count"], 3, first)
        self.assertEqual(first["models"], ["Gw-Luna", "gpt-6-sol", "vendor/qwen3-30b"])
        self.assertEqual(second["models"], ["model-b-only"])
        catalog_a = credentials.lookup_public(cid_a)["catalog"]
        catalog_b = credentials.lookup_public(cid_b)["catalog"]
        self.assertEqual(catalog_a["status"], "fresh")
        self.assertEqual([item["model"] for item in catalog_a["models"]],
                         ["Gw-Luna", "gpt-6-sol", "vendor/qwen3-30b"])
        self.assertTrue(all(item["source"] == "discovered" for item in catalog_a["models"]))
        self.assertEqual([item["model"] for item in catalog_b["models"]], ["model-b-only"])
        # The browser-safe main service view carries the catalogs too.
        public = {item["id"]: item for item in self.client.get("/api/model-settings").json()["credentials"]}
        self.assertEqual([item["model"] for item in public[cid_a]["catalog"]["models"]],
                         ["Gw-Luna", "gpt-6-sol", "vendor/qwen3-30b"])
        # The service saw each key on the /models path of the shared address.
        list_rows = [row for row in self.recorder.rows if row["path"].endswith("/models")]
        self.assertIn({"key_label": "A", "model": "", "path": "/v1/models"}, list_rows)
        self.assertIn({"key_label": "B", "model": "", "path": "/v1/models"}, list_rows)
        self.assertNotIn(KEY_A, json.dumps(self.client.get("/api/model-settings").json()))

    def test_catalog_error_paths_preserve_previous_models(self):
        self.recorder.catalog = {"C": ["kept-model", "second-model"]}
        cid = self.credential("Invalid catalog", KEY_C)
        self.assertTrue(self.refresh(cid)["ok"])
        previous = [item["model"] for item in credentials.lookup_public(cid)["catalog"]["models"]]
        self.assertEqual(previous, ["kept-model", "second-model"])
        for status, keyword in ((401, "Authentication failed"), (403, "Access denied")):
            self.recorder.catalog["C"] = status
            result = self.refresh(cid)
            self.assertFalse(result["ok"], result)
            self.assertIn(keyword, result["detail"])
            state = credentials.lookup_public(cid)["catalog"]
            self.assertEqual(state["status"], "failed", state)
            self.assertEqual([item["model"] for item in state["models"]], previous)
        # A non-JSON body is an invalid catalog response.
        self.recorder.catalog["C"] = "this is not json at all"
        result = self.refresh(cid)
        self.assertFalse(result["ok"], result)
        self.assertIn("valid model catalog", result["detail"])
        self.assertEqual([item["model"] for item in credentials.lookup_public(cid)["catalog"]["models"]], previous)
        # An empty listing is legitimate and reported as zero models.
        self.recorder.catalog["C"] = []
        result = self.refresh(cid)
        self.assertTrue(result["ok"], result)
        self.assertIn("0 models", result["detail"])
        state = credentials.lookup_public(cid)["catalog"]
        self.assertEqual(state["status"], "fresh")
        self.assertEqual(state["models"], [])

    def test_catalog_timeout_reports_and_keeps_previous(self):
        self.recorder.catalog = {"C": ["before-timeout"]}
        cid = self.credential("Timeout catalog", KEY_C)
        self.assertTrue(self.refresh(cid)["ok"])
        self.recorder.catalog_delay = 2.0
        try:
            with patch.object(admin_api, "CATALOG_TIMEOUT", 0.5):
                result = self.refresh(cid)
        finally:
            self.recorder.catalog_delay = 0.0
        self.assertFalse(result["ok"], result)
        self.assertIn("timed out", result["detail"])
        state = credentials.lookup_public(cid)["catalog"]
        self.assertEqual(state["status"], "failed")
        self.assertEqual([item["model"] for item in state["models"]], ["before-timeout"])

    def test_manual_model_survives_refresh_and_dedupes(self):
        self.recorder.catalog = {"D": ["shared-model", "remote-only"]}
        cid = self.credential("Manual model ", KEY_D)
        self.assertTrue(self.refresh(cid)["ok"])
        added = self.add_model(cid, "hand-typed-model")
        self.assertEqual([item["model"] for item in added["models"]],
                         ["shared-model", "remote-only", "hand-typed-model"])
        # The same ID twice stays one entry.
        added = self.add_model(cid, "hand-typed-model")
        self.assertEqual(len([item for item in added["models"] if item["model"] == "hand-typed-model"]), 1)
        # A later refresh keeps manual entries and replaces discovered ones.
        self.recorder.catalog = {"D": ["fresh-remote", "shared-model"]}
        self.assertTrue(self.refresh(cid)["ok"])
        state = credentials.lookup_public(cid)["catalog"]
        by_model = {item["model"]: item["source"] for item in state["models"]}
        self.assertEqual(by_model, {"shared-model": "discovered", "fresh-remote": "discovered",
                                    "hand-typed-model": "manual"})
        self.assertEqual(state["status"], "fresh")

    def test_catalog_stale_after_key_or_address_change(self):
        self.recorder.catalog = {"A": ["old-listing"], "B": ["new-key-listing"]}
        cid = self.credential("Stale catalog", KEY_A)
        self.assertTrue(self.refresh(cid)["ok"])
        self.assertEqual(credentials.lookup_public(cid)["catalog"]["status"], "fresh")
        self.admin_patch(f"/api/admin/model-settings/credentials/{cid}", {"api_key": KEY_B})
        state = credentials.lookup_public(cid)["catalog"]
        self.assertEqual(state["status"], "stale", state)
        # The old models stay selectable until the next successful refresh.
        self.assertEqual([item["model"] for item in state["models"]], ["old-listing"])
        self.assertTrue(self.refresh(cid)["ok"])
        state = credentials.lookup_public(cid)["catalog"]
        self.assertEqual(state["status"], "fresh")
        self.assertEqual([item["model"] for item in state["models"]], ["new-key-listing"])
        self.admin_patch(f"/api/admin/model-settings/credentials/{cid}", {"base_url": self.recorder.base + "/x"})
        self.assertEqual(credentials.lookup_public(cid)["catalog"]["status"], "stale")

    def test_late_catalog_response_after_config_change_is_discarded(self):
        self.recorder.catalog = {"A": ["earlier-model"], "B": ["late-model"]}
        cid = self.credential("Late catalog", KEY_A)
        self.assertTrue(self.refresh(cid)["ok"])
        self.recorder.catalog_delay = 1.0
        results = []
        try:
            worker = threading.Thread(target=lambda: results.append(self.admin_post(
                f"/api/admin/model-settings/credentials/{cid}/models/refresh", {}).json()))
            worker.start()
            time.sleep(0.3)
            self.admin_patch(f"/api/admin/model-settings/credentials/{cid}", {"api_key": KEY_B})
            worker.join(timeout=10)
        finally:
            self.recorder.catalog_delay = 0.0
        result = results[0]
        self.assertTrue(result.get("stale_response"), result)
        self.assertFalse(result["ok"], result)
        state = credentials.lookup_public(cid)["catalog"]
        # The old catalog stays marked stale for the new key; the late listing
        # for the old key must not be republished as fresh.
        self.assertEqual(state["status"], "stale", state)
        self.assertEqual([item["model"] for item in state["models"]], ["earlier-model"])

    # ------------------------------------------------ real subprocess requests
    def test_shared_key_different_models_and_different_keys(self):
        cid_a = self.credential("Shared gateway", KEY_A)
        cid_b = self.credential("Second quota", KEY_B)
        modules = settings_all()
        modules["fidelity"]["llm"] = {"credential_id": cid_a, "model": "model-fidelity-a"}
        modules["effectiveness"]["llm"] = {"credential_id": cid_a, "model": "model-effectiveness-a"}
        self.recorder.rows.clear()
        tid = self.create_task(modules)
        first = self.start(tid, "fidelity")
        second = self.start(tid, "effectiveness")
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.wait(tid, "fidelity")
        self.wait(tid, "effectiveness")
        rows = list(self.recorder.rows)
        hits = {(row["model"], row["key_label"]) for row in rows}
        self.assertIn(("model-fidelity-a", "A"), hits)
        self.assertIn(("model-effectiveness-a", "A"), hits)
        # Same task, different stored keys: each child must carry its own key.
        modules["fidelity"]["llm"] = {"credential_id": cid_a, "model": "fid-key-a"}
        modules["effectiveness"]["llm"] = {"credential_id": cid_b, "model": "eff-key-b"}
        self.recorder.rows.clear()
        tid2 = self.create_task(modules)
        self.assertEqual(self.start(tid2, "fidelity").status_code, 200)
        self.assertEqual(self.start(tid2, "effectiveness").status_code, 200)
        self.wait(tid2, "fidelity")
        self.wait(tid2, "effectiveness")
        hits = {(row["model"], row["key_label"]) for row in self.recorder.rows}
        self.assertIn(("fid-key-a", "A"), hits)
        self.assertIn(("eff-key-b", "B"), hits)

    def test_two_tasks_run_in_parallel_with_different_keys(self):
        cid_a = self.credential("Parallel A", KEY_A)
        cid_b = self.credential("Parallel B", KEY_B)
        modules_a = settings_all()
        modules_a["fidelity"]["llm"] = {"credential_id": cid_a, "model": "parallel-a"}
        modules_b = settings_all()
        modules_b["fidelity"]["llm"] = {"credential_id": cid_b, "model": "parallel-b"}
        tid_a = self.create_task(modules_a)
        tid_b = self.create_task(modules_b)
        self.recorder.rows.clear()
        self.assertEqual(self.start(tid_a, "fidelity").status_code, 200)
        self.assertEqual(self.start(tid_b, "fidelity").status_code, 200)
        self.wait(tid_a, "fidelity")
        self.wait(tid_b, "fidelity")
        self.assertIn({"key_label": "A", "model": "parallel-a"}, [{k: row[k] for k in ("key_label", "model")} for row in self.recorder.rows])
        self.assertIn({"key_label": "B", "model": "parallel-b"}, [{k: row[k] for k in ("key_label", "model")} for row in self.recorder.rows])

    def test_credential_address_overrides_environment(self):
        cid = self.credential("Independent endpoint", KEY_C)
        modules = settings_all()
        modules["fidelity"]["llm"] = {"credential_id": cid, "model": "address-from-credential"}
        self.recorder.rows.clear()
        tid = self.create_task(modules)
        with patch.dict(os.environ, {"FIDELITY_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_BASE_URL": "http://127.0.0.1:9/v1"}, clear=False):
            self.assertEqual(self.start(tid, "fidelity").status_code, 200)
        self.wait(tid, "fidelity")
        self.assertTrue(any(row["model"] == "address-from-credential" and row["key_label"] == "C" for row in self.recorder.rows), self.recorder.rows)

    def test_snapshot_is_frozen_and_legacy_runs_report_not_recorded(self):
        cid = self.credential("Snapshot credential", KEY_A)
        modules = settings_all()
        modules["fidelity"]["llm"] = {"credential_id": cid, "model": "snapshot-model"}
        tid = self.create_task(modules)
        self.assertEqual(self.start(tid, "fidelity").status_code, 200)
        self.wait(tid, "fidelity")
        run = next(item for item in r.list_runs(tid) if item["module"] == "fidelity")
        snapshot = self.client.get(f"/api/evaluations/{tid}/runs/{run['id']}").json()["model_snapshot"]
        self.assertTrue(snapshot["recorded"])
        self.assertEqual(snapshot["roles"][0]["model"], "snapshot-model")
        self.assertEqual(snapshot["roles"][0]["credential_name"], "Snapshot credential")
        self.assertIn("127.0.0.1", snapshot["roles"][0]["base_url"])
        self.assertNotIn(KEY_A, json.dumps(snapshot, ensure_ascii=False))
        # Renaming the credential and changing the stored key leaves the old run untouched.
        self.admin_patch(f"/api/admin/model-settings/credentials/{cid}", {"name": "Renamed credential", "api_key": KEY_B})
        fresh = self.client.get(f"/api/evaluations/{tid}/runs/{run['id']}").json()["model_snapshot"]
        self.assertEqual(fresh["roles"][0]["credential_name"], "Snapshot credential")
        # Rerunning with a different model creates a new run whose snapshot differs,
        # while the finished run keeps the values it actually used.
        modules["fidelity"]["llm"] = {"credential_id": cid, "model": "snapshot-model-2"}
        patched = self.client.patch(f"/api/evaluations/{tid}/configuration",
                                    json={"modules": modules, "inputs": {"paper": "paper.pdf", "proposal": "proposal.md", "code_root": "repo"}})
        self.assertEqual(patched.status_code, 200, patched.text)
        rerun = self.start(tid, "fidelity")
        self.assertEqual(rerun.status_code, 200, rerun.text)
        self.wait(tid, "fidelity")
        new_run = next(item for item in r.list_runs(tid) if item["module"] == "fidelity" and item["id"] != run["id"])
        new_snapshot = self.client.get(f"/api/evaluations/{tid}/runs/{new_run['id']}").json()["model_snapshot"]
        self.assertEqual(new_snapshot["roles"][0]["model"], "snapshot-model-2")
        old_snapshot = self.client.get(f"/api/evaluations/{tid}/runs/{run['id']}").json()["model_snapshot"]
        self.assertEqual(old_snapshot["roles"][0]["model"], "snapshot-model")
        # A run without a snapshot file is reported honestly.
        (r.run_dir(run) / "model_snapshot.json").unlink()
        legacy = self.client.get(f"/api/evaluations/{tid}/runs/{run['id']}").json()["model_snapshot"]
        self.assertFalse(legacy["recorded"])
        self.assertEqual(legacy["note"], "Not recorded")

    def test_service_default_environment_path_still_works(self):
        modules = settings_all()
        self.recorder.rows.clear()
        tid = self.create_task(modules)
        self.assertEqual(self.start(tid, "fidelity").status_code, 200)
        self.wait(tid, "fidelity")
        self.assertTrue(any(row["key_label"] == "ENV" for row in self.recorder.rows), self.recorder.rows)
        run = next(item for item in r.list_runs(tid) if item["module"] == "fidelity")
        snapshot = self.client.get(f"/api/evaluations/{tid}/runs/{run['id']}").json()["model_snapshot"]
        self.assertIn("Use service defaults", snapshot["roles"][0]["source_label"])
        selection = self.client.get(f"/api/evaluations/{tid}").json()["model_selections"]["fidelity"]["llm"]
        self.assertTrue(selection["uses_service_default"])

    # ------------------------------------------------------------- novelty roles
    def _novelty_launch(self, settings, inputs=None):
        """Run the real worker workflow with only the CLI launch intercepted."""
        seen = {}

        class Capture(Exception):
            pass

        def fake_popen(command, **kwargs):
            seen["command"] = command
            seen["env"] = kwargs.get("env") or {}
            raise Capture

        rid = "probe" + os.urandom(6).hex()
        directory = s.DATA / "probe" / rid
        (directory / "output").mkdir(parents=True, exist_ok=True)
        (directory / "logs").mkdir(parents=True, exist_ok=True)
        materials = s.DATA / "probe-materials"
        materials.mkdir(parents=True, exist_ok=True)
        (materials / "paper.pdf").write_bytes(paper_pdf())
        payload = {"settings": settings, "inputs": inputs or {"paper": "paper.pdf"}}
        run = {"id": rid, "task_id": "probe-task", "module": "novelty", "mode": settings["mode"],
               "config": json.dumps(payload), "status": "running"}

        def save_json(path, value):
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

        with patch.object(module_worker, "subprocess") as fake_sub, \
             patch.object(module_worker.r, "run_dir", lambda item: directory), \
             patch.object(module_worker.r, "save_json", save_json), \
             patch.object(module_worker.r, "update", lambda *a, **k: None), \
             patch.object(module_worker.r, "event", lambda *a, **k: None), \
             patch.object(module_worker.s, "task_dir", lambda tid: materials), \
             patch.object(module_worker.s, "inside", lambda root, name: materials / name), \
             patch.object(module_worker.r, "validate_paths", lambda root, values: {"paper": str(materials / "paper.pdf")}), \
             patch.object(module_worker, "freeze_space", lambda item, source: directory / "output" / "space_snapshot"):
            fake_sub.Popen.side_effect = fake_popen
            fake_sub.CREATE_NO_WINDOW = 0
            try:
                module_worker.workflow(run)
            except Capture:
                pass
        self.assertTrue(seen, "Module workflow did not create a subprocess")
        return seen

    def _probe_requests(self, env, removals, tasks):
        script = s.DATA / "probe_novelty.py"
        script.write_text(
            "from novelty_eva.llm.router import LLMTask, NoveltyModelRouter\n"
            f"tasks={tasks!r}\n"
            "router=NoveltyModelRouter.from_environment()\n"
            "for name in tasks:\n"
            "    try:\n"
            "        router.for_task(getattr(LLMTask,name)).complete('probe','local',retries=0,timeout_seconds=5)\n"
            "    except Exception:\n"
            "        pass\n",
            encoding="utf-8",
        )
        before = len(self.recorder.rows)
        child = {k: str(v) for k, v in env.items()}
        for name in removals:
            child.pop(name, None)
        # The probe only needs the variables this launch would hand the child.
        probe_env = r.environment(child)
        subprocess.run([sys.executable, str(script)], env=probe_env, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=s.DATA)
        return [row for row in self.recorder.rows[before:]]

    def test_novelty_reuse_uses_only_reasoning_and_overrides_step_variables(self):
        reasoning = self.credential("Reasoning credential", KEY_C)
        construction = self.credential("Construction credential", KEY_D)
        settings = {**settings_all()["novelty"], "mode": "reuse", "input": "paper", "space_path": "space",
                    "reasoning": {"credential_id": reasoning, "model": "reason-model"},
                    "construction": {"credential_id": "", "model": ""}}
        with patch.dict(os.environ, {"NOVELTY_TAXONOMY_DESIGN_MODEL": "old-env-design",
                                     "NOVELTY_TAXONOMY_AUDIT_MODEL": "old-env-audit",
                                     "NOVELTY_SEMANTIC_MATCHING_MODEL": "old-env-match",
                                     "NOVELTY_RELATION_VERIFICATION_MODEL": "old-env-relation"}, clear=False):
            seen = self._novelty_launch(settings)
        env = seen["env"]
        removals = model_config.child_env_removals("novelty", settings)
        self.assertEqual(env["OPENAI_MODEL"], "reason-model")
        self.assertEqual(env["OPENAI_API_KEY"], KEY_C)
        self.assertEqual(env["OPENAI_BASE_URL"], self.recorder.base)
        for name in ("NOVELTY_TAXONOMY_DESIGN_MODEL", "NOVELTY_TAXONOMY_AUDIT_MODEL",
                     "NOVELTY_SEMANTIC_MATCHING_MODEL", "NOVELTY_RELATION_VERIFICATION_MODEL"):
            self.assertEqual(env[name], "reason-model", name)
        self.assertNotIn("NOVELTY_QWEN_MODEL", env)
        self.assertEqual(sorted(removals), ["NOVELTY_QWEN_API_KEY", "NOVELTY_QWEN_BASE_URL", "NOVELTY_QWEN_MODEL"])
        for secret in (KEY_C, KEY_D):
            self.assertNotIn(secret, json.dumps(model_config.redact_command(seen["command"])))
        hits = self._probe_requests(env, removals, ["TAXONOMY_DESIGN", "TAXONOMY_AUDIT", "SEMANTIC_MATCHING", "SEMANTIC_RELATION_VERIFICATION"])
        self.assertTrue(hits, "Reasoning client sent no requests")
        self.assertEqual({row["key_label"] for row in hits}, {"C"}, hits)
        self.assertEqual({row["model"] for row in hits}, {"reason-model"}, hits)

    def test_novelty_build_separates_construction_and_reasoning(self):
        reasoning = self.credential("Landscape reasoning", KEY_C)
        construction = self.credential("Landscape construction", KEY_D)
        settings = {**settings_all()["novelty"], "mode": "build", "input": "idea", "domain": "Example area",
                    "min_papers": 2, "max_papers": 4, "max_candidates": 6,
                    "idea": {"title": "Sample idea", "problem_text": "Sample problem", "solution_text": "Sample solution"},
                    "reasoning": {"credential_id": reasoning, "model": "reason-model"},
                    "construction": {"credential_id": construction, "model": "construct-model"}}
        with patch.dict(os.environ, {"NOVELTY_TAXONOMY_DESIGN_MODEL": "old-env-design",
                                     "NOVELTY_QWEN_MODEL": "old-env-construction",
                                     "NOVELTY_QWEN_API_KEY": "old-env-key"}, clear=False):
            seen = self._novelty_launch(settings)
        env = seen["env"]
        removals = model_config.child_env_removals("novelty", settings)
        self.assertEqual(removals, [])
        self.assertEqual(env["NOVELTY_QWEN_MODEL"], "construct-model")
        self.assertEqual(env["NOVELTY_QWEN_API_KEY"], KEY_D)
        self.assertEqual(env["NOVELTY_QWEN_BASE_URL"], self.recorder.base)
        self.assertEqual(env["OPENAI_MODEL"], "reason-model")
        self.assertEqual(env["OPENAI_API_KEY"], KEY_C)
        self.assertEqual(env["NOVELTY_TAXONOMY_DESIGN_MODEL"], "reason-model")
        for secret in (KEY_C, KEY_D):
            self.assertNotIn(secret, json.dumps(model_config.redact_command(seen["command"])))
        hits = self._probe_requests(env, removals, ["TAXONOMY_CLASSIFICATION", "TAXONOMY_DESIGN", "TAXONOMY_AUDIT"])
        labels = {(row["model"], row["key_label"]) for row in hits}
        self.assertIn(("construct-model", "D"), labels, hits)
        self.assertIn(("reason-model", "C"), labels, hits)
        # The construction step must never run on the reasoning key and vice versa.
        hits_by_model = {}
        for row in hits:
            hits_by_model.setdefault(row["model"], set()).add(row["key_label"])
        self.assertEqual(hits_by_model.get("construct-model"), {"D"}, hits)
        self.assertEqual(hits_by_model.get("reason-model"), {"C"}, hits)

    # --------------------------------------------------- failure / draft paths
    def test_disabled_credential_blocks_only_that_direction(self):
        cid = self.credential("To be disabled", KEY_A)
        other = self.credential("Still available", KEY_B)
        modules = settings_all()
        modules["fidelity"]["llm"] = {"credential_id": cid, "model": "fid-model"}
        modules["effectiveness"]["llm"] = {"credential_id": other, "model": "eff-model"}
        tid = self.create_task(modules)
        self.admin_patch(f"/api/admin/model-settings/credentials/{cid}", {"active": False})
        blocked = self.start(tid, "fidelity")
        self.assertEqual(blocked.status_code, 409)
        self.assertIn("Code Fidelity Assessment", blocked.json()["detail"])
        self.assertIn("is disabled", blocked.json()["detail"])
        self.assertIn("select another", blocked.json()["detail"])
        # Nothing silently falls back to another key for the blocked direction.
        self.recorder.rows.clear()
        still = self.start(tid, "effectiveness")
        self.assertEqual(still.status_code, 200, still.text)
        self.wait(tid, "effectiveness")
        self.assertIn({"key_label": "B", "model": "eff-model"},
                      [{k: row[k] for k in ("key_label", "model")} for row in self.recorder.rows])
        readiness = self.client.get(f"/api/evaluations/{tid}/readiness").json()["modules"]
        self.assertFalse(readiness["fidelity"]["ready"])
        self.assertTrue(readiness["effectiveness"]["ready"])
        self.assertTrue(any("Disabled" in message for message in readiness["fidelity"]["runtime_errors"]))

    def test_draft_with_missing_model_still_saves_and_other_direction_starts(self):
        cid = self.credential("Draft credential", KEY_A)
        modules = settings_all()
        modules["fidelity"]["llm"] = {"credential_id": cid, "model": "ready-fid"}
        modules["effectiveness"]["llm"] = {"credential_id": cid, "model": ""}
        modules["novelty"]["enabled"] = False
        self.recorder.rows.clear()
        tid = self.create_task(modules)
        saved = self.client.get(f"/api/evaluations/{tid}").json()
        self.assertEqual(saved["config"]["effectiveness"]["llm"]["model"], "")
        readiness = saved["readiness"]["modules"]
        self.assertTrue(readiness["fidelity"]["ready"])
        self.assertFalse(readiness["effectiveness"]["ready"])
        self.assertTrue(any("Model" in message for message in readiness["effectiveness"]["runtime_errors"]))
        self.assertEqual(self.start(tid, "fidelity").status_code, 200)
        blocked = self.start(tid, "effectiveness")
        self.assertEqual(blocked.status_code, 409)
        self.assertIn("Model", blocked.json()["detail"])
        self.wait(tid, "fidelity")
        self.assertTrue(any(row["model"] == "ready-fid" and row["key_label"] == "A" for row in self.recorder.rows))

    def test_no_key_in_task_config_runs_logs_or_report(self):
        cid = self.credential("Leak check", KEY_A)
        modules = settings_all()
        modules["fidelity"]["llm"] = {"credential_id": cid, "model": "leak-check"}
        tid = self.create_task(modules)
        self.assertEqual(self.start(tid, "fidelity").status_code, 200)
        self.wait(tid, "fidelity")
        run = next(item for item in r.list_runs(tid) if item["module"] == "fidelity")
        task_text = self.client.get(f"/api/evaluations/{tid}").text
        self.assertNotIn(KEY_A, task_text)
        run_dir = r.run_dir(run)
        for path in run_dir.rglob("*"):
            if path.is_file():
                self.assertNotIn(KEY_A, path.read_text(encoding="utf-8", errors="ignore"), str(path))
        report = self.client.get(f"/api/evaluations/{tid}/unified-report")
        self.assertEqual(report.status_code, 200, report.text)
        self.assertNotIn(KEY_A, report.text)
        snapshot = self.client.get(f"/api/evaluations/{tid}/runs/{run['id']}").json()["model_snapshot"]
        self.assertNotIn(KEY_A, json.dumps(snapshot, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
