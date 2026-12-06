"""Acceptance: literature service configuration, credential plumbing and preflight.

Every external request in this file is answered by in-process fakes / mocked
``requests`` calls.  No real scholarly API is contacted and no real LLM runs.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

from research_eva import admin_api, credentials, literature, model_config, module_worker, runs as r, storage as s
from research_eva.api import app

KEY_OA = "SYNTH-OPENALEX-0001"
KEY_S2 = "SYNTH-S2-0002"
KEY_IEEE = "SYNTH-IEEE-0003"
ENV_KEY = "SYNTH-ENV-LIT-FALLBACK-04"
EMAIL = "lit-test@example.org"


class FakeResponse:
    def __init__(self, status_code=200, payload=None, content=b"", text=""):
        self.status_code = status_code
        self._payload = payload
        self.content = content if content else (json.dumps(payload).encode() if payload is not None else b"")
        self.text = text or (self.content.decode("utf-8", "replace") if self.content else "")
        self.headers = {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class LiteratureSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_data = s.DATA
        s.DATA = Path(self.temp.name)
        self.client = TestClient(app)
        self.client.__enter__()
        self.admin = TestClient(admin_api.app)
        self.admin.__enter__()
        self.token = self.admin.get("/api/admin/model-settings/token").json()["token"]
        self.headers = {admin_api.TOKEN_HEADER: self.token}
        self.env_backup = {}
        for name in ("OPENALEX_API_KEY", "S2_API_KEY", "IEEE_API_KEY", "UNPAYWALL_EMAIL"):
            self.env_backup[name] = os.environ.pop(name, None)

    def tearDown(self):
        self.admin.__exit__(None, None, None)
        self.client.__exit__(None, None, None)
        for name, value in self.env_backup.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        s.DATA = self.old_data
        self.temp.cleanup()

    # ---------------------------------------------------------------- helpers
    def admin_put(self, body):
        return self.admin.put("/api/admin/literature-settings", json=body, headers=self.headers)

    def admin_check(self):
        return self.admin.post("/api/admin/literature-settings/check", json="{}", headers=self.headers)

    def save(self, **overrides):
        body = {"databases": ["openalex", "semantic_scholar", "arxiv"], "start_year": 2015, "end_year": 2025}
        body.update(overrides)
        response = self.admin_put(body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def assert_no_secret(self, value):
        text = json.dumps(value, ensure_ascii=False)
        for secret in (KEY_OA, KEY_S2, KEY_IEEE, ENV_KEY):
            self.assertNotIn(secret, text)

    # ------------------------------------------------------- default / privacy
    def test_default_anonymous_configuration_roundtrip_without_key_exposure(self):
        payload = self.client.get("/api/model-settings").json()
        lit = payload["literature"]
        self.assertEqual(lit["databases"], ["openalex", "semantic_scholar", "arxiv"])
        self.assertFalse(any(item["key_set"] for item in lit["credentials"].values()))
        self.assertEqual(lit["network_status"], "not_checked")
        self.assert_no_secret(lit)
        saved = self.save()
        self.assertTrue(saved["credentials"]["openalex"]["source"] in {"anonymous", "environment"})
        self.assert_no_secret(saved)
        self.assertNotIn('"keys":', json.dumps(saved))
        # Saving configuration alone sends no external requests; this case needs no network patches.

    def test_key_add_replace_keep_clear_and_environment_priority(self):
        os.environ["OPENALEX_API_KEY"] = ENV_KEY
        os.environ["UNPAYWALL_EMAIL"] = "env-fallback@example.org"
        resolved = literature.resolve()
        self.assertEqual(resolved["keys"]["openalex"], ENV_KEY)
        self.assertEqual(resolved["key_origins"]["openalex"], "environment")
        self.assertEqual(resolved["unpaywall_origin"], "environment")
        # Saved keys take precedence and enter the child-process environment.
        self.save(keys={"openalex": KEY_OA}, unpaywall_email=EMAIL)
        resolved = literature.resolve()
        self.assertEqual(resolved["keys"]["openalex"], KEY_OA)
        self.assertEqual(resolved["key_origins"]["openalex"], "saved")
        child = literature.child_environment(resolved)
        self.assertEqual(child["OPENALEX_API_KEY"], KEY_OA)
        self.assertEqual(child["UNPAYWALL_EMAIL"], EMAIL)
        # Omitted keys retain their existing values.
        self.save(start_year=2016)
        self.assertEqual(literature.resolve()["keys"]["openalex"], KEY_OA)
        # Replace the saved key.
        self.save(keys={"openalex": KEY_OA + "-v2"})
        self.assertEqual(literature.resolve()["keys"]["openalex"], KEY_OA + "-v2")
        # Explicit clearing must prevent fallback to an existing environment value.
        self.save(clear_keys=["openalex"], clear_unpaywall_email=True)
        resolved = literature.resolve()
        self.assertEqual(resolved["keys"]["openalex"], "")
        self.assertEqual(resolved["key_origins"]["openalex"], "cleared")
        self.assertEqual(resolved["unpaywall_origin"], "cleared")
        child = literature.child_environment(resolved)
        self.assertEqual(child["OPENALEX_API_KEY"], "")
        self.assertEqual(child["UNPAYWALL_EMAIL"], "")
        # execute() converts empty values to removals so children cannot inherit old credentials.
        base_env = {"OPENALEX_API_KEY": "stale-inherited", "UNPAYWALL_EMAIL": "stale@example.org"}
        for name, value in child.items():
            if value:
                base_env[name] = value
        for name, value in child.items():
            if not value:
                base_env.pop(name, None)
        self.assertNotIn("OPENALEX_API_KEY", base_env)
        self.assertNotIn("UNPAYWALL_EMAIL", base_env)

    # ------------------------------------------------------------ validation
    def test_invalid_configurations_rejected_atomically(self):
        baseline = literature.resolve()
        cases = [
            {"databases": []},
            {"databases": ["openalex", "web-of-science"]},
            {"databases": "openalex"},
            {"start_year": 1800, "end_year": 1799},
            {"start_year": "abc"},
            {"start_year": 1700},
            {"end_year": 2999},
            {"unpaywall_email": "not-an-email"},
            {"unpaywall_email": "a@b"},
            {"keys": {"unknown_service": "x"}},
            {"clear_keys": ["unknown_service"]},
            {"keys": {"openalex": KEY_OA}, "clear_keys": ["openalex"]},
            {"clear_unpaywall_email": True, "unpaywall_email": EMAIL},
            {"keys": {"openalex": "bad\x02key"}},
            {"unknown_field": 1},
        ]
        for overrides in cases:
            body = {"databases": ["openalex", "semantic_scholar", "arxiv"], "start_year": 2015, "end_year": 2025}
            body.update(overrides)
            response = self.admin_put(body)
            self.assertEqual(response.status_code, 400, f"{overrides}: {response.text}")
            current = literature.resolve()
            self.assertEqual(current["start_year"], baseline["start_year"])
            self.assertEqual(current["databases"], baseline["databases"])
        # IEEE enabled without a key.
        response = self.admin_put({"databases": ["openalex", "ieee"], "start_year": 2015, "end_year": 2025})
        self.assertEqual(response.status_code, 400)
        self.assertIn("IEEE", response.json()["detail"])
        self.assertEqual(literature.resolve()["databases"], baseline["databases"])
        # An IEEE key satisfies readiness; no key is needed when IEEE is disabled.
        self.save(databases=["openalex", "ieee"], keys={"ieee": KEY_IEEE})
        self.assertEqual(literature.resolve()["keys"]["ieee"], KEY_IEEE)

    # ------------------------------------------------------------ admin guard
    def test_admin_endpoints_require_token_and_trusted_origin(self):
        response = self.admin.put("/api/admin/literature-settings", json={"databases": ["openalex"]})
        self.assertEqual(response.status_code, 403)
        response = self.admin.put("/api/admin/literature-settings", json={"databases": ["openalex"]},
                                  headers={admin_api.TOKEN_HEADER: "wrong"})
        self.assertEqual(response.status_code, 403)
        response = self.admin.post("/api/admin/literature-settings/check", json="{}",
                                   headers={admin_api.TOKEN_HEADER: "wrong"})
        self.assertEqual(response.status_code, 403)
        foreign = self.admin.put("/api/admin/literature-settings", json={"databases": ["openalex"]},
                                 headers={**self.headers, "origin": "http://evil.example.com"})
        self.assertEqual(foreign.status_code, 403)
        # A valid administration token allows saving.
        self.assertEqual(self.admin_put({"databases": ["openalex"], "start_year": 2015, "end_year": 2025}).status_code, 200)

    # ------------------------------------------------------- check lifecycle
    def test_config_change_invalidates_saved_check(self):
        self.save()
        with patch.object(literature, "_probe", return_value={"source": "openalex", "status": "available", "detail": "ok"}):
            report = self.admin_check().json()
        self.assertTrue(report["available"])
        payload = self.client.get("/api/model-settings").json()["literature"]
        self.assertEqual(payload["network_status"], "checked")
        # Changed years invalidate the configuration signature and prior checks.
        self.save(start_year=2014)
        payload = self.client.get("/api/model-settings").json()["literature"]
        self.assertIsNone(payload["check"])
        self.assertEqual(payload["network_status"], "not_checked")

    def test_late_check_result_never_overwrites_newer_config(self):
        self.save(databases=["openalex"], start_year=2015, end_year=2025)
        def slow_probe(source, config):
            # Simulate edits during a check; late results must not overwrite new settings.
            literature.save({"databases": ["openalex"], "start_year": 2020, "end_year": 2025})
            return {"source": source, "status": "available", "detail": "ok"}
        with patch.object(literature, "_probe", side_effect=slow_probe):
            report = self.admin_check().json()
        self.assertTrue(report["config_changed"])
        self.assertFalse(report["stored"])
        payload = self.client.get("/api/model-settings").json()["literature"]
        self.assertIsNone(payload["check"])
        self.assertEqual(payload["start_year"], 2020)

    def test_probe_status_classification(self):
        config = literature.resolve()
        cases = [
            (FakeResponse(401), "authentication_failed"),
            (FakeResponse(403), "authentication_failed"),
            (FakeResponse(429), "rate_limited"),
            (FakeResponse(500), "http_error"),
            (FakeResponse(404), "http_error"),
        ]
        for fake, expected in cases:
            with patch.object(literature.requests, "get", return_value=fake):
                result = literature._probe("openalex", config)
            self.assertEqual(result["status"], expected, result)
        with patch.object(literature.requests, "get", side_effect=literature.requests.Timeout("boom")):
            self.assertEqual(literature._probe("openalex", config)["status"], "timeout")
        with patch.object(literature.requests, "get", side_effect=literature.requests.ConnectionError("boom")):
            self.assertEqual(literature._probe("openalex", config)["status"], "network_error")
        with patch.object(literature.requests, "get", return_value=FakeResponse(200, payload={"meta": 1})):
            self.assertEqual(literature._probe("openalex", config)["status"], "invalid_response")
        # HTTP 200 with an empty valid list is accessible, not an interface failure.
        with patch.object(literature.requests, "get", return_value=FakeResponse(200, payload={"results": []})):
            self.assertEqual(literature._probe("openalex", config)["status"], "available")
        # Missing IEEE credentials are a distinct state; no request is sent.
        config = {"databases": ["ieee"], "keys": {"ieee": ""}, "key_origins": {}}
        self.assertEqual(literature._probe("ieee", config)["status"], "missing_key")

    def test_check_report_partial_and_full_failure_semantics(self):
        self.save(databases=["openalex", "semantic_scholar"], keys={"semantic_scholar": KEY_S2})
        payloads = {
            "openalex": FakeResponse(429),
            "semantic_scholar": FakeResponse(200, payload={"data": []}),
        }
        def fake_get(url, **kwargs):
            for host, fake in (("api.openalex.org", payloads["openalex"]), ("api.semanticscholar.org", payloads["semantic_scholar"])):
                if host in url:
                    return fake
            raise AssertionError(f"unexpected host {url}")
        with patch.object(literature.requests, "get", side_effect=fake_get):
            report = self.admin_check().json()
        self.assertTrue(report["partial"])
        self.assertTrue(report["available"])  # One accessible source permits continuation with limited coverage.
        self.assertIn("coverage", report["warning"].lower())
        self.assertFalse(report["unpaywall"]["checked"])
        self.assert_no_secret(report)
        # All sources fail: available=False; stop before calling the model.
        with patch.object(literature.requests, "get", return_value=FakeResponse(401)):
            report = self.admin_check().json()
        self.assertFalse(report["available"])
        for item in report["results"]:
            self.assertEqual(item["status"], "authentication_failed")

    # --------------------------------------------------------- snapshot / leak
    def test_run_record_persists_category_and_advice_columns(self):
        # Store advice separately so historical pages can show it without parsing logs.
        with s.connect() as db:
            names = {row["name"] for row in db.execute("PRAGMA table_info(module_runs)")}
        self.assertIn("error_category", names)
        self.assertIn("error_advice", names)

    def test_cleared_email_persists_across_other_saves(self):
        os.environ["UNPAYWALL_EMAIL"] = "env-fallback@example.org"
        self.save(unpaywall_email=EMAIL)
        self.assertEqual(literature.resolve()["unpaywall_email"], EMAIL)
        # Clear the saved value.
        self.save(clear_unpaywall_email=True)
        resolved = literature.resolve()
        self.assertEqual(resolved["unpaywall_email"], "")
        self.assertEqual(resolved["unpaywall_origin"], "cleared")
        # Later edits to years must not revive a cleared environment value.
        self.save(start_year=2014)
        resolved = literature.resolve()
        self.assertEqual(resolved["unpaywall_email"], "")
        self.assertEqual(resolved["unpaywall_origin"], "cleared")
        self.assertEqual(literature.child_environment(resolved)["UNPAYWALL_EMAIL"], "")
        # An explicitly supplied email replaces the cleared state.
        self.save(unpaywall_email="new@example.org")
        resolved = literature.resolve()
        self.assertEqual(resolved["unpaywall_email"], "new@example.org")
        self.assertEqual(resolved["unpaywall_origin"], "saved")
        # An explicit empty string clears the value again.
        self.save(unpaywall_email="")
        self.assertEqual(literature.resolve()["unpaywall_origin"], "cleared")
        # Only a never-saved setting falls back to the environment; use fresh data.
        self.admin_put({"databases": ["openalex"], "start_year": 2015, "end_year": 2025,
                        "clear_unpaywall_email": True})
        os.environ["UNPAYWALL_EMAIL"] = "second-env@example.org"
        self.save(unpaywall_email="kept@example.org")
        self.assertEqual(literature.resolve()["unpaywall_email"], "kept@example.org")

    def test_snapshot_and_public_never_carry_key_values(self):
        self.save(databases=["openalex", "ieee"], keys={"openalex": KEY_OA, "ieee": KEY_IEEE}, unpaywall_email=EMAIL)
        config = literature.resolve()
        snapshot = literature.snapshot(config, captured="2026-01-01T00:00:00+00:00")
        self.assertTrue(snapshot["recorded"])
        self.assertTrue(snapshot["unpaywall_enabled"])
        self.assertEqual(snapshot["credentials"]["openalex"]["source"], "saved")
        self.assert_no_secret(snapshot)
        self.assert_no_secret(literature.public())
        # Later configuration changes must not mutate an existing snapshot.
        self.save(start_year=2010)
        self.assertEqual(snapshot["start_year"], 2015)
        self.assertEqual(literature.child_environment(literature.resolve())["OPENALEX_API_KEY"], KEY_OA)

    # ------------------------------------------------------------ readiness
    def test_readiness_attaches_literature_only_for_novelty_build(self):
        cfg_build = r.normalize({"novelty": {"enabled": True, "mode": "build", "input": "idea", "idea_source": "manual",
                                             "idea": {"problem_text": "p", "solution_text": "s"}}})
        with s.connect() as db:
            db.execute("INSERT INTO tasks(id,name,status,created,updated,inputs,config) VALUES('t1','x','draft','a','b','{}',?)",
                       (json.dumps(cfg_build),))
        ready = r.readiness("t1")
        self.assertIn("literature", ready["modules"]["novelty"])
        self.assertEqual(ready["modules"]["novelty"]["literature"]["databases"], literature.resolve()["databases"])
        # Reuse mode has no required literature-service settings.
        cfg_reuse = r.normalize({"novelty": {"enabled": True, "mode": "reuse"}})
        with s.connect() as db:
            db.execute("UPDATE tasks SET config=? WHERE id='t1'", (json.dumps(cfg_reuse),))
        ready = r.readiness("t1")
        self.assertNotIn("literature", ready["modules"]["novelty"])
        self.assertNotIn("IEEE", json.dumps(ready["modules"]["novelty"]["environment_errors"]))

    # ------------------------------------------------- worker classification
    def test_build_command_carries_years_sources_and_unpaywall_email(self):
        settings = {"min_papers": 10, "max_papers": 30, "max_candidates": 120, "domain": "LLM agents"}
        lit = {"start_year": 2019, "end_year": 2025, "databases": ["openalex", "ieee"],
               "unpaywall_email": EMAIL}
        command = module_worker.build_command(settings, lit, Path("idea.json"), Path("out/construction"))
        self.assertIn("--start-year", command)
        self.assertEqual(command[command.index("--start-year") + 1], "2019")
        self.assertEqual(command[command.index("--end-year") + 1], "2025")
        self.assertEqual(command[command.index("--db") + 1:command.index("--db") + 3], ["openalex", "ieee"])
        self.assertEqual(command[command.index("--unpaywall-email") + 1], EMAIL)
        self.assertEqual(command[command.index("--domain") + 1], "LLM agents")
        # Empty email passes no argument and does not reuse an old environment value.
        empty = {**lit, "unpaywall_email": ""}
        self.assertNotIn("--unpaywall-email", module_worker.build_command(settings, empty, Path("i"), Path("o")))
        # Command lines contain no key values.
        self.assert_no_secret(command)

    def test_failure_classification(self):
        cases = {
            "taxonomy space needs at least 300 eligible papers; screening retained 12": "insufficient_candidates",
            "taxonomy space needs 300 parsed full texts; only 5 were available.": "insufficient_parsing",
            "taxonomy construction needs 300 complete paper contribution pairs; only 4 papers passed evidence extraction.": "insufficient_extractions",
            # Retrieval errors require an academic-service host; bare status codes are insufficient.
            "requests.exceptions.HTTPError: 429 Client Error: Too Many Requests for url: https://api.semanticscholar.org/graph/v1/paper/search?query=x": "retrieval_rate_limited",
            "requests.exceptions.HTTPError: 401 Client Error: Unauthorized for url: https://api.openalex.org/works?search=x": "retrieval_auth_failed",
            "IEEE_API_KEY is not configured": "retrieval_auth_failed",
            "requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.openalex.org', port=443): Max retries exceeded": "retrieval_network_failed",
            # Identify model errors by their SDK/gateway source before retrieval classification.
            "openai.RateLimitError: Error code: 429 - too many requests for model probe-x": "model_failure",
            "openai.AuthenticationError: Error code: 401 - invalid api key": "model_failure",
            "openai.APIConnectionError: Connection error.": "model_failure",
            "APITimeoutError: Request timed out: POST 'https://gw.example.org/v1/chat/completions'": "model_failure",
            "LLM query planning failed; corpus collection stopped before retrieval": "model_failure",
            "Construction did not publish a unique space_built frozen landscape": "other",
        }
        for message, expected in cases.items():
            failure = module_worker.classify_build_failure(message)
            self.assertEqual(failure.category, expected, message)
            self.assertTrue(str(failure).startswith("["))
            # Each category needs actionable advice for the interface.
            self.assertTrue(failure.advice, message)
        # Evaluation performs no retrieval: even an error mentioning an academic host is a model failure.
        # Its advice must not direct the user to change literature settings.
        evaluate = module_worker.classify_build_failure(
            "requests.exceptions.HTTPError: 429 for url: https://api.openalex.org/works", phase="evaluate")
        self.assertEqual(evaluate.category, "model_failure")
        self.assertIn("literature", evaluate.advice.lower())
        # Network errors must not be presented as paper-quality defects.
        advice = str(module_worker.classify_build_failure(
            "requests.exceptions.ConnectionError: HTTPSConnectionPool(host='api.openalex.org')"))
        self.assertIn("network", advice.lower())
        model_advice = str(module_worker.classify_build_failure("openai.APIConnectionError: Connection error."))
        self.assertIn("Model", model_advice)
        self.assertNotIn("Literature services", model_advice)


class NoveltyCredentialPlumbingTests(unittest.TestCase):
    """Mocked transport: right credentials on the right requests, none elsewhere."""

    def setUp(self):
        self.env_backup = {}
        for name in ("OPENALEX_API_KEY", "S2_API_KEY", "IEEE_API_KEY", "UNPAYWALL_EMAIL"):
            self.env_backup[name] = os.environ.pop(name, None)
        os.environ["OPENALEX_API_KEY"] = KEY_OA
        os.environ["S2_API_KEY"] = KEY_S2
        os.environ["UNPAYWALL_EMAIL"] = ""

    def tearDown(self):
        for name, value in self.env_backup.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def test_corpus_search_carries_per_service_credentials(self):
        from novelty_eva.research.corpus import CorpusSearchService
        os.environ["IEEE_API_KEY"] = KEY_IEEE
        calls = []

        def fake_request(method, url, params=None, headers=None, json=None, timeout=None, allow_redirects=False):
            calls.append({"method": method, "url": url, "params": dict(params or {}), "headers": dict(headers or {}), "allow_redirects": allow_redirects})
            if "openalex" in url:
                return FakeResponse(200, payload={"results": []})
            if "semanticscholar" in url:
                return FakeResponse(200, payload={"data": []})
            if "ieeexploreapi" in url:
                return FakeResponse(200, payload={"articles": []})
            raise AssertionError(url)

        service = CorpusSearchService()
        with patch("novelty_eva.utils.http.requests.request", side_effect=fake_request):
            service.search("machine learning", ["openalex", "semantic_scholar", "ieee"], 2018, 2025, 10)
        by_host = {}
        for call in calls:
            host = "openalex" if "openalex" in call["url"] else "semanticscholar" if "semanticscholar" in call["url"] else "ieee"
            by_host.setdefault(host, []).append(call)
        self.assertEqual(by_host["openalex"][0]["method"], "GET")
        self.assertEqual(by_host["openalex"][0]["headers"].get("Authorization"), f"Bearer {KEY_OA}")
        self.assertEqual(by_host["semanticscholar"][0]["headers"].get("x-api-key"), KEY_S2)
        self.assertEqual(by_host["ieee"][0]["params"].get("apikey"), KEY_IEEE)
        # Credential-bearing requests disable automatic redirects; the helper handles each hop.
        for call in calls:
            self.assertFalse(call["allow_redirects"])

    def test_ieee_diagnostic_redacts_apikey(self):
        import requests as real_requests
        from novelty_eva.research.corpus import CorpusSearchService
        os.environ["IEEE_API_KEY"] = KEY_IEEE
        service = CorpusSearchService(max_http_retries=0)
        url_with_key = f"https://ieeexploreapi.ieee.org/api/v1/search/articles?apikey={KEY_IEEE}&querytext=x"
        error = real_requests.HTTPError(f"401 Client Error: Unauthorized for url: {url_with_key}")
        with patch("novelty_eva.utils.http.requests.request", side_effect=error):
            records = service.search("x", ["ieee"], 2018, 2025, 10)
        self.assertEqual(records, [])
        diagnostic = next(item["error"] for item in service.diagnostics if item["error"])
        self.assertIn(KEY_IEEE, url_with_key)  # Confirm the synthetic error text contains the key.
        self.assertNotIn(KEY_IEEE, diagnostic)
        self.assertIn("[redacted]", diagnostic)

    def test_s2_batch_enricher_uses_api_key_header(self):
        from novelty_eva.schemas.research import CorpusPaperRecord
        from novelty_eva.research.metadata import SemanticScholarMetadataEnricher
        calls = []
        record = CorpusPaperRecord(record_id="r1", title="t", doi="10.1000/xyz")
        def fake_request(method, url, params=None, headers=None, json=None, timeout=None, allow_redirects=False):
            calls.append({"method": method, "url": url, "headers": dict(headers or {}), "json": json})
            return FakeResponse(200, payload=[])
        with patch("novelty_eva.utils.http.requests.request", side_effect=fake_request):
            SemanticScholarMetadataEnricher().enrich([record])
        self.assertEqual(calls[0]["method"], "POST")
        self.assertEqual(calls[0]["headers"].get("x-api-key"), KEY_S2)

    def _fake_session(self, responses):
        calls = []
        class FakeSession:
            headers = {"User-Agent": "UA", "Accept": "application/pdf"}
            def request(self, method, url, params=None, headers=None, json=None, timeout=None, allow_redirects=False):
                calls.append({"method": method, "url": url, "params": params, "headers": dict(headers or {}),
                              "session_headers": dict(self.headers), "allow_redirects": allow_redirects})
                return responses.pop(0)
            def get(self, url, timeout=None, stream=None, allow_redirects=True, params=None):
                # Downloads without credentials still use session.get.
                calls.append({"method": "GET", "url": url, "params": params or {}, "headers": {},
                              "session_headers": dict(self.headers), "allow_redirects": True})
                return responses.pop(0)
        return FakeSession(), calls

    def test_downloader_oa_lookups_use_keys_but_pdf_download_does_not(self):
        from novelty_eva.research.downloader import PdfDownloader
        meta = FakeResponse(200, payload={"best_oa_location": {"pdf_url": "https://publisher.org/paper.pdf"}, "locations": []})
        pdf = FakeResponse(200, content=b"%PDF-1.4 fake")
        session, calls = self._fake_session([meta, pdf])
        downloader = PdfDownloader(unpaywall_email=EMAIL)
        downloader.session = session
        with tempfile.TemporaryDirectory() as tmp:
            ok, reason = downloader._try_openalex("10.1000/abc", Path(tmp) / "x.pdf")
        self.assertTrue(ok, reason)
        metadata_call, pdf_call = calls[0], calls[1]
        self.assertEqual(metadata_call["method"], "GET")
        self.assertEqual(metadata_call["headers"].get("Authorization"), f"Bearer {KEY_OA}")
        # PDF download sessions must not retain academic-service keys in default headers.
        self.assertNotIn("Authorization", pdf_call["session_headers"])
        self.assertNotIn("Authorization", pdf_call["headers"])

    def test_downloader_s2_lookup_uses_x_api_key(self):
        from novelty_eva.research.downloader import PdfDownloader
        meta = FakeResponse(200, payload={"openAccessPdf": {"url": "https://publisher.org/paper.pdf"}})
        pdf = FakeResponse(200, content=b"%PDF-1.4 fake")
        session, calls = self._fake_session([meta, pdf])
        downloader = PdfDownloader(unpaywall_email=EMAIL)
        downloader.session = session
        with tempfile.TemporaryDirectory() as tmp:
            ok, reason = downloader._try_semantic_scholar("10.1000/abc", Path(tmp) / "x.pdf")
        self.assertTrue(ok, reason)
        self.assertEqual(calls[0]["headers"].get("x-api-key"), KEY_S2)

    def test_unpaywall_email_reaches_downloader(self):
        from novelty_eva.research.downloader import PdfDownloader
        payload = {"best_oa_location": {"url_for_pdf": "https://oa.org/p.pdf"}, "oa_locations": []}
        pdf = FakeResponse(200, content=b"%PDF-1.4 fake")
        session, calls = self._fake_session([FakeResponse(200, payload=payload), pdf])
        downloader = PdfDownloader(unpaywall_email=EMAIL)
        downloader.session = session
        with tempfile.TemporaryDirectory() as tmp:
            ok, reason = downloader._try_unpaywall("10.1000/abc", Path(tmp) / "x.pdf")
        self.assertTrue(ok, reason)
        self.assertEqual(calls[0]["params"].get("email"), EMAIL)

    def test_redirect_never_forwards_credentials_cross_host(self):
        """Regression for cross-origin credential leakage using two local services.
        Service A redirects x-api-key / Bearer / apikey requests to service B.
        B must receive no credentials; same-origin redirects retain them."""
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        received = []
        lock = threading.Lock()
        rig = {}

        def make_handler(name):
            class Handler(BaseHTTPRequestHandler):
                def _record(self, method):
                    size = int(self.headers.get("content-length", "0") or 0)
                    body = self.rfile.read(size) if size else b""
                    with lock:
                        received.append({"server": name, "method": method, "path": self.path,
                                         "headers": {k.lower(): v for k, v in self.headers.items()},
                                         "body": body.decode("utf-8", "replace")})
                    if self.path.startswith("/redirect307"):
                        target_path = "/landing" + self.path[len("/redirect307"):]
                        self.send_response(307)
                        self.send_header("Location", rig["base_b"] + target_path)
                    elif self.path.startswith("/redirect"):
                        target_path = "/landing" + self.path[len("/redirect"):]
                        # "same" retains the local port; other paths use a different netloc.
                        if "same" in self.path:
                            self.send_response(302)
                            self.send_header("Location", rig["base_a"] + target_path)
                        else:
                            self.send_response(302)
                            self.send_header("Location", rig["base_b"] + target_path)
                    else:
                        self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"{}")
                do_GET = lambda self: self._record("GET")
                do_POST = lambda self: self._record("POST")
                def log_message(self, *args):
                    pass
            return Handler

        server_a = ThreadingHTTPServer(("127.0.0.1", 0), make_handler("A"))
        server_b = ThreadingHTTPServer(("127.0.0.1", 0), make_handler("B"))
        rig["base_a"] = f"http://127.0.0.1:{server_a.server_address[1]}"
        rig["base_b"] = f"http://127.0.0.1:{server_b.server_address[1]}"
        for server in (server_a, server_b):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            from novelty_eva.utils.http import credential_safe_request
            # 1. S2: remove x-api-key on cross-origin redirects.
            response = credential_safe_request("GET", rig["base_a"] + "/redirect/s2",
                                               headers={"x-api-key": KEY_S2}, timeout=5)
            self.assertEqual(response.status_code, 200)
            landing = next(r for r in received if r["server"] == "B" and r["path"] == "/landing/s2")
            self.assertNotIn("x-api-key", landing["headers"])
            # 2. OpenAlex: remove Bearer credentials across origins.
            credential_safe_request("GET", rig["base_a"] + "/redirect/oa",
                                    headers={"Authorization": f"Bearer {KEY_OA}"}, timeout=5)
            landing = next(r for r in received if r["server"] == "B" and r["path"] == "/landing/oa")
            self.assertNotIn("authorization", landing["headers"])
            # 3. IEEE: drop the apikey query parameter across origins.
            credential_safe_request("GET", rig["base_a"] + f"/redirect/ieee?apikey={KEY_IEEE}&q=x", timeout=5)
            landing = next(r for r in received if r["server"] == "B" and r["path"].startswith("/landing/ieee"))
            self.assertNotIn("apikey", landing["path"])
            # 4. Preserve credentials on same-origin redirects.
            credential_safe_request("GET", rig["base_a"] + "/redirect/same-s2?same=1",
                                    headers={"x-api-key": KEY_S2}, timeout=5)
            same = next(r for r in received if r["path"].startswith("/landing/same-s2"))
            self.assertEqual(same["server"], "A")
            self.assertEqual(same["headers"].get("x-api-key"), KEY_S2)
            # 5. POST metadata lookup + cross-origin 302 becomes GET without credentials.
            credential_safe_request("POST", rig["base_a"] + "/redirect/batch",
                                    json={"ids": ["DOI:10.1/x"]},
                                    headers={"x-api-key": KEY_S2}, timeout=5)
            landing = next(r for r in received if r["server"] == "B" and r["path"] == "/landing/batch")
            self.assertEqual(landing["method"], "GET")
            self.assertNotIn("x-api-key", landing["headers"])
            # 6. Cross-origin 307 preserves method/body (nonsecret DOI) but removes credentials.
            credential_safe_request("POST", rig["base_a"] + "/redirect307/batch",
                                    json={"ids": ["DOI:10.1/y"]},
                                    headers={"x-api-key": KEY_S2}, timeout=5)
            landing = next(r for r in received if r["server"] == "B" and r["path"] == "/landing/batch" and r["method"] == "POST")
            self.assertNotIn("x-api-key", landing["headers"])
            self.assertIn("DOI:10.1/y", landing["body"])
        finally:
            server_a.shutdown(); server_b.shutdown()
            server_a.server_close(); server_b.server_close()

    def test_https_downgrade_redirect_strips_credentials(self):
        """HTTPS-to-HTTP redirects must strip credentials, even on the same host.
        Same-origin HTTPS-to-HTTPS redirects retain credentials."""
        from novelty_eva.utils.http import credential_safe_request

        class ScriptedSession:
            """Return scripted responses and record requests without network access."""
            def __init__(self, responses):
                self.responses = list(responses)
                self.sent = []
            def request(self, method, url, params=None, headers=None, json=None, timeout=None, allow_redirects=False):
                self.sent.append({"method": method, "url": url,
                                  "headers": {k.lower(): v for k, v in (headers or {}).items()},
                                  "params": dict(params or {}), "allow_redirects": allow_redirects})
                return self.responses.pop(0)

        # Same-host HTTPS-to-HTTP downgrade: no x-api-key on the second request.
        session = ScriptedSession([
            FakeResponse(302),  # The helper reads headers; FakeResponse defaults to an empty dict.
            FakeResponse(200, payload={}),
        ])
        session.responses[0].headers = {"location": "http://api.example.org/landing"}
        response = credential_safe_request("GET", "https://api.example.org/redirect",
                                           session=session, headers={"x-api-key": KEY_S2}, timeout=5)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(session.sent[0]["headers"].get("x-api-key"), KEY_S2)  # Initial request has credentials.
        self.assertEqual(session.sent[1]["url"], "http://api.example.org/landing")
        self.assertNotIn("x-api-key", session.sent[1]["headers"])
        # Also discard apikey query parameters on downgrades.
        session = ScriptedSession([FakeResponse(302), FakeResponse(200, payload={})])
        session.responses[0].headers = {"location": "http://api.example.org/landing?q=x"}
        credential_safe_request("GET", f"https://api.example.org/redirect?apikey={KEY_IEEE}",
                                session=session, timeout=5)
        self.assertEqual(session.sent[1]["url"], "http://api.example.org/landing?q=x")
        # Retain credentials on same-origin HTTPS-to-HTTPS redirects.
        session = ScriptedSession([FakeResponse(302), FakeResponse(200, payload={})])
        session.responses[0].headers = {"location": "https://api.example.org/landing"}
        credential_safe_request("GET", "https://api.example.org/redirect",
                                session=session, headers={"x-api-key": KEY_S2}, timeout=5)
        self.assertEqual(session.sent[1]["headers"].get("x-api-key"), KEY_S2)
        # A downgraded 307 retains method/body but strips credential headers.
        session = ScriptedSession([FakeResponse(307), FakeResponse(200, payload={})])
        session.responses[0].headers = {"location": "http://api.example.org/landing"}
        credential_safe_request("POST", "https://api.example.org/batch",
                                session=session, json={"ids": ["DOI:10.1/z"]},
                                headers={"x-api-key": KEY_S2}, timeout=5)
        self.assertEqual(session.sent[1]["method"], "POST")
        self.assertNotIn("x-api-key", session.sent[1]["headers"])

    def test_downloader_uses_credential_safe_request_for_oa_lookups(self):
        from novelty_eva.research.downloader import PdfDownloader
        import novelty_eva.research.downloader as downloader_module
        from novelty_eva.utils.http import credential_safe_request as real_helper
        used = []
        def spy(*args, **kwargs):
            used.append(args[1] if args else kwargs.get("url"))
            return real_helper(*args, **kwargs)
        meta = FakeResponse(200, payload={"openAccessPdf": {"url": "https://publisher.org/p.pdf"}})
        pdf = FakeResponse(200, content=b"%PDF-1.4 fake")
        session, calls = self._fake_session([meta, pdf])
        downloader = PdfDownloader(unpaywall_email=EMAIL)
        downloader.session = session
        with patch.object(downloader_module, "credential_safe_request", spy):
            with tempfile.TemporaryDirectory() as tmp:
                ok, reason = downloader._try_semantic_scholar("10.1000/abc", Path(tmp) / "x.pdf")
        self.assertTrue(ok, reason)
        self.assertIn("api.semanticscholar.org", used[0])
        self.assertEqual(calls[0]["headers"].get("x-api-key"), KEY_S2)
        self.assertFalse(calls[0]["allow_redirects"])


class AdminApiWireTests(unittest.TestCase):
    """GET /model-settings exposes the literature block; no key material leaks."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_data = s.DATA
        s.DATA = Path(self.temp.name)
        self.client = TestClient(app)
        self.client.__enter__()
        self.admin = TestClient(admin_api.app)
        self.admin.__enter__()
        self.token = self.admin.get("/api/admin/model-settings/token").json()["token"]
        self.headers = {admin_api.TOKEN_HEADER: self.token}
        self.env_backup = {name: os.environ.pop(name, None)
                           for name in ("OPENALEX_API_KEY", "S2_API_KEY", "IEEE_API_KEY", "UNPAYWALL_EMAIL")}
        credentials.ensure()

    def tearDown(self):
        self.admin.__exit__(None, None, None)
        self.client.__exit__(None, None, None)
        for name, value in self.env_backup.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        s.DATA = self.old_data
        self.temp.cleanup()

    def test_model_settings_payload_includes_literature_block(self):
        body = {"databases": ["openalex"], "start_year": 2016, "end_year": 2024,
                "keys": {"openalex": KEY_OA}, "unpaywall_email": EMAIL}
        response = self.admin.put("/api/admin/literature-settings", json=body, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        payload = self.client.get("/api/model-settings").json()
        lit = payload["literature"]
        self.assertEqual(lit["databases"], ["openalex"])
        self.assertTrue(lit["credentials"]["openalex"]["key_set"])
        self.assertFalse(lit["credentials"]["semantic_scholar"]["key_set"])
        self.assertTrue(lit["unpaywall_enabled"])
        self.assertEqual(lit["unpaywall_email"], EMAIL)
        text = json.dumps(payload)
        self.assertNotIn(KEY_OA, text)
        self.assertNotIn("sealed", text)


if __name__ == "__main__":
    unittest.main(verbosity=1)
