"""Offline acceptance for field-level space construction and budgeted screening.

No external model, retrieval, or file download is performed.  The paper seed
builder, the worker wiring, and the screening scheduler are exercised with
in-memory fakes / mocked model clients only.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "novelty" / "src"))

from research_eva import literature, module_worker, runs as r, storage as s
from novelty_eva.research.corpus import RecordNormalizer
from novelty_eva.research.domain_seed import DomainSeedBuilder
from novelty_eva.schemas.evaluation import IdeaInput
from novelty_eva.schemas.research import (
    CorpusPaperRecord,
    ResearchQueryPlan,
    ResearchRequest,
    ScopeAdmissionProfile,
    ScopeCard,
)
from novelty_eva.services.taxonomy_research_service import TaxonomyResearchService
from novelty_eva.taxonomy.screening import TaxonomyClaimScopeScreener

PAPER_IDEA = IdeaInput(
    idea_id="input_pdf_p16",
    title="Interactive Explainable Ranking",
    problem_text="Users need a preferred ranking consistent with a weighted combination of criteria.",
    solution_text="Explanation-Rank Resolution with a user-insertion-sort interface.",
)
DOMAIN_IDEA = {
    "domain": "Interactive Multicriteria Decision Support and Explainable Ranking",
    "title": "Interactive multi-criteria decision-making and interpretable ranking research scope",
    "problem_text": "How interactive systems help decision makers elicit preferences over multiple criteria and justify a ranking with weights.",
    "solution_text": "Preference elicitation, criteria and weight modelling, ranking explanation and visualization, and preference-conflict detection and repair form alternative research routes.",
}


class DomainSeedBuilderTests(unittest.TestCase):
    def test_builds_field_level_seed_and_keeps_paper_contribution_separate(self):
        client = Mock(complete=Mock(return_value=json.dumps(DOMAIN_IDEA, ensure_ascii=False)))
        seed = DomainSeedBuilder(client).build(PAPER_IDEA)
        self.assertEqual(seed.domain, DOMAIN_IDEA["domain"])
        self.assertTrue(seed.idea.title.endswith(" research scope"))
        self.assertNotEqual(seed.idea.idea_id, PAPER_IDEA.idea_id)
        self.assertIn("elicit preferences", seed.idea.problem_text)
        self.assertNotIn("Explanation-Rank Resolution", seed.idea.solution_text)
        # The prompt must state the general width test and prohibit turning one
        # paper's mechanism into an admission condition.
        prompt = client.complete.call_args.args[0]
        self.assertIn("different approach", prompt)
        self.assertIn("generic technical words", prompt)
        self.assertIn("not a requirement that every candidate paper must satisfy", prompt)
        payload = json.loads(client.complete.call_args.args[1])
        self.assertEqual(payload["paper_primary_contribution"]["problem_text"], PAPER_IDEA.problem_text)
        # Generic scope criteria must not hard-code papers, system names, or method counts.
        for forbidden in ("Explanation-Rank", "CritLens", "p16", "User Insertion Sort"):
            self.assertNotIn(forbidden, prompt)

    def test_adds_scope_suffix_when_model_omits_it(self):
        output = {**DOMAIN_IDEA, "title": "Interactive interpretable ranking"}
        client = Mock(complete=Mock(return_value=json.dumps(output, ensure_ascii=False)))
        seed = DomainSeedBuilder(client).build(PAPER_IDEA)
        self.assertEqual(seed.idea.title, "Interactive interpretable ranking research scope")

    def test_invalid_output_raises_stage_specific_error(self):
        client = Mock(complete=Mock(return_value="not json"))
        with self.assertRaisesRegex(ValueError, "Domain-level construction description failed"):
            DomainSeedBuilder(client).build(PAPER_IDEA)

    def test_user_domain_is_sent_to_model_and_binds_domain_title_and_prose(self):
        model_output = {
            "domain": "Model-rewritten domain",
            "title": "Model-rewritten title research scope",
            "problem_text": "How interactive tools support preference elicitation.",
            "solution_text": "Preference elicitation and explanation visualization.",
        }
        client = Mock(complete=Mock(return_value=json.dumps(model_output, ensure_ascii=False)))
        seed = DomainSeedBuilder(client).build(PAPER_IDEA, user_domain="Interactive multi-criteria decision support")
        payload = json.loads(client.complete.call_args.args[1])
        self.assertEqual(payload["declared_domain"], "Interactive multi-criteria decision support")
        prompt = client.complete.call_args.args[0]
        self.assertIn("declared_domain is non-empty", prompt)
        self.assertIn("Do not replace, broaden, narrow, or rename", prompt)
        # Domain, title, and final landscape name must reflect the user-selected domain.
        self.assertEqual(seed.domain, "Interactive multi-criteria decision support")
        self.assertIn("Interactive multi-criteria decision support", seed.idea.title)
        self.assertEqual(seed.declared_domain, "Interactive multi-criteria decision support")
        self.assertEqual(seed.domain_source, "user")

    def test_empty_user_domain_keeps_model_inference(self):
        client = Mock(complete=Mock(return_value=json.dumps(DOMAIN_IDEA, ensure_ascii=False)))
        seed = DomainSeedBuilder(client).build(PAPER_IDEA, user_domain="  ")
        payload = json.loads(client.complete.call_args.args[1])
        self.assertEqual(payload["declared_domain"], "")
        self.assertEqual(seed.domain, DOMAIN_IDEA["domain"])
        self.assertEqual(seed.domain_source, "inferred_from_paper")


class SeedArtifactWiringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.prepared = self.root / "prepared"
        self.prepared.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def write_prepared(self, *, with_domain=True):
        (self.prepared / "paper_source.json").write_text(json.dumps({
            "paper_id": "input_pdf_p16", "title": PAPER_IDEA.title, "sha256": "sha-p16",
        }), encoding="utf-8")
        (self.prepared / "idea.json").write_text(PAPER_IDEA.model_dump_json(), encoding="utf-8")
        if with_domain:
            domain_idea = IdeaInput(
                idea_id="domain_input_pdf_p16", title=DOMAIN_IDEA["title"],
                problem_text=DOMAIN_IDEA["problem_text"], solution_text=DOMAIN_IDEA["solution_text"],
            )
            (self.prepared / "domain_idea.json").write_text(domain_idea.model_dump_json(), encoding="utf-8")
            (self.prepared / "domain_seed.json").write_text(json.dumps({
                "domain": DOMAIN_IDEA["domain"], "idea": domain_idea.model_dump(mode="json"),
                "generator_contract": "domain_scope_seed.v1",
                "source": {"sha256": "sha-p16", "paper_contribution_file": "idea.json"},
            }, ensure_ascii=False), encoding="utf-8")

    def test_resolver_separates_build_and_evaluation_inputs(self):
        self.write_prepared()
        resolved = module_worker.resolve_seed_inputs(self.prepared)
        self.assertEqual(resolved["build_idea_path"].name, "domain_idea.json")
        self.assertEqual(resolved["evaluation_idea_path"].name, "idea.json")
        self.assertEqual(resolved["domain"], DOMAIN_IDEA["domain"])
        self.assertEqual(resolved["domain_source"], "inferred_from_paper")
        # Build command consumes the domain idea and explicitly carries the domain.
        settings = {"min_papers": 10, "max_papers": 30, "max_candidates": 40}
        command = module_worker.build_command(
            settings,
            {"start_year": 2018, "end_year": 2026, "databases": ["openalex"], "unpaywall_email": ""},
            resolved["build_idea_path"], Path("out"), domain=resolved["domain"],
        )
        self.assertEqual(command[command.index("--idea") + 1], str(resolved["build_idea_path"]))
        self.assertEqual(command[command.index("--domain") + 1], DOMAIN_IDEA["domain"])

    def test_explicit_user_domain_wins(self):
        self.write_prepared()
        resolved = module_worker.resolve_seed_inputs(self.prepared, user_domain="User-defined area")
        self.assertEqual(resolved["domain"], "User-defined area")
        self.assertEqual(resolved["domain_source"], "user")

    def test_archive_declares_user_domain_and_resolver_prefers_it(self):
        self.write_prepared()
        archive = json.loads((self.prepared / "domain_seed.json").read_text(encoding="utf-8"))
        archive.update({"declared_domain": "User-defined area", "domain_source": "user",
                        "source": {**archive.get("source", {}), "requested_domain": "User-defined area"}})
        (self.prepared / "domain_seed.json").write_text(json.dumps(archive, ensure_ascii=False), encoding="utf-8")
        resolved = module_worker.resolve_seed_inputs(self.prepared)
        self.assertEqual(resolved["domain"], "User-defined area")
        self.assertEqual(resolved["domain_source"], "user")

    def test_missing_domain_seed_is_a_build_failure_without_fallback(self):
        self.write_prepared(with_domain=False)
        with self.assertRaises(module_worker.BuildFailure) as raised:
            module_worker.resolve_seed_inputs(self.prepared)
        self.assertEqual(raised.exception.category, "model_failure")
        self.assertIn("without falling back", str(raised.exception))


class WorkflowWiringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run_dir = self.root / "run"
        (self.root / "materials").mkdir()
        (self.root / "materials" / "paper.pdf").write_bytes(b"%PDF-1.4 sample")
        self.commands = []

    def tearDown(self):
        self.temp.cleanup()

    def fake_execute(self, run, command, stage, extra_env=None, remove_env=None):
        self.commands.append(list(command))
        if "prepare-paper-input" in command:
            prepared = Path(command[command.index("--output-dir") + 1])
            prepared.mkdir(parents=True, exist_ok=True)
            (prepared / "paper_source.json").write_text(json.dumps({
                "paper_id": "input_pdf_p16", "title": PAPER_IDEA.title, "sha256": "sha-p16",
            }), encoding="utf-8")
            (prepared / "idea.json").write_text(PAPER_IDEA.model_dump_json(), encoding="utf-8")
            domain_idea = IdeaInput(idea_id="domain_input_pdf_p16", title=DOMAIN_IDEA["title"],
                                    problem_text=DOMAIN_IDEA["problem_text"], solution_text=DOMAIN_IDEA["solution_text"])
            (prepared / "domain_idea.json").write_text(domain_idea.model_dump_json(), encoding="utf-8")
            (prepared / "domain_seed.json").write_text(json.dumps({
                "domain": DOMAIN_IDEA["domain"], "idea": domain_idea.model_dump(mode="json"),
                "source": {"sha256": "sha-p16"},
            }, ensure_ascii=False), encoding="utf-8")
            (prepared / "seed_identity.json").write_text(json.dumps({"title": PAPER_IDEA.title}), encoding="utf-8")
        elif "auto-research" in command:
            construction = Path(command[command.index("--runs-dir") + 1])
            collection = construction / "corpus_collection_fake"
            space = collection / "space"
            space.mkdir(parents=True)
            for name in ("problem_taxonomy.json", "solution_taxonomy.json", "contribution_edges.json"):
                (space / name).write_text("{}", encoding="utf-8")
            (collection / "space_manifest.json").write_text(json.dumps({"status": "space_built"}), encoding="utf-8")
        elif "validate-space" in command:
            return json.dumps({"valid": True})
        elif "evaluate-space" in command:
            evaluation = Path(command[command.index("--output-dir") + 1])
            evaluation.mkdir(parents=True, exist_ok=True)
            (evaluation / "summary.json").write_text(json.dumps({"cases": []}), encoding="utf-8")
        return ""

    def test_build_consumes_domain_idea_while_evaluation_consumes_paper_idea(self):
        settings = {
            "enabled": True, "mode": "build", "input": "idea", "idea_source": "paper",
            "space_path": "", "reuse_run_id": "", "idea": {"title": "", "problem_text": "", "solution_text": ""},
            "domain": "", "min_papers": 10, "max_papers": 30, "max_candidates": 40,
        }
        run = {
            "id": "r1", "task_id": "t1", "module": "novelty", "mode": "build",
            "config": json.dumps({"settings": settings, "inputs": {"paper": "paper.pdf"}}),
        }
        literature_config = {"start_year": 2018, "end_year": 2026, "databases": ["openalex"], "unpaywall_email": ""}
        with patch.object(module_worker, "execute", side_effect=self.fake_execute), \
             patch.object(module_worker.r, "run_dir", return_value=self.run_dir), \
             patch.object(module_worker.s, "task_dir", return_value=self.root), \
             patch.object(module_worker.r, "update"), \
             patch.object(module_worker.r, "event"), \
             patch.object(module_worker.model_config, "resolve", return_value={"configured": True}), \
             patch.object(module_worker.model_config, "snapshot", return_value={}), \
             patch.object(module_worker.model_config, "child_environment", return_value={}), \
             patch.object(module_worker.model_config, "child_env_removals", return_value=[]), \
             patch.object(literature, "resolve", return_value=literature_config), \
             patch.object(literature, "snapshot", return_value={}), \
             patch.object(literature, "errors", return_value=[]), \
             patch.object(literature, "check", return_value={"available": True, "results": [], "partial": False}), \
             patch.object(literature, "child_environment", return_value={}), \
             patch.object(module_worker, "freeze_space", side_effect=lambda run, source: source), \
             patch.object(module_worker.a, "novelty", return_value={"ok": True}):
            result, status = module_worker.workflow(run)

        self.assertEqual(status, "completed")
        auto = next(command for command in self.commands if "auto-research" in command)
        self.assertTrue(auto[auto.index("--idea") + 1].endswith("domain_idea.json"))
        self.assertEqual(auto[auto.index("--domain") + 1], DOMAIN_IDEA["domain"])
        evaluate = next(command for command in self.commands if "evaluate-space" in command)
        self.assertTrue(evaluate[evaluate.index("--idea") + 1].endswith("idea.json"))
        self.assertNotIn("domain_idea.json", evaluate[evaluate.index("--idea") + 1])
        sources = json.loads((self.run_dir / "space_sources.json").read_text(encoding="utf-8"))
        self.assertEqual(sources["construction"]["build_input"], "domain_seed")
        self.assertEqual(sources["construction"]["domain"], DOMAIN_IDEA["domain"])
        self.assertEqual(sources["construction"]["domain_source"], "inferred_from_paper")
        self.assertEqual(sources["construction"]["idea"]["idea_id"], "domain_input_pdf_p16")
        self.assertEqual(sources["construction"]["paper_contribution"]["idea_id"], PAPER_IDEA.idea_id)
        self.assertEqual(sources["evaluation"]["idea"]["idea_id"], PAPER_IDEA.idea_id)


def _scope_card() -> ScopeCard:
    return ScopeCard(
        display_name="Interactive Multicriteria Decision Support",
        research_object="Interactive decision support that couples preference elicitation, ranking, and weighted explanations.",
        contribution_boundary="Primary contributions that advance interactive preference elicitation, ranking explanation, or conflict repair.",
        application_boundary="External-domain work only when it introduces a reusable mechanism or controlled evidence about that mechanism.",
        exclusion_boundary="Exclude generic ranking optimization, deployment, and application workflows without a decision-support mechanism.",
        coverage_topics=["Preference elicitation", "Ranking explanation"],
        admission_profile=ScopeAdmissionProfile(
            allowed_claim_forms=["method", "system", "evaluation"],
            allowed_operating_contexts=["inference_or_runtime", "analysis_or_measurement"],
            requires_reusable_claim=True,
        ),
    )


    def test_resume_runs_screen_build_and_evaluation_from_saved_artifacts(self):
        settings = {
            "enabled": True, "mode": "build", "input": "idea", "idea_source": "paper",
            "space_path": "", "reuse_run_id": "", "idea": {"title": "", "problem_text": "", "solution_text": ""},
            "domain": "", "min_papers": 10, "max_papers": 30, "max_candidates": 40,
        }
        run = {"id": "r2", "task_id": "t1", "module": "novelty", "mode": "build",
               "config": json.dumps({"settings": settings, "inputs": {"paper": "paper.pdf"}})}
        output = self.run_dir / "output"
        seed = output / "seed_input"
        seed.mkdir(parents=True)
        (seed / "paper_source.json").write_text(json.dumps({
            "paper_id": "input_pdf_p16", "title": PAPER_IDEA.title, "sha256": "sha-p16",
        }), encoding="utf-8")
        (seed / "idea.json").write_text(PAPER_IDEA.model_dump_json(), encoding="utf-8")
        domain_idea = IdeaInput(idea_id="domain_input_pdf_p16", title=DOMAIN_IDEA["title"],
                                problem_text=DOMAIN_IDEA["problem_text"], solution_text=DOMAIN_IDEA["solution_text"])
        (seed / "domain_idea.json").write_text(domain_idea.model_dump_json(), encoding="utf-8")
        (seed / "domain_seed.json").write_text(json.dumps({
            "domain": DOMAIN_IDEA["domain"], "idea": domain_idea.model_dump(mode="json"),
            "domain_source": "inferred_from_paper", "source": {"sha256": "sha-p16"},
        }, ensure_ascii=False), encoding="utf-8")
        (output / "space_sources.json").write_text(json.dumps({
            "idea_source": "paper",
            "construction": {"idea_source": "paper", "domain": DOMAIN_IDEA["domain"],
                             "domain_source": "inferred_from_paper", "seed_paper": {"sha256": "sha-p16"}},
            "evaluation": {"input": "idea", "reused_seed_extraction": False},
        }, ensure_ascii=False), encoding="utf-8")
        collection = output / "construction" / "corpus_collection_resume"
        (collection / "candidate_pool").mkdir(parents=True)
        (collection / "space").mkdir()
        (collection / "candidate_pool" / "merged_candidates.csv").write_text("record_id\n", encoding="utf-8")
        manifest = collection / "space_manifest.json"
        manifest.write_text(json.dumps({
            "status": "screening_incomplete", "merged_candidate_count": 40,
            "screened_this_round_count": 15, "screened_cumulative_count": 15,
            "pending_record_count": 25, "eligible_record_count": 15,
            "selection_config": {"min_space_papers": 10, "max_space_papers": 30},
        }), encoding="utf-8")
        (self.run_dir / "control").mkdir()
        (self.run_dir / "control" / "resume.json").write_text(json.dumps({"action": "continue_screening"}), encoding="utf-8")

        def resume_execute(run, command, stage, extra_env=None, remove_env=None):
            self.commands.append(list(command))
            if "screen-space" in command:
                state = json.loads(manifest.read_text(encoding="utf-8"))
                state.update({"status": "screening_completed", "pending_record_count": 0,
                              "screened_cumulative_count": 40, "eligible_record_count": 40})
                manifest.write_text(json.dumps(state), encoding="utf-8")
            elif "build-space" in command:
                state = json.loads(manifest.read_text(encoding="utf-8"))
                state["status"] = "space_built"
                manifest.write_text(json.dumps(state), encoding="utf-8")
            elif "validate-space" in command:
                return json.dumps({"valid": True})
            elif "evaluate-space" in command:
                evaluation = Path(command[command.index("--output-dir") + 1])
                evaluation.mkdir(parents=True, exist_ok=True)
                (evaluation / "summary.json").write_text(json.dumps({"cases": []}), encoding="utf-8")
            return ""

        with patch.object(module_worker, "execute", side_effect=resume_execute), \
             patch.object(module_worker.r, "run_dir", return_value=self.run_dir), \
             patch.object(module_worker.s, "task_dir", return_value=self.root), \
             patch.object(module_worker.r, "update"), \
             patch.object(module_worker.r, "event"), \
             patch.object(module_worker.model_config, "resolve", return_value={"configured": True}), \
             patch.object(module_worker.model_config, "snapshot", return_value={}), \
             patch.object(module_worker.model_config, "child_environment", return_value={}), \
             patch.object(module_worker.model_config, "child_env_removals", return_value=[]), \
             patch.object(module_worker, "freeze_space", side_effect=lambda run, source: source), \
             patch.object(module_worker.a, "novelty", return_value={"ok": True}):
            _, status = module_worker.workflow(run)

        self.assertEqual(status, "completed")
        self.assertFalse(any("prepare-paper-input" in command for command in self.commands))
        screen = next(command for command in self.commands if "screen-space" in command)
        self.assertIn("--continue", screen)
        build = next(command for command in self.commands if "build-space" in command)
        self.assertIn(collection.name, build)
        evaluate = next(command for command in self.commands if "evaluate-space" in command)
        self.assertTrue(evaluate[evaluate.index("--idea") + 1].endswith("idea.json"))
        self.assertFalse((self.run_dir / "control" / "resume.json").exists())
        self.assertTrue((self.run_dir / "control" / "resume_used.json").is_file())


class ResumeApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from research_eva.api import app
        self.temp = tempfile.TemporaryDirectory(); self.old = s.DATA; s.DATA = Path(self.temp.name)
        self.client = TestClient(app); self.client.__enter__()
        r.init()

    def tearDown(self):
        self.client.__exit__(None, None, None); s.DATA = self.old; self.temp.cleanup()

    def seed_run(self, status="screening_incomplete", *, pending=25, eligible=15, with_scope=False):
        tid, rid = "t1", "r1"
        directory = s.task_dir(tid) / "runs" / rid
        collection = directory / "output" / "construction" / "corpus_collection_x"
        (collection / "candidate_pool").mkdir(parents=True)
        (collection / "candidate_pool" / "merged_candidates.csv").write_text("record_id\n", encoding="utf-8")
        manifest = {"status": status, "merged_candidate_count": 40,
                    "screened_this_round_count": 15, "screened_cumulative_count": 15,
                    "pending_record_count": pending, "eligible_record_count": eligible,
                    "selection_config": {"min_space_papers": 10, "max_space_papers": 30}}
        (collection / "space_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if with_scope:
            (collection / "scope_card.json").write_text("{}", encoding="utf-8")
            (collection / "candidate_pool" / "space_records.csv").write_text("record_id\n", encoding="utf-8")
            (collection / "reports").mkdir()
            (collection / "reports" / "screening_report.json").write_text(json.dumps(
                {"counts": {"eligible_pass_rate": 0.5}}), encoding="utf-8")
        settings = {"enabled": True, "mode": "build", "input": "paper", "idea_source": "paper",
                    "idea": {}, "domain": "", "min_papers": 10, "max_papers": 30, "max_candidates": 20}
        with s.connect() as db:
            db.execute("INSERT INTO module_runs(id,task_id,module,mode,status,created,updated,config,stage,build_status,evaluation_status) "
                       "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       (rid, tid, "novelty", "build", "failed", s.now(), s.now(),
                        json.dumps({"settings": settings, "inputs": {"paper": "paper.pdf"}}),
                        "Filtering incomplete", "paused", "not_run"))
        return tid, rid, collection

    def test_continue_from_historically_failed_run_is_offered_and_idempotent(self):
        tid, rid, collection = self.seed_run()
        detail = self.client.get(f"/api/evaluations/{tid}/runs/{rid}").json()
        self.assertEqual(detail["resume"]["actions"][0]["id"], "continue_screening")
        self.assertEqual(detail["resume"]["counts"]["pending_record_count"], 25)
        with patch("research_eva.runs._launch") as launch:
            first = self.client.post(f"/api/evaluations/{tid}/runs/{rid}/resume", json={"action": "continue_screening"})
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(first.json()["status"], "queued")
            second = self.client.post(f"/api/evaluations/{tid}/runs/{rid}/resume", json={"action": "continue_screening"})
            self.assertEqual(second.status_code, 200, second.text)
            self.assertEqual(launch.call_count, 1)
        request = json.loads((r.run_dir(r.get(rid)) / "control" / "resume.json").read_text(encoding="utf-8"))
        self.assertEqual(request["action"], "continue_screening")

    def test_scope_accept_requires_exhausted_pool_and_is_exposed(self):
        tid, rid, _ = self.seed_run("screening_scope_review_required", pending=0, eligible=40, with_scope=True)
        detail = self.client.get(f"/api/evaluations/{tid}/runs/{rid}").json()
        self.assertEqual(detail["resume"]["actions"][0]["id"], "accept_over_limit")
        self.assertEqual(detail["resume"]["counts"]["eligible_pass_rate"], 0.5)
        with patch("research_eva.runs._launch"):
            response = self.client.post(f"/api/evaluations/{tid}/runs/{rid}/resume", json={"action": "accept_over_limit"})
        self.assertEqual(response.status_code, 200, response.text)

    def test_insufficient_and_unknown_actions_have_no_continue_button(self):
        tid, rid, _ = self.seed_run("screening_insufficient", pending=0, eligible=5)
        detail = self.client.get(f"/api/evaluations/{tid}/runs/{rid}").json()
        self.assertEqual(detail["resume"]["actions"], [])
        with patch("research_eva.runs._launch"):
            response = self.client.post(f"/api/evaluations/{tid}/runs/{rid}/resume", json={"action": "continue_screening"})
        self.assertEqual(response.status_code, 409)


class RealWorkerResumeTests(unittest.TestCase):
    """Real API request -> real supervisor subprocess -> real CLI pause state."""

    def setUp(self):
        from fastapi.testclient import TestClient
        from research_eva.api import app
        self.temp = tempfile.TemporaryDirectory(); self.old = s.DATA; s.DATA = Path(self.temp.name)
        self.env = patch.dict("os.environ", {
            "NOVELTY_QWEN_BASE_URL": "http://127.0.0.1:1/v1", "NOVELTY_QWEN_API_KEY": "test",
            "NOVELTY_QWEN_MODEL": "fake", "OPENAI_BASE_URL": "http://127.0.0.1:1/v1",
            "OPENAI_API_KEY": "test",
        })
        self.env.start()
        self.client = TestClient(app); self.client.__enter__()
        r.init()

    def tearDown(self):
        self.client.__exit__(None, None, None); self.env.stop()
        s.DATA = self.old; self.temp.cleanup()

    def seed(self):
        tid, rid = "t1", "r1"
        directory = s.task_dir(tid) / "runs" / rid
        collection = directory / "output" / "construction" / "corpus_collection_real"
        pool = collection / "candidate_pool"
        pool.mkdir(parents=True)
        request = ResearchRequest(idea=PAPER_IDEA, domain="Interactive Multicriteria Decision Support",
                                  max_candidates=10, min_space_papers=10, max_space_papers=30)
        records = [CorpusPaperRecord(record_id=f"r{i}", title=f"Paper {i}", abstract="abstract",
                                     source_db="openalex") for i in range(2)]
        normalizer = RecordNormalizer()
        normalizer.write_csv(records, pool / "automatic_candidates.csv")
        normalizer.write_csv(records, pool / "merged_candidates.csv")
        screened = [record.model_copy(update={"screening_status": "out_of_scope",
                                               "screening_relevance_tier": "irrelevant",
                                               "screening_reason": "off scope",
                                               "screening_reviewed": True}) for record in records]
        normalizer.write_csv(screened, pool / "screened_records.csv")
        (collection / "collection_manifest.json").write_text(json.dumps({
            "schema_version": "2.2",
            "request": request.model_dump(mode="json"),
            "query_plan": ResearchQueryPlan(primary_query="interactive ranking").model_dump(mode="json"),
            "scope_card": _scope_card().model_dump(mode="json"),
        }), encoding="utf-8")
        (collection / "space_manifest.json").write_text(json.dumps({
            "status": "screening_incomplete", "merged_candidate_count": 2,
            "screened_this_round_count": 0, "screened_cumulative_count": 2,
            "pending_record_count": 2, "eligible_record_count": 0,
            "selection_config": {"min_space_papers": 10, "max_space_papers": 30},
        }), encoding="utf-8")
        (directory / "control").mkdir()
        (directory / "control" / "resume.json").write_text(json.dumps({"action": "continue_screening"}), encoding="utf-8")
        settings = {"enabled": True, "mode": "build", "input": "idea", "idea_source": "manual",
                    "idea": {"title": "t", "problem_text": "p", "solution_text": "s"},
                    "domain": "Interactive Multicriteria Decision Support",
                    "min_papers": 10, "max_papers": 30, "max_candidates": 10,
                    "reasoning": {"credential_id": "", "model": ""}, "construction": {"credential_id": "", "model": ""}}
        with s.connect() as db:
            db.execute("INSERT INTO module_runs(id,task_id,module,mode,status,created,updated,config,stage,build_status,evaluation_status) "
                       "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       (rid, tid, "novelty", "build", "failed", s.now(), s.now(),
                        json.dumps({"settings": settings, "inputs": {}}),
                        "Filtering incomplete", "paused", "not_run"))
        return tid, rid

    def test_real_resume_process_pauses_with_out_of_scope_candidates(self):
        import time
        tid, rid = self.seed()
        response = self.client.post(f"/api/evaluations/{tid}/runs/{rid}/resume", json={"action": "continue_screening"})
        self.assertEqual(response.status_code, 200, response.text)
        deadline = time.time() + 30
        detail = response.json()
        while time.time() < deadline and detail["status"] in {"queued", "running"}:
            time.sleep(0.3)
            detail = self.client.get(f"/api/evaluations/{tid}/runs/{rid}").json()
        self.assertEqual(detail["status"], "screening_insufficient", detail.get("error"))
        self.assertEqual(detail["build_status"], "paused")
        self.assertEqual(detail["resume"]["actions"], [])
        self.assertEqual(detail["resume"]["counts"]["pending_record_count"], 0)
        self.assertTrue((r.run_dir(r.get(rid)) / "control" / "resume_used.json").is_file())


class RetrievalStageTests(unittest.TestCase):
    def test_returned_source_filtered_local_retained_and_unique_are_distinct(self):
        from novelty_eva.research.corpus import CorpusSearchService
        service = CorpusSearchService()
        records = [
            CorpusPaperRecord(record_id="a", title="Alpha beta", abstract="alpha method", doi="10.1/x", source_db="openalex"),
            CorpusPaperRecord(record_id="b", title="Alpha only", abstract="alpha", doi="10.1/y", source_db="openalex"),
            CorpusPaperRecord(record_id="c", title="Alpha beta", abstract="alpha method", doi="10.1/x", source_db="semantic_scholar"),
        ]
        def openalex(query, start, end, max_results):
            service._last_returned[("openalex", query)] = 5
            return records[:2]
        def s2(query, start, end, max_results):
            service._last_returned[("semantic_scholar", query)] = 3
            return records[2:]
        with patch.object(service, "search_openalex", side_effect=openalex), \
             patch.object(service, "search_semantic_scholar", side_effect=s2):
            merged = service.search(
                "alpha beta", ["openalex", "semantic_scholar"], 2020, 2026, 10,
                source_queries={"openalex": "alpha beta", "semantic_scholar": "alpha beta"},
                source_query_groups={"openalex": (("alpha",),), "semantic_scholar": (("alpha",),)},
            )
        diagnostics = service.diagnostics
        self.assertEqual([item["returned_records"] for item in diagnostics], [5, 3])
        self.assertEqual([item["source_filtered_records"] for item in diagnostics], [2, 1])
        self.assertEqual([item["records"] for item in diagnostics], [2, 1])
        self.assertEqual(len(merged), 3)
        unique = RecordNormalizer().normalize(merged)
        self.assertEqual(len(unique), 2, "cross-query duplicate must collapse only at dedup stage")


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.old = s.DATA; s.DATA = self.root

    def tearDown(self):
        s.DATA = self.old; self.temp.cleanup()

    def stats_run(self, manifest):
        collection = s.task_dir("t1") / "runs" / "r1" / "output" / "construction" / "corpus_stats"
        collection.mkdir(parents=True)
        (collection / "space_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return {"id": "r1", "task_id": "t1", "module": "novelty", "mode": "build", "legacy": 0}

    def test_stage_counts_are_separate_and_unknowns_stay_none(self):
        manifest = {
            "status": "space_built",
            "automatic_returned_record_count": 900,
            "automatic_source_filtered_record_count": 700,
            "automatic_local_retained_record_count": 500,
            "automatic_candidate_count": 320,
            "merged_candidate_count": 340,
            "screened_this_round_count": 40,
            "screened_cumulative_count": 340,
            "pending_record_count": 0,
            "eligible_record_count": 90,
            "selected_for_build_count": 90,
            "build_funnel": {"selected_for_build_count": 90, "downloaded_pdf_count": 70,
                             "parsed_paper_count": 65, "extracted_paper_count": 60,
                             "admitted_paper_count": 55, "final_space_paper_count": 52},
            "retrieval_diagnostics": [
                {"database": "openalex", "query": "q", "returned_records": 500,
                 "source_filtered_records": 400, "records": 300, "error": ""},
                {"database": "openalex", "query": "q", "returned_records": 400,
                 "source_filtered_records": 300, "records": 200, "error": ""},
            ],
        }
        stats = r.statistics(self.stats_run(manifest))
        self.assertEqual(stats["retrieval"]["returned_records"], 900)
        self.assertEqual(stats["retrieval"]["source_filtered_records"], 700)
        self.assertEqual(stats["retrieval"]["local_retained_records"], 500)
        self.assertEqual(stats["retrieval"]["merged_candidates"], 340)
        self.assertEqual(stats["screening"]["eligible_record_count"], 90)
        self.assertEqual(stats["screening"]["selected_for_build_count"], 90)
        self.assertEqual(stats["build"]["final_space_paper_count"], 52)

    def test_historical_manifest_does_not_fill_unknowns_with_zero(self):
        stats = r.statistics(self.stats_run({"status": "screening_insufficient",
                                             "automatic_raw_record_count": 669,
                                             "automatic_candidate_count": 40,
                                             "merged_candidate_count": 40,
                                             "eligible_record_count": 0,
                                             "selection_config": {"min_space_papers": 15, "max_space_papers": 30},
                                             "retrieval_diagnostics": [{"database": "openalex", "records": 29, "error": ""}]}))
        self.assertEqual(stats["retrieval"]["local_retained_records"], 669)
        self.assertIsNone(stats["retrieval"]["returned_records"])
        self.assertIsNone(stats["screening"]["screened_this_round_count"])
        self.assertIsNone(stats["build"]["final_space_paper_count"])


class ScreeningBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.calls: list[list[str]] = []

    def tearDown(self):
        self.temp.cleanup()

    def service(self, count, *, budget, minimum, maximum):
        request = ResearchRequest(
            idea=PAPER_IDEA, domain="Interactive Multicriteria Decision Support",
            max_candidates=budget, min_space_papers=minimum, max_space_papers=maximum,
        )
        service = TaxonomyResearchService(request, self.root / "runs", run_dir=self.root / "collection",
                                          model_router=Mock())
        pool = self.root / "collection" / "candidate_pool"
        pool.mkdir(parents=True, exist_ok=True)
        records = [
            CorpusPaperRecord(record_id=f"r{i:03d}", title=f"Paper {i}", abstract="abstract", source_db="openalex")
            for i in range(count)
        ]
        service.normalizer.write_csv(records, pool / "merged_candidates.csv")
        service.normalizer.write_csv(records[:1], pool / "automatic_candidates.csv")
        (self.root / "collection" / "collection_manifest.json").write_text(json.dumps({
            "schema_version": "2.2",
            "request": request.model_dump(mode="json"),
            "query_plan": ResearchQueryPlan(primary_query="interactive ranking").model_dump(mode="json"),
            "scope_card": _scope_card().model_dump(mode="json"),
        }), encoding="utf-8")
        (self.root / "collection" / "space_manifest.json").write_text(json.dumps({"status": "corpus_merged"}), encoding="utf-8")
        return service

    @staticmethod
    def fake_screen(screener, records, scope, coverage_topics=None, **kwargs):
        return [record.model_copy(update={
            "screening_status": "eligible",
            "screening_relevance_tier": "direct",
            "screening_reason": "directly advances the field problem",
            "screening_coverage_topics": "Preference elicitation",
        }) for record in records]

    def manifest(self):
        return json.loads((self.root / "collection" / "space_manifest.json").read_text(encoding="utf-8"))

    def run_round(self, service, **kwargs):
        def tracking(screener, records, scope, coverage_topics=None, **inner):
            self.calls.append([record.record_id for record in records])
            return self.fake_screen(screener, records, scope, coverage_topics, **inner)
        with patch.object(TaxonomyClaimScopeScreener, "screen", tracking):
            service.screen_space(**kwargs)
        return self.manifest()

    def test_budgeted_rounds_keep_pending_candidates_and_never_repeat(self):
        service = self.service(55, budget=20, minimum=10, maximum=50)
        first = self.run_round(service)
        self.assertEqual(first["status"], "screening_incomplete")
        self.assertEqual(first["screened_this_round_count"], 20)
        self.assertEqual(first["screened_cumulative_count"], 20)
        self.assertEqual(first["pending_record_count"], 35)
        self.assertEqual([len(batch) for batch in self.calls], [20])
        self.assertFalse((self.root / "collection" / "candidate_pool" / "space_records.csv").exists())

        second = self.run_round(service, continue_screening=True)
        self.assertEqual(second["screened_cumulative_count"], 40)
        self.assertEqual(second["pending_record_count"], 15)
        third = self.run_round(service, continue_screening=True)
        self.assertEqual(third["screened_cumulative_count"], 55)
        self.assertEqual(third["pending_record_count"], 0)
        self.assertEqual(third["status"], "screening_scope_review_required")
        self.assertEqual(third["eligible_record_count"], 55)
        report = json.loads((self.root / "collection" / "reports" / "screening_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["counts"]["merged_candidate_count"], 55)
        self.assertEqual(report["counts"]["screened_cumulative_count"], 55)
        self.assertEqual(report["counts"]["pending_record_count"], 0)
        self.assertEqual(report["counts"]["eligible_record_count"], 55)
        self.assertEqual(report["counts"]["eligible_pass_rate"], 1.0)
        self.assertEqual(len(report["representative_eligible"]), 10)
        self.assertEqual(report["selection_limits"]["max_space_papers"], 50)

        accepted = self.run_round(service, accept_over_limit=True)
        self.assertEqual(accepted["status"], "screening_completed")
        flat = [record_id for batch in self.calls for record_id in batch]
        self.assertEqual(len(flat), 55)
        self.assertEqual(len(set(flat)), 55)
        rows = service.normalizer.from_csv(self.root / "collection" / "candidate_pool" / "space_records.csv")
        self.assertEqual(len(rows), 55)

    def test_explicit_budget_is_respected_and_rest_is_persisted(self):
        service = self.service(100, budget=40, minimum=10, maximum=200)
        manifest = self.run_round(service)
        self.assertEqual(manifest["status"], "screening_incomplete")
        self.assertEqual(len(self.calls[0]), 40)
        self.assertEqual(manifest["pending_record_count"], 60)
        merged = service.normalizer.from_csv(
            self.root / "collection" / "candidate_pool" / "merged_candidates.csv")
        self.assertEqual(len(merged), 100)
        pending = service.normalizer.from_csv(
            self.root / "collection" / "candidate_pool" / "pending_candidates.csv")
        self.assertEqual(len(pending), 60)
        self.assertFalse({record.record_id for record in pending} & set(self.calls[0]))

    def test_insufficient_after_exhausting_pool_preserves_decisions(self):
        service = self.service(5, budget=20, minimum=10, maximum=30)
        manifest = self.run_round(service)
        self.assertEqual(manifest["status"], "screening_insufficient")
        self.assertEqual(manifest["pending_record_count"], 0)
        self.assertEqual(manifest["eligible_record_count"], 5)
        self.assertIn("Insufficient references", manifest["screening_message"])
        self.assertFalse((self.root / "collection" / "candidate_pool" / "space_records.csv").exists())
        eligible = service.normalizer.from_csv(
            self.root / "collection" / "candidate_pool" / "eligible_records.csv")
        self.assertEqual(len(eligible), 5)


if __name__ == "__main__":
    unittest.main()
