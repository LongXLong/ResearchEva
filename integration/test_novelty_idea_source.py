"""Novelty space-construction idea source (paper extraction / manual) contract tests.

All fixtures are synthetic contract samples; no real model or retrieval call is made.
"""
import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'novelty' / 'src'))
from fastapi.testclient import TestClient
from research_eva import storage as s, runs as r
from research_eva.api import app
from test_integration import archive, pdf
from sample_contracts import sample_archive, seed_run

from novelty_eva.schemas.research import CorpusPaperRecord, ResearchRequest, SeedPaperIdentity
from novelty_eva.schemas.evaluation import IdeaInput
from novelty_eva.schemas.taxonomy import PaperContributionDraft, PaperTaxonomyExtraction, TaxonomyIdeaCard
from novelty_eva.schemas.research import EvidencePackSection, PaperEvidencePack
from novelty_eva.schemas.common import EvidenceInstance
from novelty_eva.cli import _load_prepared_paper_input
from novelty_eva.services.taxonomy_research_service import TaxonomyResearchService

IDEA = {'title': 'SAMPLE IDEA', 'problem_text': 'SAMPLE problem', 'solution_text': 'SAMPLE solution'}

def build_settings(**overrides):
    settings = {'enabled': True, 'mode': 'build', 'input': 'paper', 'idea_source': 'paper',
                'space_path': '', 'reuse_run_id': '', 'idea': {'title': '', 'problem_text': '', 'solution_text': ''},
                'domain': 'Example area', 'min_papers': 10, 'max_papers': 30, 'max_candidates': 120,
                'reasoning': {'credential_id': '', 'model': ''}, 'construction': {'credential_id': '', 'model': ''}}
    settings.update(overrides)
    return settings

def paper_archive():
    return archive({'paper.pdf': pdf()})

class NoveltyIdeaSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.old = s.DATA; s.DATA = Path(self.temp.name)
        self.client = TestClient(app); self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None); s.DATA = self.old; self.temp.cleanup()

    def create(self, files=None, novelty=None, inputs=None):
        upload = self.client.post('/api/packages/upload', files={'archive': ('sample.zip', files or paper_archive())})
        self.assertEqual(upload.status_code, 200, upload.text)
        modules = {'fidelity': {'enabled': False, 'mode': 'presence'}, 'effectiveness': {'enabled': False, 'mode': 'paper'},
                   'novelty': novelty or build_settings()}
        response = self.client.post('/api/evaluations', json={'package_path': upload.json()['package_path'], 'name': 'SAMPLE CONTRACT ONLY',
                                                              'options': {'modules': modules}, 'input_overrides': inputs if inputs is not None else {'paper': 'paper.pdf'}})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()['id']

    def material_errors(self, tid):
        view = self.client.get(f'/api/evaluations/{tid}').json()
        return view['readiness']['novelty']['material_errors']

    def test_build_with_paper_extraction_passes_material_check_without_manual_idea(self):
        """Build + paper extraction needs no manual idea and preserves the selected source."""
        tid = self.create()
        self.assertEqual(self.material_errors(tid), [])
        saved = self.client.get(f'/api/evaluations/{tid}').json()['config']['novelty']
        self.assertEqual(saved['idea_source'], 'paper')
        self.assertEqual(saved['mode'], 'build')

    def test_domain_optional_for_both_idea_sources(self):
        paper = self.create(novelty=build_settings(domain=''))
        manual = self.create(novelty=build_settings(domain='', idea_source='manual', input='idea', idea=IDEA), inputs={})
        self.assertEqual(self.material_errors(paper), [])
        self.assertEqual(self.material_errors(manual), [])

    def test_build_with_paper_extraction_requires_pdf(self):
        tid = self.create(files=archive({'proposal.md': 'x'}), inputs={})
        errors = self.material_errors(tid)
        self.assertTrue(any('Paper' in e for e in errors), errors)

    def test_build_with_manual_idea_keeps_user_text_and_validates(self):
        """Build + manual input uses the supplied idea and rejects missing problem/solution."""
        tid = self.create(novelty=build_settings(idea_source='manual', input='idea', idea=IDEA), inputs={})
        self.assertEqual(self.material_errors(tid), [])
        broken = build_settings(idea_source='manual', input='idea', idea={'title': '', 'problem_text': '', 'solution_text': ''})
        tid2 = self.create(novelty=broken, inputs={})
        self.assertTrue(any('Research idea is missing its problem or solution' in e for e in self.material_errors(tid2)), self.material_errors(tid2))

    def test_legacy_config_without_idea_source_keeps_manual_semantics(self):
        """Legacy configurations without idea_source retain manual-input semantics."""
        legacy = build_settings()
        del legacy['idea_source']
        legacy['idea'] = IDEA; legacy['input'] = 'idea'
        tid = self.create(novelty=legacy, inputs={})
        self.assertEqual(self.material_errors(tid), [])
        self.assertEqual(self.client.get(f'/api/evaluations/{tid}').json()['config']['novelty']['idea_source'], 'manual')
        empty = build_settings(); del empty['idea_source']; empty['idea'] = {'title': '', 'problem_text': '', 'solution_text': ''}
        tid2 = self.create(novelty=empty, inputs={'paper': 'paper.pdf'})
        self.assertTrue(any('Research idea is missing its problem or solution' in e for e in self.material_errors(tid2)), self.material_errors(tid2))

    def test_invalid_idea_source_rejected_and_reuse_forces_manual(self):
        bad = build_settings(idea_source='pdf')
        response = self.client.post('/api/evaluations', json={'package_path': 'x', 'name': 'n', 'options': {'modules': {'fidelity': {'enabled': False, 'mode': 'presence'}, 'effectiveness': {'enabled': False, 'mode': 'paper'}, 'novelty': bad}}})
        self.assertEqual(response.status_code, 400)
        self.assertIn('idea source', response.json()['detail'].lower())
        # Reuse mode ignores idea_source and normalizes paper to manual.
        reuse = build_settings(mode='reuse', idea_source='paper', space_path='space', domain='')
        tid = self.create(novelty=reuse)
        self.assertEqual(self.client.get(f'/api/evaluations/{tid}').json()['config']['novelty']['idea_source'], 'manual')

    def test_reuse_paths_still_work(self):
        """Uploaded and previously validated landscape sources remain mutually exclusive."""
        upload = self.client.post('/api/packages/upload', files={'archive': ('sample.zip', sample_archive())}).json()
        modules = {'fidelity': {'enabled': False, 'mode': 'presence'}, 'effectiveness': {'enabled': False, 'mode': 'paper'},
                   'novelty': {'enabled': True, 'mode': 'reuse', 'input': 'paper', 'space_path': 'space'}}
        tid = self.client.post('/api/evaluations', json={'package_path': upload['package_path'], 'name': 'SAMPLE CONTRACT ONLY',
                                                         'options': {'modules': modules}, 'input_overrides': {'paper': 'paper.pdf'}}).json()['id']
        self.assertEqual(self.material_errors(tid), [])
        previous = seed_run(tid, 'novelty')
        cfg = self.client.get(f'/api/evaluations/{tid}').json()['config']
        cfg['novelty'].update({'mode': 'reuse', 'reuse_run_id': previous['id'], 'space_path': '', 'idea_source': 'manual'})
        patch = self.client.patch(f'/api/evaluations/{tid}/configuration', json={'modules': cfg, 'inputs': {'paper': 'paper.pdf'}})
        self.assertEqual(patch.status_code, 200, patch.text)
        self.assertEqual(self.material_errors(tid), [])
        # The two reuse sources remain mutually exclusive.
        cfg['novelty'].update({'reuse_run_id': previous['id'], 'space_path': 'space'})
        mutex = self.client.patch(f'/api/evaluations/{tid}/configuration', json={'modules': cfg, 'inputs': {'paper': 'paper.pdf'}})
        self.assertEqual(mutex.status_code, 400)
        self.assertIn('both', mutex.json()['detail'].lower())

    def test_missing_paper_vs_missing_idea_errors_follow_selected_path(self):
        """Errors match the selected path: paper extraction needs a paper; manual input needs an idea."""
        extraction = self.create(files=archive({'proposal.md': 'x'}), inputs={})
        self.assertTrue(any('Paper' in e for e in self.material_errors(extraction)))
        self.assertFalse(any('idea' in e for e in self.material_errors(extraction)))
        manual = self.create(novelty=build_settings(idea_source='manual', input='idea',
                                                    idea={'title': 't', 'problem_text': 'p', 'solution_text': ''}), inputs={})
        self.assertTrue(any('Research idea is missing its problem or solution' in e for e in self.material_errors(manual)))
        self.assertFalse(any('Paper' in e for e in self.material_errors(manual)))

    def test_describe_prefers_archived_space_sources(self):
        """Results expose the actual seed idea, paper provenance, and extraction reuse."""
        tid = self.create(novelty=build_settings(input='idea'))
        run = seed_run(tid, 'novelty')
        archived = {'idea_source': 'paper',
                    'construction': {'idea_source': 'paper', 'idea': {'idea_id': 'input_pdf_x', 'title': 'SEED', 'problem_text': 'p', 'solution_text': 's'},
                                     'domain': 'Example area', 'seed_paper': {'paper': 'paper.pdf', 'title': 'SEED PAPER', 'sha256': 'abc', 'prepared_dir': 'output/seed_input'}},
                    'evaluation': {'input': 'idea', 'paper': '', 'idea': {'idea_id': 'input_pdf_x', 'title': 'SEED', 'problem_text': 'p', 'solution_text': 's'}, 'reused_seed_extraction': False}}
        r.save_json(r.run_dir(run) / 'space_sources.json', archived)
        sources = r.describe(r.get(run['id'], tid))['space_sources']
        self.assertEqual(sources['idea_source'], 'paper')
        self.assertEqual(sources['construction']['seed_paper']['sha256'], 'abc')
        self.assertEqual(sources['construction']['idea']['idea_id'], 'input_pdf_x')


class NoveltyModuleUnitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def seed_service(self, title='Seed Paper', doi='10.1/seed'):
        request = ResearchRequest(idea=IdeaInput(idea_id='idea_1', problem_text='p', solution_text='s'),
                                  seed_paper_identity=SeedPaperIdentity(title=title, doi=doi, sha256='deadbeef'))
        return TaxonomyResearchService(request=request, runs_dir=self.root / 'runs', evaluate_idea=False)

    @staticmethod
    def record(rid, title, doi=''):
        return CorpusPaperRecord(record_id=rid, title=title, doi=doi, source_db='openalex')

    def test_seed_paper_excluded_by_canonical_title_and_doi(self):
        service = self.seed_service()
        records = [self.record('r1', 'Seed  Paper!'), self.record('r2', 'Seed Paper v2 extended'), self.record('r3', 'Unrelated Work'), self.record('r4', 'Other', '10.1/SEED')]
        kept = service._exclude_seed_paper(records, pool='automatic')
        self.assertEqual([x.record_id for x in kept], ['r2', 'r3'])
        archive_path = service.run_dir / 'candidate_pool' / 'seed_paper_exclusions_automatic.json'
        payload = json.loads(archive_path.read_text(encoding='utf-8'))
        self.assertTrue(payload['rule_applied'])
        self.assertEqual(payload['candidate_count'], 4)
        self.assertEqual(payload['excluded_count'], 2)
        self.assertEqual({x['record_id'] for x in payload['excluded_records']}, {'r1', 'r4'})
        self.assertIn('no topical-similarity exclusion', payload['criteria'])
        self.assertIn('reliably', payload['limitation'])

    def test_zero_match_still_archived_as_rule_enabled(self):
        """Archive zero matches too; an enabled exclusion rule does not prove target absence."""
        service = self.seed_service(title='Seed Paper')
        records = [self.record('r1', 'Unrelated Work')]
        kept = service._exclude_seed_paper(records, pool='merged')
        self.assertEqual([x.record_id for x in kept], ['r1'])
        archive_path = service.run_dir / 'candidate_pool' / 'seed_paper_exclusions_merged.json'
        self.assertTrue(archive_path.is_file())
        payload = json.loads(archive_path.read_text(encoding='utf-8'))
        self.assertTrue(payload['rule_applied'])
        self.assertEqual(payload['excluded_count'], 0)
        self.assertEqual(payload['candidate_count'], 1)
        self.assertIn('not that the target paper is confirmed absent', payload['limitation'])

    def test_no_identity_means_no_exclusion(self):
        request = ResearchRequest(idea=IdeaInput(idea_id='idea_1', problem_text='p', solution_text='s'))
        service = TaxonomyResearchService(request=request, runs_dir=self.root / 'runs2', evaluate_idea=False)
        records = [self.record('r1', 'Seed Paper')]
        self.assertEqual(len(service._exclude_seed_paper(records, pool='automatic')), 1)
        self.assertFalse((service.run_dir / 'candidate_pool').exists())

    def test_request_round_trip_keeps_seed_identity(self):
        request = self.seed_service().request
        restored = ResearchRequest.model_validate(request.model_dump(mode='json'))
        self.assertEqual(restored.seed_paper_identity.sha256, 'deadbeef')
        # Old manifests without the field still deserialize.
        payload = json.loads(json.dumps(request.model_dump(mode='json', exclude={'seed_paper_identity'})))
        self.assertIsNone(ResearchRequest.model_validate(payload).seed_paper_identity)

    def prepared_dir(self):
        root = self.root / 'prepared'
        root.mkdir()
        card = TaxonomyIdeaCard(problem={'label': 'P', 'definition': 'pd', 'summary': 'ps', 'evidence': []},
                                solution={'label': 'S', 'definition': 'sd', 'summary': 'ss', 'evidence': []})
        extraction = PaperTaxonomyExtraction(paper_id='input_pdf_x', title='SEED PAPER',
                                             contributions=[PaperContributionDraft(contribution_id='C001',
                                                                                   problem={'label': 'P', 'definition': 'pd', 'summary': 'ps', 'evidence': []},
                                                                                   solution={'label': 'S', 'definition': 'sd', 'summary': 'ss', 'evidence': []},
                                                                                   relation_evidence=[EvidenceInstance(paper_id='input_pdf_x', contribution_id='C001', quote='SAMPLE EVIDENCE', source_location='sample://paper/section2')])])
        pack = PaperEvidencePack(paper_id='input_pdf_x', title='SEED PAPER', text='SAMPLE EVIDENCE', char_count=15,
                                 source_char_count=30, selected_sections=[EvidencePackSection(title='Abstract', characters=15, score=1.0)], max_chars=12000)
        idea = IdeaInput(idea_id='input_pdf_x', title='SEED PAPER', problem_text='pd\nps', solution_text='sd\nss')
        source = {'input_type': 'paper_pdf', 'paper_id': 'input_pdf_x', 'title': 'SEED PAPER', 'sha256': 'deadbeef', 'identity_masked_for_matching': False}
        (root / 'idea.json').write_text(idea.model_dump_json(indent=2), encoding='utf-8')
        (root / 'matching_card.json').write_text(card.model_dump_json(indent=2), encoding='utf-8')
        (root / 'contribution_extraction.json').write_text(extraction.model_dump_json(indent=2), encoding='utf-8')
        (root / 'evidence_pack.json').write_text(pack.model_dump_json(indent=2), encoding='utf-8')
        (root / 'paper_source.json').write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding='utf-8')
        (root / 'seed_identity.json').write_text(json.dumps({'title': 'SEED PAPER', 'paper_id': 'input_pdf_x', 'sha256': 'deadbeef'}), encoding='utf-8')
        return root

    def test_prepared_input_loader_reuses_seed_extraction(self):
        loaded = _load_prepared_paper_input(self.prepared_dir())
        self.assertEqual(loaded.idea.idea_id, 'input_pdf_x')
        self.assertEqual(loaded.idea_card.problem.label, 'P')
        self.assertEqual(loaded.source['sha256'], 'deadbeef')
        self.assertFalse(loaded.identity_masked_for_matching)
        with self.assertRaises(ValueError):
            _load_prepared_paper_input(self.root / 'empty')

    def test_seed_identity_rejected_without_title(self):
        from novelty_eva.cli import _seed_paper_identity
        import argparse
        path = self.root / 'bad.json'; path.write_text(json.dumps({'sha256': 'x'}), encoding='utf-8')
        with self.assertRaises(ValueError):
            _seed_paper_identity(argparse.Namespace(exclude_seed_paper=str(path)))
        self.assertIsNone(_seed_paper_identity(argparse.Namespace(exclude_seed_paper=None)))


if __name__ == '__main__':
    unittest.main()
