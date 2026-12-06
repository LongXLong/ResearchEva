"""Offline checks for optional research domain; no external model calls."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'novelty' / 'src'))
from novelty_eva.research.scope_card import ScopeCardBuilder
from novelty_eva.schemas.research import ResearchRequest
from novelty_eva.schemas.evaluation import IdeaInput
from novelty_eva.services.taxonomy_research_service import TaxonomyResearchService

CARD = dict(display_name='Few-shot image classification', research_object='Few-shot image classification',
            contribution_boundary='Classification methods', application_boundary='Image tasks',
            exclusion_boundary='Exclude non-image tasks', coverage_topics=['Prototype methods'])
PROFILE = dict(allowed_claim_forms=['method'], allowed_operating_contexts=['training_or_model_design'], requires_reusable_claim=True)

def request(domain=None):
    return ResearchRequest(idea=IdeaInput(idea_id='sample', title='A paper title', problem_text='Few-shot image classification', solution_text='Prototype alignment'), domain=domain)

def client(card=None):
    return Mock(complete=Mock(side_effect=[json.dumps(CARD if card is None else card), json.dumps(PROFILE)]))

class DomainTests(unittest.TestCase):
    def test_infers_field_instead_of_using_paper_title(self):
        llm=client()
        card=ScopeCardBuilder(llm).build(request('  '), [])
        self.assertEqual(card.display_name, 'Few-shot image classification')
        payload=json.loads(llm.complete.call_args_list[0].args[1])
        self.assertEqual(payload['display_name'], '')
        self.assertEqual(payload['declared_idea']['problem_text'], 'Few-shot image classification')

    def test_explicit_field_wins(self):
        llm=client()
        card=ScopeCardBuilder(llm).build(request(' User-specified domain '), [])
        self.assertEqual(card.display_name, 'User-specified domain')
        profile_payload=json.loads(llm.complete.call_args_list[1].args[1])
        self.assertEqual(profile_payload['scope_card']['display_name'], 'User-specified domain')

    def test_insufficient_input_stops_before_profile(self):
        llm=client({**CARD, 'display_name':''})
        with self.assertRaisesRegex(ValueError, 'Add the research problem and solution'):
            ScopeCardBuilder(llm).build(request(), [])
        self.assertEqual(llm.complete.call_count, 1)

    def test_resolved_domain_archived_and_passed_to_planner_before_search(self):
        for domain, source in [(None,'inferred'), ('User-defined area','user')]:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as tmp:
                card=ScopeCardBuilder(client()).build(request(domain), [])
                router=Mock()
                search=Mock()
                service=TaxonomyResearchService(request(domain), Path(tmp), model_router=router, search_service=search)
                with patch.object(service, '_seed_records', return_value=[]), patch('novelty_eva.services.taxonomy_research_service.ScopeCardBuilder.build', return_value=card), patch('novelty_eva.services.taxonomy_research_service.ResearchQueryPlanner.plan', side_effect=RuntimeError('stop before retrieval')) as plan:
                    with self.assertRaisesRegex(RuntimeError, 'stop before retrieval'):
                        service.collect_corpus()
                self.assertEqual(plan.call_args.args[1], card.display_name)
                saved=json.loads((service.run_dir/'domain_resolution.json').read_text(encoding='utf-8'))
                self.assertEqual(saved['domain'], card.display_name)
                self.assertEqual(saved['source'], source)
                search.search.assert_not_called()

if __name__ == '__main__':
    unittest.main()
