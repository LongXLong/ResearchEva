"""Real local HTTP requests only: Spark thinking policy across all callers."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import research_eva  # bind workspace module imports
from research_eva.admin_api import probe
from fidelity_eva.llm.config import LLMConfig
from fidelity_eva.llm.client import OpenAICompatClient
from effectiveness_eva.core.llm import LLMClient as ValidityClient
from novelty_eva.llm.client import LLMClient as NoveltyClient


class ThinkingPolicyTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        records = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                records.append(body)
                response = json.dumps({
                    'id': 'local-test', 'object': 'chat.completion', 'created': 1,
                    'model': body['model'],
                    'choices': [{'index': 0, 'finish_reason': 'stop',
                                 'message': {'role': 'assistant', 'content': '{"ok":true}'}}],
                    'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
                }).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(response)))
                self.end_headers()
                self.wfile.write(response)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}/v1'
        self.env = patch.dict(os.environ, {'THINKING_TEST_KEY': 'synthetic',
                                         'NO_PROXY': '127.0.0.1,localhost'})
        self.env.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.env.stop()

    def call_all(self, model):
        config = LLMConfig(model=model, base_url=self.url,
                           api_key_env='THINKING_TEST_KEY', max_retries=0)
        OpenAICompatClient(config).complete_json('Return JSON')
        ValidityClient(model=model, base_url=self.url, api_key='synthetic',
                       max_retries=1).generate(user_prompt='Return JSON')
        client = NoveltyClient(model=model, base_url=self.url, api_key='synthetic')
        try:
            client.complete('Return JSON', 'test', max_tokens=100)
        finally:
            client.client.close()
        self.assertTrue(probe(self.url, 'synthetic', model)['ok'])

    def test_spark_policy_on_wire_for_all_callers(self):
        self.call_all('spark-x2.6')
        self.assertEqual(len(self.requests), 4)
        for body in self.requests:
            self.assertEqual(body['thinking'], {'type': 'disabled'})
            self.assertNotIn('enable_thinking', body)

    def test_other_models_do_not_receive_vendor_parameter(self):
        self.call_all('test-generic-model')
        for body in self.requests:
            self.assertNotIn('thinking', body)

    def test_explicit_enable_cannot_override_spark_policy(self):
        config = LLMConfig(model='spark-x2.6', extra_request_body={
            'thinking': {'type': 'enabled'}, 'enable_thinking': True})
        self.assertEqual(config.extra_request_body, {'thinking': {'type': 'disabled'}})
        client = ValidityClient(model='spark-x2.6', base_url=self.url,
                                api_key='synthetic', first_token_floor=25)
        self.assertIsNone(client.first_token_floor)
        client.generate(user_prompt='Return JSON', thinking=True)
        self.assertEqual(self.requests[-1]['thinking'], {'type': 'disabled'})
        self.assertNotIn('enable_thinking', self.requests[-1])


if __name__ == '__main__':
    unittest.main()
