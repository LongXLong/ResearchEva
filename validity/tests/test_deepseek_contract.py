import os
import unittest
from unittest.mock import patch
from effectiveness_eva.core.llm import LLMClient

class Reply:
    status_code=200
    headers={}
    def json(self):
        return {'choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':'{"ok":true}'}}],
                'usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2}}

class DeepSeekContractTest(unittest.TestCase):
    def test_json_mode_retains_local_schema_validation(self):
        schema={'type':'object','properties':{'ok':{'type':'boolean'}},'required':['ok'],'additionalProperties':False}
        client=LLMClient(api_key='unit-test-placeholder',base_url='https://api.deepseek.com',model='deepseek-flash',max_retries=1)
        with patch.dict(os.environ,{'RESEARCH_EVA_OUTPUT_LANGUAGE':'english'}), patch('effectiveness_eva.core.llm.requests.post',return_value=Reply()) as request:
            self.assertEqual(client.generate(system_prompt='Return structured output.',user_prompt='Return JSON.',response_schema=schema),'{"ok":true}')
        body=request.call_args.kwargs['json']
        self.assertEqual(body['response_format'],{'type':'json_object'})
        self.assertEqual(body['thinking'],{'type':'disabled'})
        self.assertNotIn('enable_thinking',body)
        self.assertIn('JSON Schema:',body['messages'][0]['content'])
        self.assertIn('English',body['messages'][0]['content'])
        self.assertIn('English',body['messages'][0]['content'])

if __name__=='__main__':unittest.main()
