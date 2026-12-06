from __future__ import annotations
import json, os, subprocess, sys, tempfile, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from research_eva import storage as s, runs as r, model_config, execution
from research_eva.api import app
from sample_contracts import settings_all, seed_run, sample_archive
from test_integration import archive, pdf, fixture


class FixTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.old=s.DATA; s.DATA=Path(self.temp.name)
        self.client=TestClient(app); self.client.__enter__()
        self.model_env={'OPENAI_API_KEY':'FAKE-LOCAL-TEST-ONLY','OPENAI_BASE_URL':'http://127.0.0.1:18099/v1',
                        'EFFECTIVENESS_BASE_URL':'http://127.0.0.1:18099/v1',
                        'NOVELTY_QWEN_BASE_URL':'http://127.0.0.1:18099/v1','NOVELTY_QWEN_API_KEY':'FAKE-LOCAL-TEST-ONLY'}
    def tearDown(self):
        self.client.__exit__(None,None,None); s.DATA=self.old; self.temp.cleanup()
    def upload(self,files):
        response=self.client.post('/api/packages/upload',files={'archive':('t.zip',archive(files))})
        self.assertEqual(response.status_code,200,response.text); return response.json()['package_path']
    def create(self,modules=None,inputs=None,files=None):
        pid=self.upload(files or {'paper.pdf':pdf(),'proposal.md':'# SAMPLE','repo/main.py':'def add(a,b):\n    return a+b\n'})
        response=self.client.post('/api/evaluations',json={'package_path':pid,'options':{'modules':modules or settings_all()},'input_overrides':inputs or {'paper':'paper.pdf','proposal':'proposal.md','code_root':'repo'}})
        self.assertEqual(response.status_code,200,response.text); return response.json()['id']

    def test_model_address_priority_safe_summary_and_missing_block(self):
        base={'OPENAI_API_KEY':'FAKE','OPENAI_BASE_URL':'https://public.example/v1','FIDELITY_BASE_URL':'https://fidelity.example/v1'}
        with patch.dict(os.environ,base,clear=False):
            cfg=model_config.module_config('fidelity',{'mode':'presence'})
            self.assertEqual(cfg['dependencies'][0]['base_url'],'https://fidelity.example/v1')
            self.assertEqual(cfg['dependencies'][0]['base_url_source'],'FIDELITY_BASE_URL')
        with patch.dict(os.environ,{'OPENAI_API_KEY':'FAKE','OPENAI_BASE_URL':'','FIDELITY_BASE_URL':''},clear=False):
            cfg=model_config.module_config('fidelity',{'mode':'presence'})
            self.assertFalse(cfg['configured']); self.assertTrue(any('FIDELITY_BASE_URL' in x for x in cfg['missing']))
            with self.assertRaises(ValueError): model_config.fidelity_cli_options()
        with patch.dict(os.environ,{'OPENAI_API_KEY':'FAKE','OPENAI_BASE_URL':'https://user:secret@host.example:8443/v1?token=x','FIDELITY_BASE_URL':''},clear=False):
            dep=model_config.public_module_config('fidelity',{'mode':'presence'})['dependencies'][0]
            self.assertEqual(dep['safe_base_url'],'https://host.example:8443/v1')
            self.assertNotIn('secret',json.dumps(dep,ensure_ascii=False))
        with patch.dict(os.environ,{'OPENAI_API_KEY':'FAKE','OPENAI_BASE_URL':'https://public.example/v1','EFFECTIVENESS_BASE_URL':'https://effect.example/v1'},clear=False):
            dep=model_config.module_config('effectiveness',{'mode':'paper'})['dependencies'][0]
            self.assertEqual(dep['base_url_source'],'EFFECTIVENESS_BASE_URL')
        with patch.dict(os.environ,{'OPENAI_API_KEY':'FAKE','OPENAI_BASE_URL':'https://reason.example/v1','NOVELTY_QWEN_BASE_URL':'','NOVELTY_QWEN_API_KEY':''},clear=False):
            reuse=model_config.module_config('novelty',{'mode':'reuse'})
            build=model_config.module_config('novelty',{'mode':'build'})
            self.assertTrue(reuse['configured'])
            self.assertFalse(build['configured'])
            self.assertTrue(any('NOVELTY_QWEN_BASE_URL' in x for x in build['missing']))

    def test_actual_fidelity_request_uses_configured_local_destination(self):
        hits=[]
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length=int(self.headers.get('content-length','0') or 0)
                if length: self.rfile.read(length)
                hits.append((self.path,self.headers.get('Authorization','')))
                body=json.dumps({'error':{'message':'controlled local test'}}).encode()
                self.send_response(401); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
            def log_message(self,*args): pass
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler); thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp); (root/'repo').mkdir(); (root/'repo'/'main.py').write_text('def add(a,b):\n    return a+b\n')
                (root/'paper.pdf').write_bytes(pdf()); base=f'http://127.0.0.1:{server.server_port}/v1'
                with patch.dict(os.environ,{'OPENAI_API_KEY':'FAKE-LOCAL-TEST-ONLY','FIDELITY_BASE_URL':base,'OPENAI_BASE_URL':'https://must-not-be-used.example/v1'},clear=False):
                    command=[sys.executable,'-m','fidelity_eva','--paper',str(root/'paper.pdf'),'--code-root',str(root/'repo'),'--output',str(root/'out')]
                    command+=model_config.fidelity_cli_options()+['--llm-timeout','5','--llm-total-timeout','10','--llm-max-retries','0']
                    env=os.environ.copy(); env['PYTHONPATH']=str(s.ROOT/'fidelity'/'src')+os.pathsep+env.get('PYTHONPATH','')
                    result=subprocess.run(command,cwd=root,env=env,capture_output=True,text=True,timeout=90)
            self.assertTrue(hits,'no request reached the controlled local endpoint')
            self.assertEqual(hits[0][0],'/v1/chat/completions')
            self.assertEqual(hits[0][1],'Bearer FAKE-LOCAL-TEST-ONLY')
            self.assertNotEqual(result.returncode,0)
        finally:
            server.shutdown(); server.server_close()

    def test_script_execution_mode_is_blocked_before_launch(self):
        modules=settings_all(); modules['effectiveness'].update(mode='execute',execution_confirmed=True)
        tid=self.create(modules=modules)
        with patch.dict(os.environ,self.model_env), patch('research_eva.runs.subprocess.Popen') as popen:
            response=self.client.post(f'/api/evaluations/{tid}/modules/effectiveness/start',json={})
            self.assertEqual(response.status_code,409,response.text)
            self.assertIn('Script execution is unavailable',response.json()['detail'])
            self.assertEqual(popen.call_count,0)
            batch=self.client.post(f'/api/evaluations/{tid}/start',json={}).json()
            self.assertIn('effectiveness',batch['start_errors'])
        self.assertFalse(execution.status()['available'])

    def test_paper_only_independent_readiness_and_batch_partial_start(self):
        modules=settings_all(); modules['novelty']['enabled']=False
        tid=self.create(modules=modules,inputs={'paper':'paper.pdf'},files={'paper.pdf':pdf()})
        with patch.dict(os.environ,self.model_env), patch('research_eva.runs.subprocess.Popen') as popen:
            popen.return_value.pid=os.getpid()
            view=self.client.get(f'/api/evaluations/{tid}/readiness').json()
            self.assertEqual(view['readiness']['modules']['effectiveness']['material_errors'] if 'readiness' in view else view['modules']['effectiveness']['material_errors'],[])
            fid=view['modules']['fidelity']; self.assertTrue(any('Code' in x for x in fid['material_errors']))
            self.assertTrue(view['any_ready']); self.assertFalse(view['all_ready'])
            started=self.client.post(f'/api/evaluations/{tid}/start',json={}).json()
            self.assertTrue(any(x['module']=='effectiveness' for x in started['start_results']['started']))
            self.assertTrue(any(x['module']=='fidelity' for x in started['start_results']['skipped']))

    def test_novelty_router_uses_resolved_task_models(self):
        from novelty_eva.llm.router import LLMTask, NoveltyModelRouter

        def clean_env(env):
            base = os.environ.copy()
            for key in list(base):
                if key.startswith(("OPENAI_", "NOVELTY_", "FIDELITY_", "EFFECTIVENESS_")):
                    base.pop(key, None)
            base.update(env)
            return base

        def router_models(settings, env):
            cleaned = clean_env(env)
            with patch.dict(os.environ, cleaned, clear=True):
                child = model_config.child_environment("novelty", settings)
            merged = {**cleaned, **child}
            with patch.dict(os.environ, merged, clear=True):
                router = NoveltyModelRouter.from_environment()
                return {
                    "construction": router.for_task(LLMTask.TAXONOMY_CLASSIFICATION).model,
                    "design": router.for_task(LLMTask.TAXONOMY_DESIGN).model,
                    "audit": router.for_task(LLMTask.TAXONOMY_AUDIT).model,
                    "matching": router.for_task(LLMTask.SEMANTIC_MATCHING).model,
                    "paper_input": router.for_task(LLMTask.IDEA_EXTRACTION).model,
                    "relation": router.for_task(LLMTask.SEMANTIC_RELATION_VERIFICATION).model,
                }

        common = {
            "OPENAI_API_KEY": "FAKE-LOCAL-TEST-ONLY",
            "OPENAI_BASE_URL": "http://127.0.0.1:18099/v1",
            "NOVELTY_QWEN_BASE_URL": "http://127.0.0.1:18100/v1",
            "NOVELTY_QWEN_API_KEY": "local",
            "NOVELTY_QWEN_MODEL": "qwen-local",
        }
        # 1) Only the shared model is set: every reasoning task must use it.
        shared = {**common, "OPENAI_MODEL": "my-shared-model"}
        models = router_models({"mode": "build", "input": "paper"}, shared)
        for key in ("design", "audit", "matching", "paper_input", "relation"):
            self.assertEqual(models[key], "my-shared-model", key)
        self.assertEqual(models["construction"], "qwen-local")
        with patch.dict(os.environ, shared, clear=True):
            overview = model_config.module_config("novelty", {"mode": "build", "input": "paper"})
        by_name = {dep["name"]: dep for dep in overview["dependencies"]}
        self.assertEqual(by_name["novelty_semantic_matching"]["model"], "my-shared-model")
        self.assertEqual(by_name["novelty_relation_verification"]["model"], "my-shared-model")
        self.assertEqual(by_name["novelty_taxonomy_design"]["model"], "my-shared-model")

        # 2) Task-specific variables override the shared model.
        specific = {
            **common,
            "OPENAI_MODEL": "my-shared-model",
            "NOVELTY_TAXONOMY_DESIGN_MODEL": "design-only",
            "NOVELTY_TAXONOMY_AUDIT_MODEL": "audit-only",
            "NOVELTY_SEMANTIC_MATCHING_MODEL": "match-only",
            "NOVELTY_RELATION_VERIFICATION_MODEL": "relation-only",
        }
        models = router_models({"mode": "build", "input": "paper"}, specific)
        self.assertEqual(models["design"], "design-only")
        self.assertEqual(models["audit"], "audit-only")
        self.assertEqual(models["matching"], "match-only")
        self.assertEqual(models["paper_input"], "match-only")
        self.assertEqual(models["relation"], "relation-only")

        # 3) No shared model and no task override: the verified task defaults.
        models = router_models({"mode": "build", "input": "paper"}, common)
        for key in ("design", "audit", "matching", "paper_input", "relation"):
            self.assertEqual(models[key], "gpt-5.4", key)

        # 4) Existing behaviour: relation verification follows matching.
        follow = {**common, "OPENAI_MODEL": "shared-different", "NOVELTY_SEMANTIC_MATCHING_MODEL": "match-follow"}
        models = router_models({"mode": "reuse", "input": "idea"}, follow)
        self.assertEqual(models["matching"], "match-follow")
        self.assertEqual(models["relation"], "match-follow")

        # Overview tasks reflect the selected mode and input.
        with patch.dict(os.environ, common, clear=True):
            build = model_config.module_config("novelty", {"mode": "build", "input": "paper"})
            reuse = model_config.module_config("novelty", {"mode": "reuse", "input": "idea"})
        build_names = [dep["name"] for dep in build["dependencies"]]
        reuse_names = [dep["name"] for dep in reuse["dependencies"]]
        self.assertIn("novelty_construction", build_names)
        self.assertIn("novelty_taxonomy_design", build_names)
        self.assertIn("novelty_taxonomy_audit", build_names)
        self.assertIn("novelty_semantic_matching", reuse_names)
        self.assertNotIn("novelty_taxonomy_design", reuse_names)
        paper_tasks = next(dep for dep in build["dependencies"] if dep["name"] == "novelty_semantic_matching")["tasks"]
        self.assertIn("paper_input_extraction", paper_tasks)
        idea_tasks = next(dep for dep in reuse["dependencies"] if dep["name"] == "novelty_semantic_matching")["tasks"]
        self.assertNotIn("paper_input_extraction", idea_tasks)

    def test_only_novelty_and_only_effectiveness_start_independently(self):
        modules=settings_all(); modules['fidelity']['enabled']=False; modules['effectiveness']['enabled']=False
        pid=self.client.post('/api/packages/upload',files={'archive':('s.zip',sample_archive())}).json()['package_path']
        tid=self.client.post('/api/evaluations',json={'package_path':pid,'options':{'modules':modules},'input_overrides':{'paper':'paper.pdf','proposal':'proposal.md','code_root':'repo'}}).json()['id']
        with patch.dict(os.environ,self.model_env), patch('research_eva.runs.subprocess.Popen') as popen:
            popen.return_value.pid=os.getpid()
            readiness=self.client.get(f'/api/evaluations/{tid}/readiness').json()['modules']
            self.assertTrue(readiness['novelty']['ready'])
            self.assertEqual(readiness['fidelity']['material_errors'],[])
            started=self.client.post(f'/api/evaluations/{tid}/start',json={}).json()
            self.assertEqual([x['module'] for x in started['start_results']['started']],['novelty'])
        modules=settings_all(); modules['fidelity']['enabled']=False; modules['novelty']['enabled']=False
        tid=self.create(modules=modules,inputs={'paper':'paper.pdf'},files={'paper.pdf':pdf()})
        with patch.dict(os.environ,self.model_env), patch('research_eva.runs.subprocess.Popen') as popen:
            popen.return_value.pid=os.getpid()
            started=self.client.post(f'/api/evaluations/{tid}/start',json={}).json()
            self.assertEqual([x['module'] for x in started['start_results']['started']],['effectiveness'])

    def test_repo_boundary_proposal_type_and_space_source_mutex(self):
        pid=self.upload({'paper.pdf':pdf(),'proposal.md':'# SAMPLE','repo/pyproject.toml':'[project]\nname="x"\n','repo/src/pkg/main.py':'def f():\n    return 1\n'})
        inspect=self.client.post('/api/packages/inspect',json={'package_path':pid}).json()
        self.assertIn('repo',inspect['input_candidates']['code_roots'])
        self.assertIn({'id':'code_root','path':'repo'},inspect['recognized_inputs'])
        pid2=self.upload({'paper.pdf':pdf(),'one/pyproject.toml':'x','one/main.py':'x=1','two/package.json':'{}','two/main.js':'x'})
        ambiguous=self.client.post('/api/packages/inspect',json={'package_path':pid2}).json()
        self.assertNotIn('code_root',{x['id'] for x in ambiguous['recognized_inputs']})
        tid=self.create()
        bad=self.client.patch(f'/api/evaluations/{tid}/configuration',json={'modules':settings_all(),'inputs':{'paper':'paper.pdf','proposal':'paper.pdf'}})
        self.assertEqual(bad.status_code,400); self.assertIn('Research proposal',bad.json()['detail'])
        modules=settings_all(); modules['novelty'].update(space_path='space',reuse_run_id='not-a-run')
        both=self.client.patch(f'/api/evaluations/{tid}/configuration',json={'modules':modules,'inputs':{'paper':'paper.pdf','code_root':'repo'}})
        self.assertEqual(both.status_code,400); self.assertIn('not both',both.json()['detail'].lower())

    def test_worker_cli_receives_detected_code_root_path(self):
        from research_eva.worker import main
        import psutil
        files={'paper.pdf':pdf(),'repo/pyproject.toml':'[project]\nname="x"\n','repo/src/pkg/main.py':'def f():\n    return 1\n'}
        pid=self.upload(files)
        tid=self.client.post('/api/evaluations',json={'package_path':pid,'input_overrides':{'paper':'paper.pdf','code_root':'repo'}}).json()['id']
        s.update(tid,status='queued',worker_pid=os.getpid(),worker_birth=psutil.Process().create_time())
        captured={}
        with patch.dict(os.environ,self.model_env), patch('research_eva.worker.subprocess.Popen') as popen:
            def fake(command,**kwargs): captured['command']=command; captured['env']=kwargs.get('env',{}); raise RuntimeError('stop after capture')
            popen.side_effect=fake
            main(tid)
        command=captured['command']; self.assertEqual(command[command.index('--code-root')+1],str(s.task_dir(tid)/'materials'/'repo'))
        self.assertEqual(command[command.index('--llm-base-url')+1],'http://127.0.0.1:18099/v1')
        self.assertNotIn('FAKE-LOCAL-TEST-ONLY',' '.join(command))

    def test_light_progress_does_not_read_full_projection(self):
        tid=self.create(); run=seed_run(tid,'fidelity')
        big='X'*5_000_000
        r.save_json(r.run_dir(run)/'projection.json',{'blocks':[{'block_name':'SHOULD-NOT-BE-IN-PROGRESS','payload':big}]})
        response=self.client.get(f'/api/evaluations/{tid}/progress')
        self.assertEqual(response.status_code,200)
        self.assertLess(len(response.content),100_000)
        self.assertNotIn(b'SHOULD-NOT-BE-IN-PROGRESS',response.content)
        row=next(x for x in response.json()['runs'] if x['id']==run['id'])
        self.assertNotIn('result',row)
        detail=self.client.get(f'/api/evaluations/{tid}/runs/{run["id"]}').json()
        self.assertEqual(detail['result']['blocks'][0]['block_name'],'SHOULD-NOT-BE-IN-PROGRESS')

    def test_report_status_partial_then_complete_and_failed(self):
        tid=self.create()
        partial=seed_run(tid,'fidelity',status='running')
        view=self.client.get(f'/api/evaluations/{tid}').json()
        self.assertEqual(view['report']['status'],'partial'); self.assertFalse(view['report']['complete'])
        self.assertEqual(next(m for m in view['modules'] if m['id']=='report')['status'],'partial')
        r.update(partial['id'],status='completed_with_issues')
        for module in ('effectiveness','novelty'): seed_run(tid,module)
        view=self.client.get(f'/api/evaluations/{tid}').json()
        self.assertTrue(view['report']['complete']); self.assertEqual(view['report']['status'],'completed')
        failure=seed_run(tid,'effectiveness',status='failed')
        view=self.client.get(f'/api/evaluations/{tid}').json()
        self.assertEqual(view['report']['status'],'completed_with_issues')
        self.assertTrue(any(x['report_available'] and x['success'] for x in view['report']['dimensions']))
        self.assertTrue(any(x['status']=='failed' and not x['success'] for x in view['report']['dimensions']))

if __name__=='__main__':
    unittest.main(verbosity=2)
