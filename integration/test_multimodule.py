import json, os, sys, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from research_eva import storage as s, runs as r, adapters as a
from research_eva.api import app
from sample_contracts import sample_archive,settings_all,seed_run,sample_space,write_effectiveness
from test_integration import archive,pdf,fixture

class MultiModuleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.old=s.DATA;s.DATA=Path(self.temp.name);self.client=TestClient(app);self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None,None,None);s.DATA=self.old;self.temp.cleanup()
    def create(self,files=None,modules=None,inputs=None):
        upload=self.client.post('/api/packages/upload',files={'archive':('sample.zip',archive(files) if files else sample_archive())});self.assertEqual(upload.status_code,200,upload.text)
        response=self.client.post('/api/evaluations',json={'package_path':upload.json()['package_path'],'name':'SAMPLE CONTRACT ONLY','options':{'modules':modules or settings_all()},'input_overrides':inputs if inputs is not None else {'paper':'paper.pdf','proposal':'proposal.md','code_root':'repo'}})
        self.assertEqual(response.status_code,200,response.text);return response.json()['id']
    def test_paper_only_task_and_independent_readiness(self):
        tid=self.create({'paper.pdf':pdf()},inputs={'paper':'paper.pdf'})
        view=self.client.get(f'/api/evaluations/{tid}').json()
        self.assertIn('Source directory',view['readiness']['fidelity']['material_errors'][0]);self.assertEqual(view['readiness']['effectiveness']['material_errors'],[])
        self.assertEqual(self.client.post(f'/api/evaluations/{tid}/modules/fidelity/start',json={}).status_code,409)
    def test_real_frozen_space_validator_and_original_preserved(self):
        tid=self.create();root=s.task_dir(tid)/'materials'/'space';before={p.name:p.read_bytes() for p in root.iterdir()}
        result=self.client.post(f'/api/evaluations/{tid}/spaces/validate',json={'space_path':'space'});self.assertEqual(result.status_code,200,result.text);self.assertTrue(result.json()['valid'],result.text)
        self.assertEqual(before,{p.name:p.read_bytes() for p in root.iterdir()})
        self.assertEqual(self.client.post(f'/api/evaluations/{tid}/spaces/validate',json={'space_path':'../escape'}).status_code,400)
    def test_three_dimension_contract_and_run_specific_evidence(self):
        tid=self.create();runs={m:seed_run(tid,m) for m in settings_all()}
        view=self.client.get(f'/api/evaluations/{tid}').json();self.assertEqual(view['status'],'completed_with_issues')
        for module,run in runs.items(): self.assertEqual(view['latest'][module],run['id'])
        fid=runs['fidelity']['id'];self.assertIn('return a+b',self.client.get(f'/api/evaluations/{tid}/runs/{fid}/source',params={'location':'main.py:1-2'}).text)
        eff=runs['effectiveness']['id'];req=self.client.get(f'/api/evaluations/{tid}/runs/{eff}/requirements/G001').json();self.assertEqual(req['assessment']['coverage'],'Partially covered');self.assertEqual(req['author_experiments'][0]['experiment_id'],'A001')
        nov=runs['novelty']['id'];match=self.client.get(f'/api/evaluations/{tid}/runs/{nov}/matches/0').json();self.assertEqual(match['case']['evaluation']['decision']['relationship_match']['status'],'undetermined');self.assertEqual(match['space']['edges'][0]['problem_leaf_id'],'PLEAF')
        self.assertEqual(self.client.get(f'/api/evaluations/{tid}/report-bundle').status_code,200)
    def test_plan_is_not_measurement(self):
        tid=self.create();one=seed_run(tid,'effectiveness',mode='plan');result=r.describe(one)['result']
        self.assertEqual(result['conclusion'],'Plan generated');self.assertEqual(result['measured_results'],[])
        output=r.run_dir(one)/'output';write_effectiveness(output,'execute',False);self.assertEqual(a.effectiveness(output,'execute')['measured_results'],[])
        self.assertEqual(len(write_effectiveness(output,'execute',True)['measured_results']),1)
    def test_execution_requires_explicit_confirmation(self):
        cfg=settings_all();cfg['effectiveness'].update(mode='execute',execution_confirmed=False);tid=self.create(modules=cfg)
        response=self.client.post(f'/api/evaluations/{tid}/modules/effectiveness/start',json={});self.assertEqual(response.status_code,409);self.assertIn('confirm',response.json()['detail'].lower())
    def test_one_module_rerun_keeps_other_hashes_and_old_links(self):
        tid=self.create();old={m:seed_run(tid,m) for m in settings_all()};snapshot={m:(r.run_dir(run)/'artifacts.json').read_bytes() for m,run in old.items()}
        new=seed_run(tid,'effectiveness');self.assertNotEqual(new['id'],old['effectiveness']['id'])
        for m,run in old.items():
            self.assertEqual(snapshot[m],(r.run_dir(run)/'artifacts.json').read_bytes())
            for path in r.describe(run)['artifacts']: self.assertEqual(self.client.get(f'/api/evaluations/{tid}/runs/{run["id"]}/files/{path}').status_code,200)
        self.assertEqual(len(r.list_runs(tid,'effectiveness')),2)
    def test_old_fidelity_task_upgrade_and_fixed_download_preserved(self):
        upload=self.client.post('/api/packages/upload',files={'archive':('old.zip',archive({'paper.pdf':pdf(),'repo/main.py':'def add(a,b):\n    return a+b\n'}))}).json()
        tid=self.client.post('/api/evaluations',json={'package_path':upload['package_path'],'input_overrides':{'paper':'paper.pdf','code_root':'repo'}}).json()['id'];fixture(tid)
        before=self.client.get(f'/api/evaluations/{tid}/files/system_fidelity.md').content
        legacy=self.client.get(f'/api/evaluations/{tid}').json();self.assertEqual(next(m for m in legacy['modules'] if m['id']=='novelty')['status'],'skipped')
        cfg=settings_all();cfg['novelty']['enabled']=False
        self.assertEqual(self.client.patch(f'/api/evaluations/{tid}/configuration',json={'modules':cfg}).status_code,200)
        self.assertEqual(before,self.client.get(f'/api/evaluations/{tid}/files/system_fidelity.md').content)
        self.assertTrue(r.list_runs(tid,'fidelity')[0]['legacy'])
    def test_persistence_and_orphan_module_recovery(self):
        tid=self.create();old=seed_run(tid,'fidelity');rid=seed_run(tid,'effectiveness')['id'];r.update(rid,status='running',worker_pid=9999999,worker_birth=1)
        with TestClient(app) as restarted:
            view=restarted.get(f'/api/evaluations/{tid}/progress').json();self.assertEqual(next(x for x in view['runs'] if x['id']==rid)['status'],'interrupted');self.assertTrue(restarted.get(f'/api/evaluations/{tid}/runs/{old["id"]}').json()['result'])
    def test_wrong_task_and_artifact_tampering(self):
        tid=self.create();run=seed_run(tid,'effectiveness');other=self.create()
        self.assertEqual(self.client.get(f'/api/evaluations/{other}/runs/{run["id"]}').status_code,400)
        (r.run_dir(run)/'output'/'assessment.json').write_text('{}')
        self.assertEqual(self.client.get(f'/api/evaluations/{tid}/runs/{run["id"]}/files/output/assessment.json').status_code,409)
    def test_duplicate_module_start(self):
        tid=self.create()
        with patch.dict(os.environ,{'OPENAI_API_KEY':'TEST ONLY','OPENAI_BASE_URL':'http://127.0.0.1:1/v1'}),patch('research_eva.runs.subprocess.Popen') as popen:
            popen.return_value.pid=os.getpid()
            one=self.client.post(f'/api/evaluations/{tid}/modules/effectiveness/start',json={}).json();two=self.client.post(f'/api/evaluations/{tid}/modules/effectiveness/start',json={'rerun':True}).json()
            self.assertEqual(one['id'],two['id']);self.assertEqual(popen.call_count,1)
    def test_attachment_preserves_historical_source_and_blocks_active_run(self):
        tid=self.create();run=seed_run(tid,'fidelity');before=(s.task_dir(tid)/'materials'/'repo'/'main.py').read_bytes()
        upload=self.client.post('/api/packages/upload',files={'archive':('extra.zip',archive({'repo/main.py':'CHANGED IN ATTACHMENT ONLY'}))}).json()
        response=self.client.post(f'/api/evaluations/{tid}/materials',json={'package_path':upload['package_path']})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(before,(s.task_dir(tid)/'materials'/'repo'/'main.py').read_bytes())
        self.assertTrue(any(p.startswith('attachments/') for p in response.json()['input_candidates']['code_roots']))
        r.update(run['id'],status='running',worker_pid=os.getpid())
        self.assertEqual(self.client.post(f'/api/evaluations/{tid}/materials',json={'package_path':upload['package_path']}).status_code,409)
    def test_real_effectiveness_and_novelty_failure_entries(self):
        tid=self.create();cfg=r.config(tid)
        records=[]
        # Bypass only the API config guard to verify the actual CLI reports a missing model; no fabricated process output.
        env={'OPENAI_API_KEY':'LOCAL-FAILURE-TEST-ONLY','OPENAI_BASE_URL':'http://127.0.0.1:1/v1',
             'NOVELTY_QWEN_BASE_URL':'http://127.0.0.1:1/v1','NOVELTY_QWEN_API_KEY':'LOCAL-FAILURE-TEST-ONLY',
             'NOVELTY_GRAPH_LLM_RETRIES':'0','NOVELTY_GRAPH_LLM_TIMEOUT_SECONDS':'2',
             'FIDELITY_LLM_MAX_RETRIES':'0','EFFECTIVENESS_REQUEST_TIMEOUT':'3'}
        with patch.dict(os.environ,env), patch('research_eva.runs.runtime',return_value=[]):
            with patch.dict(os.environ,{'EFFECTIVENESS_BASE_URL':'','OPENAI_BASE_URL':''}):
                records.append(r.start(tid,'effectiveness'))
            records.append(r.start(tid,'novelty'))
            cfg['novelty'].update(mode='build',input='idea',domain='software testing',idea={'problem_text':'Sample test problem','solution_text':'Sample test solution'})
            # Wait for the reuse attempt to finish before starting the independent build attempt.
            self.wait(records[-1]['id']);r.configure(tid,{'modules':cfg})
            with patch.dict(os.environ,{'NOVELTY_QWEN_BASE_URL':''}):
                records.append(r.start(tid,'novelty',rerun=True))
        for record in records:
            row=self.wait(record['id']);self.assertEqual(row['status'],'failed',row);self.assertTrue(row['error'])
        reused=r.get(records[1]['id']);self.assertEqual(reused['build_status'],'completed');self.assertEqual(reused['evaluation_status'],'failed')
        source_cfg=r.config(tid);source_cfg['novelty'].update(mode='reuse',reuse_run_id=reused['id'],space_path='');r.configure(tid,{'modules':source_cfg})
        self.assertEqual(r.missing(tid,'novelty',source_cfg['novelty']),[])
        out=Path(__file__).parent/'verification_v2';out.mkdir(exist_ok=True)
        (out/'actual-cli-entries.json').write_text(json.dumps([{'module':x['module'],'mode':x['mode'],'status':r.get(x['id'])['status'],'build_status':r.get(x['id'])['build_status'],'error':r.get(x['id'])['error']} for x in records],ensure_ascii=False,indent=2),encoding='utf-8')
        for x in records:
            log_path=r.run_dir(x)/'logs'/'run.log'
            (out/f'actual-{x["module"]}-{x["mode"]}.log').write_bytes(log_path.read_bytes() if log_path.is_file() else b'')
    def wait(self,rid):
        import psutil
        until=time.time()+45
        while time.time()<until:
            row=r.get(rid)
            if row['status'] not in {'queued','running'}:
                if row['worker_pid'] and psutil.pid_exists(row['worker_pid']):
                    try: psutil.Process(row['worker_pid']).wait(5)
                    except psutil.Error: pass
                return row
            time.sleep(.1)
        self.fail('CLI did not exit within the test timeout: '+rid)

if __name__=='__main__': unittest.main(verbosity=2)
