from __future__ import annotations
import io, json, os, tempfile, time, unittest, zipfile, hashlib
from pathlib import Path
from unittest.mock import patch
import pymupdf as fitz
from fastapi.testclient import TestClient
from research_eva import storage as s
from research_eva.api import app

def archive(files):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:
        for name,content in files.items(): z.writestr(name,content)
    return b.getvalue()

def pdf():
    d=fitz.open(); page=d.new_page(); page.insert_text((50,50),'INTERFACE TEST ONLY. The program adds two numbers.'); return d.tobytes()

def fixture(tid):
    # Synthetic API contract fixture; never counted as a real model evaluation.
    blocks=[{'block_id':'BLK001','block_name':'INTERFACE TEST ONLY','score':0.2,'level':'white','review_required':True,
             'white_fact_gate':{'status':'mixed_uncertainty_pending_review','confirmed':False},'reasons':['SYNTHETIC CONTRACT TEST'],'details':[]}]
    raw={'schema_version':'1.2','run_metadata':{'fidelity_scoring':{'blocks':blocks}}, 'block_mappings':[{'block_id':'BLK001','status':'not_found','commitment_judgments':[{'commitment_id':'C001','status':'insufficient_evidence','code_references':[{'path':'main.py:1-2'}]}]}]}
    output=s.task_dir(tid)/'output'; records={}
    for name,data in {'system_fidelity.json':json.dumps(raw).encode(),'system_fidelity.md':b'# SYNTHETIC CONTRACT TEST ONLY'}.items():
        target=output/'.results'/'fixture'/name; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(data)
        records[name]={'path':target.relative_to(output).as_posix(),'sha256':hashlib.sha256(data).hexdigest()}
    (output/'result_manifest.json').write_text(json.dumps({'schema_version':1,'files':records}))
    projected=s.projection(raw); (s.task_dir(tid)/'result.json').write_text(json.dumps(projected))
    s.update(tid,status='completed',stage='SYNTHETIC CONTRACT TEST ONLY'); return raw

class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.old=s.DATA; s.DATA=Path(self.temp.name)
        self.client=TestClient(app); self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None,None,None); s.DATA=self.old; self.temp.cleanup()
    def upload(self,files=None):
        response=self.client.post('/api/packages/upload',files={'archive':('test.zip',archive(files or {'paper.pdf':pdf(),'repo/main.py':'def add(a,b):\n    return a+b\n'}),'application/zip')})
        self.assertEqual(response.status_code,200,response.text); return response.json()['package_path']
    def create(self,pid=None,inputs=None):
        response=self.client.post('/api/evaluations',json={'package_path':pid or self.upload(),'input_overrides':inputs or {'paper':'paper.pdf','code_root':'repo'},'options':{'run_novelty':False,'run_effectiveness':False},'name':'INTERFACE TEST ONLY'})
        self.assertEqual(response.status_code,200,response.text); return response.json()['id']
    def test_missing_and_ambiguous_inputs(self):
        for files in [{'repo/a.py':'x=1'},{'p.pdf':pdf()}]:
            pid=self.upload(files); result=self.client.post('/api/packages/inspect',json={'package_path':pid}).json()
            self.assertEqual(result['readiness']['scope'],'materials_only')
            self.assertTrue(result['readiness']['ready'])
            self.assertEqual(self.client.post('/api/evaluations',json={'package_path':pid,'input_overrides':{}}).status_code,400)
        pid=self.upload({'a.pdf':pdf(),'b.pdf':pdf(),'one/a.py':'x=1','two/b.py':'x=2'})
        result=self.client.post('/api/packages/inspect',json={'package_path':pid}).json()
        self.assertEqual(result['recognized_inputs'],[])
        self.assertEqual(self.client.post('/api/evaluations',json={'package_path':pid,'input_overrides':{'code_root':'one'}}).status_code,400)
        self.create(pid,{'paper':'b.pdf','code_root':'two'})
    def test_zip_and_selection_traversal(self):
        for name in ['../evil.py','C:/evil.py','/evil.py','repo/../../evil.py','repo/a.py:stream','repo/CON.py']:
            r=self.client.post('/api/packages/upload',files={'archive':('bad.zip',archive({name:'x'}))}); self.assertEqual(r.status_code,400,(name,r.text))
        pid=self.upload()
        for bad in ['../paper.pdf','C:/paper.pdf','/paper.pdf']:
            self.assertEqual(self.client.post('/api/evaluations',json={'package_path':pid,'input_overrides':{'paper':bad,'code_root':'repo'}}).status_code,400)
        tid=self.create(pid)
        inputs=json.loads(s.get_task(tid)['inputs']); inputs['paper']='../paper.pdf'; s.update(tid,inputs=json.dumps(inputs))
        self.assertEqual(self.client.post(f'/api/evaluations/{tid}/start',json={}).status_code,400)
    def test_persistence_and_task_isolation(self):
        pid=self.upload(); tid=self.create(pid)
        (s.DATA/'packages'/pid/'materials'/'repo'/'main.py').write_text('changed')
        self.assertIn('def add',(s.task_dir(tid)/'materials'/'repo'/'main.py').read_text())
        with TestClient(app) as restarted:
            self.assertEqual(restarted.get(f'/api/evaluations/{tid}').json()['status'],'draft')
            self.assertEqual(restarted.get('/api/evaluations').json()['items'][0]['id'],tid)
    def test_missing_model_config(self):
        tid=self.create()
        with patch.dict(os.environ,{'OPENAI_API_KEY':''}):
            self.assertEqual(self.client.post(f'/api/evaluations/{tid}/start').status_code,409)
            self.assertEqual(s.get_task(tid)['status'],'draft')
    def test_duplicate_start(self):
        tid=self.create()
        with patch.dict(os.environ,{'OPENAI_API_KEY':'contract-test-only','OPENAI_BASE_URL':'http://127.0.0.1:1/v1'}), patch('research_eva.api.subprocess.Popen') as popen:
            popen.return_value.pid=os.getpid()
            first=self.client.post(f'/api/evaluations/{tid}/start').json()
            second=self.client.post(f'/api/evaluations/{tid}/start').json()
            self.assertEqual(first['id'],second['id']); self.assertEqual(popen.call_count,1)
    def test_orphan_recovery(self):
        tid=self.create(); s.update(tid,status='running',stage='paper_system_extract',worker_pid=99999999,worker_birth=1)
        s.reconcile(); self.assertEqual(s.get_task(tid)['status'],'interrupted')
    def test_committed_grade_source_and_download_contract(self):
        tid=self.create(); raw=fixture(tid)
        result=self.client.get(f'/api/evaluations/{tid}').json()['snapshot']['insights']['fidelity']['blocks'][0]
        for key in ['level','review_required','white_fact_gate','score']: self.assertEqual(result[key],raw['run_metadata']['fidelity_scoring']['blocks'][0][key])
        self.assertEqual(result['locations'],['main.py:1-2'])
        source=self.client.get(f'/api/evaluations/{tid}/source',params={'location':result['locations'][0]}); self.assertIn('return a+b',source.text)
        self.assertEqual(self.client.get(f'/api/evaluations/{tid}/source',params={'location':'../../secret'}).status_code,400)
        response=self.client.get(f'/api/evaluations/{tid}/report'); self.assertEqual(response.content,b'# SYNTHETIC CONTRACT TEST ONLY')
        self.assertEqual(self.client.get(f'/api/evaluations/{tid}/report-bundle').status_code,200)
        (s.task_dir(tid)/'output'/'.results'/'fixture'/'system_fidelity.md').write_text('tampered')
        self.assertEqual(self.client.get(f'/api/evaluations/{tid}/report').status_code,400)
    def test_real_cli_failure(self):
        tid=self.create()
        env={'OPENAI_API_KEY':'deliberately-invalid-local-failure-test','OPENAI_BASE_URL':'http://127.0.0.1:1/v1','FIDELITY_LLM_MAX_RETRIES':'0','FIDELITY_LLM_TIMEOUT':'2','FIDELITY_LLM_TOTAL_TIMEOUT':'5'}
        with patch.dict(os.environ,env): self.assertEqual(self.client.post(f'/api/evaluations/{tid}/start').status_code,200)
        deadline=time.time()+90
        while time.time()<deadline:
            row=s.get_task(tid)
            if row['status'] in {'failed','completed','interrupted'}: break
            time.sleep(.2)
        self.assertEqual(row['status'],'failed',row)
        self.assertNotEqual(row['exit_code'],0)
        self.assertTrue((s.task_dir(tid)/'logs'/'run.log').is_file())
        self.assertIn('Stage',self.client.get(f'/api/evaluations/{tid}/progress').json()['error'])
        self.assertEqual(self.client.get(f'/api/evaluations/{tid}/report').status_code,409)
        out=Path(__file__).parent/'verification'; out.mkdir(exist_ok=True)
        (out/'real-cli-failure.log').write_bytes((s.task_dir(tid)/'logs'/'run.log').read_bytes())
        (out/'cli_failure.json').write_text(json.dumps({'status':row['status'],'exit_code':row['exit_code'],'stage':row['stage'],'error':row['error']},ensure_ascii=False,indent=2),encoding='utf-8')
    def test_zero_exit_requires_artifacts(self):
        from research_eva.worker import main
        import psutil
        tid=self.create(); s.update(tid,status='queued',worker_pid=os.getpid(),worker_birth=psutil.Process().create_time())
        with patch.dict(os.environ, {'OPENAI_API_KEY':'test-only', 'OPENAI_BASE_URL':'http://127.0.0.1:1/v1'}), patch('research_eva.worker.subprocess.Popen') as run:
            run.return_value.pid=os.getpid(); run.return_value.stdout=iter(['[12:00:00] start contract_test\n']); run.return_value.wait.return_value=0
            main(tid)
        self.assertEqual(s.get_task(tid)['status'],'failed')
        self.assertIn('result_manifest',s.get_task(tid)['error'])
    def test_synthetic_worker_publication_retains_review(self):
        from research_eva.worker import main
        import psutil
        tid=self.create(); fixture(tid); s.update(tid,status='queued',worker_pid=os.getpid(),worker_birth=psutil.Process().create_time())
        with patch.dict(os.environ, {'OPENAI_API_KEY':'test-only', 'OPENAI_BASE_URL':'http://127.0.0.1:1/v1'}), patch('research_eva.worker.subprocess.Popen') as run:
            run.return_value.pid=os.getpid(); run.return_value.stdout=iter([]); run.return_value.wait.return_value=0
            main(tid)
        self.assertEqual(s.get_task(tid)['status'],'completed_with_issues')
        response=self.client.get(f'/api/evaluations/{tid}')
        self.assertTrue(response.json()['report']['blocks'][0]['review_required'])
        self.assertEqual(self.client.get(f'/api/evaluations/{tid}/report').status_code,200)

if __name__=='__main__': unittest.main(verbosity=2)
