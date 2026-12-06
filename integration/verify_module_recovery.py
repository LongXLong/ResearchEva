"""Actual v2 module process recovery; a local 401 endpoint is a failure fixture, not a model."""
import json, os, subprocess, sys, threading, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import httpx,psutil
from research_eva import storage as s,runs as r
from sample_contracts import sample_archive,settings_all,seed_run
OUT=Path(__file__).resolve().parent/'verification_v2';s.DATA=OUT/'recovery-data';s.init()
class Failure(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length','0')));time.sleep(6)
        body=b'{"error":{"type":"authentication_error","message":"LOCAL FAILURE TEST ONLY"}}'
        try:
            self.send_response(401);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        except OSError: pass
    def log_message(self,*args):pass
stub=ThreadingHTTPServer(('127.0.0.1',18092),Failure);threading.Thread(target=stub.serve_forever,daemon=True).start()
env=r.environment();env.update(OPENAI_API_KEY='LOCAL FAILURE TEST ONLY',OPENAI_BASE_URL='http://127.0.0.1:18092/v1',HTTP_PROXY='',HTTPS_PROXY='',ALL_PROXY='',NO_PROXY='127.0.0.1',RESEARCH_EVA_DATA=str(s.DATA))
client=httpx.Client(base_url='http://127.0.0.1:8001',timeout=10)
def boot():
    with (OUT/'recovery-api.log').open('ab') as log:p=subprocess.Popen([sys.executable,'-m','uvicorn','research_eva.api:app','--port','8001'],env=env,stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    for _ in range(100):
        try:
            if client.get('/api/runtime/readiness').status_code==200:return p
        except httpx.HTTPError:pass
        time.sleep(.1)
    raise RuntimeError('API startup timeout')
def finish(rid):
    for _ in range(300):
        row=r.get(rid)
        if row['status'] not in {'queued','running'}:return row
        time.sleep(.1)
    raise RuntimeError('module timeout')
proc=boot()
try:
    upload=client.post('/api/packages/upload',files={'archive':('SAMPLE.zip',sample_archive())}).json()
    cfg=settings_all();cfg['novelty']['enabled']=False
    result=client.post('/api/evaluations',json={'package_path':upload['package_path'],'name':'RECOVERY TEST ONLY','options':{'modules':cfg},'input_overrides':{'paper':'paper.pdf','code_root':'repo','proposal':'proposal.md'}});result.raise_for_status();tid=result.json()['id']
    fid=seed_run(tid,'fidelity');artifact=next(x for x in r.describe(fid)['artifacts'] if x.endswith('.md'));url=f'/api/evaluations/{tid}/runs/{fid["id"]}/files/{artifact}';before=client.get(url).content
    first=client.post(f'/api/evaluations/{tid}/modules/effectiveness/start',json={}).json();rid=first['id']
    for _ in range(100):
        if r.get(rid)['child_pid']:break
        time.sleep(.1)
    pid=r.get(rid)['worker_pid'];proc.terminate();proc.wait(10);proc=boot()
    live=client.get(f'/api/evaluations/{tid}/progress').json();assert r.get(rid)['worker_pid']==pid;assert r.get(rid)['status']=='running'
    terminal=finish(rid);assert terminal['status']=='failed';assert client.get(url).content==before
    second=client.post(f'/api/evaluations/{tid}/modules/effectiveness/start',json={'rerun':True}).json();orphan=second['id']
    for _ in range(100):
        row=r.get(orphan)
        if row['child_pid']:break
        time.sleep(.1)
    assert row['child_pid'];psutil.Process(row['worker_pid']).kill()
    proc.terminate();proc.wait(10);proc=boot()
    reconciled=client.get(f'/api/evaluations/{tid}/progress').json();assert r.get(orphan)['status']=='interrupted';assert not psutil.pid_exists(row['child_pid']);assert client.get(url).content==before
    (OUT/'recovery-results.json').write_text(json.dumps({'task_id':tid,'real_successful_evaluation':False,'live_worker_survived_api_restart':True,'failure_run':rid,'orphan_run':orphan,'orphan_status':'interrupted','orphan_child_terminated':True,'fidelity_artifact_unchanged':True},ensure_ascii=False,indent=2),encoding='utf-8')
    print('V2 live-worker / orphan recovery passed',tid)
finally:
    proc.terminate();proc.wait(10);stub.shutdown();client.close()
