"""Real CLI failure/lifecycle checks against a deliberately unavailable local model endpoint."""
import json, os, subprocess, sys, time
from pathlib import Path
import httpx, psutil
from test_integration import archive, pdf

OUT=Path(__file__).resolve().parent/'verification'
DATA=OUT/'lifecycle-data'
env=os.environ.copy()
env.update(RESEARCH_EVA_DATA=str(DATA),OPENAI_API_KEY='LOCAL-FAILURE-TEST-ONLY',FIDELITY_BASE_URL='http://127.0.0.1:1/v1',FIDELITY_LLM_TIMEOUT='12',FIDELITY_LLM_TOTAL_TIMEOUT='15',FIDELITY_LLM_MAX_RETRIES='0',PYTHONDONTWRITEBYTECODE='1')
client=httpx.Client(base_url='http://127.0.0.1:8001',timeout=15)
def boot():
    with (OUT/'lifecycle-api.log').open('ab') as log:
        proc=subprocess.Popen([sys.executable,'-m','uvicorn','research_eva.api:app','--host','127.0.0.1','--port','8001'],env=env,stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    for _ in range(100):
        if proc.poll() is not None: raise RuntimeError('verification API failed to start')
        try:
            if client.get('/api/runtime/readiness').status_code==200: return proc
        except httpx.HTTPError: pass
        time.sleep(.1)
    raise RuntimeError('API startup timeout')
def create():
    upload=client.post('/api/packages/upload',files={'archive':('LOCAL_FAILURE_TEST.zip',archive({'paper.pdf':pdf(),'repo/main.py':'def add(a,b):\n    return a+b\n'}))}).json()
    result=client.post('/api/evaluations',json={'package_path':upload['package_path'],'name':'LOCAL CLI FAILURE TEST ONLY','input_overrides':{'paper':'paper.pdf','code_root':'repo'}})
    result.raise_for_status(); return result.json()['id']
def row(tid):
    import sqlite3
    with sqlite3.connect(DATA/'tasks.sqlite3') as db:
        db.row_factory=sqlite3.Row
        return dict(db.execute('SELECT * FROM tasks WHERE id=?',(tid,)).fetchone())

proc=boot()
try:
    tid=create(); started=client.post(f'/api/evaluations/{tid}/start'); started.raise_for_status()
    client.post(f'/api/evaluations/{tid}/start').raise_for_status()
    original=row(tid)
    proc.terminate(); proc.wait(10); proc=boot()
    after=client.get(f'/api/evaluations/{tid}/progress').json()
    assert row(tid)['worker_pid']==original['worker_pid']
    assert after['status'] in {'queued','running'},after
    for _ in range(250):
        result=client.get(f'/api/evaluations/{tid}/progress').json()
        if result['status']=='failed': break
        time.sleep(.1)
    assert result['status']=='failed',result
    first=row(tid)
    # A separate real worker is forcibly interrupted, then reconciled using pid + creation time.
    second=create(); client.post(f'/api/evaluations/{second}/start').raise_for_status()
    for _ in range(100):
        r=row(second)
        if r['child_pid']: break
        time.sleep(.1)
    assert r['child_pid']
    psutil.Process(r['worker_pid']).kill()
    proc.terminate(); proc.wait(10); proc=boot()
    interrupted=client.get(f'/api/evaluations/{second}/progress').json()
    assert interrupted['status']=='interrupted',interrupted
    assert not psutil.pid_exists(r['child_pid']), 'orphan CLI must be terminated during recovery'
    (OUT/'lifecycle-results.json').write_text(json.dumps({'real_model_success':False,'restart_preserved_worker':True,'duplicate_start_worker_pid':original['worker_pid'],'failure_task':tid,'failure_exit_code':first['exit_code'],'failure_stage':first['stage'],'orphan_task':second,'orphan_status':interrupted['status'],'orphan_child_terminated':True},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Lifecycle checks passed: real CLI, duplicate start, API restart, worker failure, orphan recovery')
finally:
    proc.terminate(); proc.wait(10); client.close()
