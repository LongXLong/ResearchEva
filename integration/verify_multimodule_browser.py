"""End-to-end page acceptance. Real CLI failures + explicit synthetic result fixtures."""
from __future__ import annotations
import json, os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import httpx,psutil
from playwright.sync_api import sync_playwright
from research_eva import storage as s,runs as r
from sample_contracts import sample_archive,settings_all,seed_run,SAMPLE
from test_integration import archive,pdf,fixture

OUT=Path(os.environ.get('RESEARCH_EVA_BROWSER_OUT',Path(__file__).resolve().parent/'verification_v2'));OUT.mkdir(exist_ok=True)
s.DATA=Path(os.environ.get('RESEARCH_EVA_BROWSER_DATA',OUT/'browser-data'))
API_PORT=int(os.environ.get('RESEARCH_EVA_BROWSER_API_PORT','8010'))
VITE_BASE=os.environ.get('RESEARCH_EVA_BROWSER_BASE','http://127.0.0.1:5174').rstrip('/')
class LocalFailure(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length','0')))
        time.sleep(2)
        data=json.dumps({'error':{'message':'LOCAL_FAILURE_TEST_ONLY: no real model service configured','type':'authentication_error'}}).encode()
        self.send_response(401);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def log_message(self,*args): pass
server=ThreadingHTTPServer(('127.0.0.1',18091),LocalFailure);threading.Thread(target=server.serve_forever,daemon=True).start()
env=r.environment();env.update(RESEARCH_EVA_DATA=str(s.DATA),OPENAI_API_KEY='LOCAL-FAILURE-TEST-ONLY',OPENAI_BASE_URL='http://127.0.0.1:18091/v1',FIDELITY_BASE_URL='http://127.0.0.1:18091/v1',NOVELTY_QWEN_BASE_URL='http://127.0.0.1:18091/v1',NOVELTY_GRAPH_LLM_RETRIES='0',FIDELITY_LLM_MAX_RETRIES='0',EFFECTIVENESS_REQUEST_TIMEOUT='5',HTTP_PROXY='',HTTPS_PROXY='',ALL_PROXY='',NO_PROXY='127.0.0.1,localhost')
client=httpx.Client(base_url=f'http://127.0.0.1:{API_PORT}',timeout=20)
def boot():
    with (OUT/'browser-api.log').open('ab') as log:
        proc=subprocess.Popen([os.environ.get('RESEARCH_EVA_VERIFY_PY') or sys.executable,'-m','uvicorn','research_eva.api:app','--host','127.0.0.1','--port',str(API_PORT)],cwd=s.ROOT,env=env,stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    for _ in range(100):
        if proc.poll() is not None: raise RuntimeError('API failed to boot')
        try:
            if client.get('/api/runtime/readiness').status_code==200: return proc
        except httpx.HTTPError: pass
        time.sleep(.1)
    raise RuntimeError('API boot timeout')
def wait_done(tid,module=None):
    for _ in range(400):
        value=client.get(f'/api/evaluations/{tid}/progress').json()
        active=[x for x in value.get('runs',[]) if x['status'] in {'queued','running'} and (not module or x['module']==module)]
        if not active: return value
        time.sleep(.1)
    raise RuntimeError('worker timeout: '+tid)
def click_stage(page,name):
    page.locator(f'.stage-item[data-stage="{name}"]').click()

def screenshot(page,name): page.screenshot(path=str(OUT/name),full_page=True)

proc=boot();results=[];errors=[]
try:
    sample=OUT/'SAMPLE_THREE_MODULES.zip';sample.write_bytes(sample_archive())
    with sync_playwright() as p:
        browser=p.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport={'width':1520,'height':1100});page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(VITE_BASE+'/plan5/')
        with page.expect_file_chooser() as chooser: page.locator('[data-action="upload"]').first.click()
        chooser.value.set_files(str(sample));page.locator('[data-module-enabled="novelty"]').wait_for();page.locator('[data-input-override="paper"]').wait_for()
        page.locator('[data-module-enabled="novelty"]').check()
        page.locator('[data-module-field="novelty.space_path"]').select_option('space')
        page.locator('[data-input-override="code_root"]').select_option('repo')
        page.locator('[data-input-override="proposal"]').select_option('proposal.md')
        page.locator('[data-task-name]').fill('SAMPLE THREE MODULES - NOT REAL ASSESSMENT')
        with page.expect_response(lambda x:x.url.endswith('/api/evaluations') and x.request.method=='POST') as created: page.locator('[data-action="create-draft"]').click()
        task=created.value.json();tid=task['id'];assert task['config']['novelty']['enabled']
        page.locator(f'[data-task-id="{tid}"]').click();page.locator('.stage-item').first.wait_for()
        # All three launches pass through actual page controls and actual CLI subprocesses.
        for module in ['fidelity','effectiveness','novelty']:
            click_stage(page,module)
            with page.expect_response(lambda response:'/modules/'+module+'/start' in response.url) as started: page.locator(f'[data-run-module="{module}"]').click()
            assert started.value.status==200,started.value.text()
            if module=='fidelity':
                started_run=started.value.json(); assert started_run['status'] in {'queued','running'}
                proc.terminate();proc.wait(10);proc=boot()
                recovered=client.get(f'/api/evaluations/{tid}/runs/{started_run["id"]}').json();assert recovered['status'] in {'queued','running'},recovered
                page.reload();page.locator('.stage-item').first.wait_for()
        view=wait_done(tid);assert all(x['status']=='failed' for x in view['runs']),view
        real_runs={x['module']:x['id'] for x in view['runs']};results.append({'scenario':'one task launches three modules','level':'real CLI failure paths only','task_id':tid,'run_ids':real_runs,'actual':'three actual module processes; local test endpoint returns 401; no real model evaluation'})
        # Append sample result runs, preserving all real failure logs.
        seeded={m:seed_run(tid,m) for m in settings_all()}
        page.reload();page.locator('.stage-item').first.wait_for()
        click_stage(page,'fidelity');page.locator('.fidelity-block').wait_for();assert page.locator('.saved-level').inner_text()=='Inconsistent / Unconfirmed · white';assert page.locator('.saved-review').inner_text()=='true'
        fidroot=f'/api/evaluations/{tid}/runs/{seeded["fidelity"]["id"]}'
        assert 'return a+b' in client.get(fidroot+'/source',params={'location':'main.py:1-2'}).text
        fidelity_report=next(x for x in r.describe(seeded['fidelity'])['artifacts'] if x.endswith('.md'));old_download=fidroot+'/files/'+fidelity_report;old_bytes=client.get(old_download).content
        screenshot(page,'fidelity-sample.png')
        click_stage(page,'effectiveness');page.locator('.effectiveness-requirement').wait_for();assert page.locator('.coverage').inner_text()=='Partially covered'
        req_url=page.locator('a').filter(has_text='Trace requirements, reported experiments, and paper evidence').get_attribute('href');req=client.get(req_url).json();assert req['requirement']['experiment_id']=='G001';assert req['author_experiments'][0]['experiment_id']=='A001';assert req['assessment']['criteria']['claim']['reference_evidence'][0]['paragraph_id']=='P001'
        page.locator('.effectiveness-requirement').scroll_into_view_if_needed();screenshot(page,'effectiveness-sample.png')
        click_stage(page,'novelty');page.locator('.novelty-match').wait_for();assert page.locator('.contribution-edge').count()==1
        match_url=page.locator('a').filter(has_text='Trace matches, taxonomy nodes, contribution links, and sources').get_attribute('href');matched=client.get(match_url).json();assert matched['space']['edges'][0]['problem_leaf_id']=='PLEAF';assert matched['case']['evaluation']['decision']['relationship_match']['status']=='undetermined';assert matched['space']['problems'][1]['evidence'][0]['paper_id']=='SAMPLE_PAPER'
        page.locator('.contribution-edge').scroll_into_view_if_needed();screenshot(page,'novelty-sample.png')
        page.locator('.novelty-match').scroll_into_view_if_needed();screenshot(page,'novelty-match-sample.png')
        page.locator('.novelty-match a[href="#node-PLEAF"]').click();assert page.locator('#node-PLEAF').is_visible()
        results.append({'scenario':'three dimension evidence comparison','level':'sample contract only','task_id':tid,'run_ids':{m:v['id'] for m,v in seeded.items()},'actual':'fidelity grade/review/code; effectiveness G001/A001/P001 coverage; novelty PLEAF/SLEAF/EDGE001/SAMPLE_PAPER match raw fixtures'})
        # Retry only effectiveness through the page. Other sample reports remain readable.
        click_stage(page,'effectiveness')
        with page.expect_response(lambda x:'/modules/effectiveness/start' in x.url) as rerun:page.locator('[data-run-module="effectiveness"]').click()
        rerun_id=rerun.value.json()['id'];assert rerun_id!=seeded['effectiveness']['id'];wait_done(tid,'effectiveness')
        assert client.get(old_download).content==old_bytes
        click_stage(page,'effectiveness');page.locator('[data-run-selection="effectiveness"]').select_option(seeded['effectiveness']['id']);page.locator('.coverage').wait_for();assert page.locator('.coverage').inner_text()=='Partial coverage'
        page.reload();page.locator('.coverage').wait_for();assert page.locator('[data-run-selection="effectiveness"]').input_value()==seeded['effectiveness']['id']
        results.append({'scenario':'single module retry / refresh','level':'real retry failure + sample report preservation','task_id':tid,'retry_run':rerun_id,'actual':'effectiveness alone got a new run; fidelity bytes identical; old effectiveness selection restored after refresh'})
        # Exercise script modes and new-space mode from task configuration.
        click_stage(page,'intake');page.locator('[data-module-field="effectiveness.mode"]').select_option('plan')
        page.locator('[data-save-configuration]').click();page.locator('[data-module-field="effectiveness.mode"]').wait_for()
        plan=seed_run(tid,'effectiveness',mode='plan');page.reload();page.locator('.stage-item').first.wait_for();click_stage(page,'effectiveness');page.locator('[data-run-selection="effectiveness"]').select_option(plan['id']);page.get_by_role('heading',name='Plan generated',exact=True).wait_for();assert 'No executed results available' in page.locator('.stage-body').inner_text()
        click_stage(page,'intake');page.locator('[data-module-field="effectiveness.mode"]').select_option('execute');page.locator('[data-execution-confirmed]').check()
        page.locator('[data-module-field="novelty.mode"]').select_option('build');page.locator('[data-module-field="novelty.input"]').select_option('idea')
        for key,value in [('novelty.idea.title','SAMPLE'),('novelty.idea.problem_text','Sample problem'),('novelty.idea.solution_text','Sample solution'),('novelty.domain','Software testing')]:page.locator(f'[data-module-field="{key}"]').fill(value)
        with page.expect_response(lambda x:x.request.method=='PATCH') as saved:page.locator('[data-save-configuration]').click()
        assert saved.value.json()['config']['effectiveness']['execution_confirmed']
        click_stage(page,'effectiveness')
        with page.expect_response(lambda x:'/modules/effectiveness/start' in x.url) as blocked:page.locator('[data-run-module="effectiveness"]').click()
        assert blocked.value.status==409,blocked.value.text()
        assert 'Script execution is unavailable' in blocked.value.text()
        click_stage(page,'novelty')
        with page.expect_response(lambda x:'/modules/novelty/start' in x.url):page.locator('[data-run-module="novelty"]').click()
        wait_done(tid,'novelty')
        values=client.get(f'/api/evaluations/{tid}').json();assert not any(x['mode']=='execute' for x in values['runs']);assert next(x for x in values['runs'] if x['id']==values['latest']['novelty'])['mode']=='build'
        results.append({'scenario':'mode switching','level':'real CLI entry/failure + sample plan view','task_id':tid,'actual':'paper / plan are distinct; execute is blocked before any script process; reuse and build enter corresponding real CLI commands; sample plan produces no measured metrics'})
        # Real API restart retains task and old report URLs.
        before={x['id']:x['status'] for x in values['runs']};proc.terminate();proc.wait(10);proc=boot();after=client.get(f'/api/evaluations/{tid}').json();assert before=={x['id']:x['status'] for x in after['runs']};assert client.get(old_download).content==old_bytes
        page.reload();page.locator('.stage-item').first.wait_for();click_stage(page,'report');page.get_by_role('heading',name='Three-dimensional report',exact=True).first.wait_for();assert client.get(f'/api/evaluations/{tid}/report-bundle').status_code==200;screenshot(page,'unified-report-sample.png')
        # Existing legacy task still opens with unrun modules.
        up=client.post('/api/packages/upload',files={'archive':('old.zip',archive({'paper.pdf':pdf(),'repo/main.py':'def add(a,b):\n    return a+b\n'}))}).json();legacy=client.post('/api/evaluations',json={'package_path':up['package_path'],'name':'SAMPLE LEGACY FIDELITY','input_overrides':{'paper':'paper.pdf','code_root':'repo'}}).json()['id'];fixture(legacy)
        page.locator('[data-page="history"]').first.click();page.locator('[data-action="refresh"]').click();page.locator(f'[data-task-id="{legacy}"]').click();click_stage(page,'effectiveness');page.get_by_role('heading',name='Effectiveness not run',exact=True).wait_for()
        results.append({'scenario':'history and service recovery','level':'sample history + real API restart','task_id':tid,'legacy_task':legacy,'actual':'all run identities/statuses and old bytes retained; legacy effectiveness unrun; unified ZIP downloaded'})
        # Paper-only upload: effectiveness can launch while fidelity reports missing code.
        paper_only=OUT/'SAMPLE_PAPER_ONLY.zip';paper_only.write_bytes(archive({'paper.pdf':pdf()}))
        page.locator('[data-page="history"]').first.click()
        with page.expect_file_chooser() as chooser:page.locator('[data-action="upload"]').first.click()
        chooser.value.set_files(str(paper_only));page.locator('[data-input-override="paper"]').wait_for()
        assert 'Missing code' in page.locator('.task-setup-shell').inner_text()
        with page.expect_response(lambda x:x.url.endswith('/api/evaluations') and x.request.method=='POST') as paper_created:page.locator('[data-action="create-draft"]').click()
        paper_tid=paper_created.value.json()['id'];page.locator(f'[data-task-id="{paper_tid}"]').click();click_stage(page,'effectiveness')
        with page.expect_response(lambda x:'/modules/effectiveness/start' in x.url) as paper_started:page.locator('[data-run-module="effectiveness"]').click()
        assert paper_started.value.status==200;paper_view=wait_done(paper_tid)
        assert not [x for x in paper_view['runs'] if x['module']=='fidelity']
        assert client.get(old_download).content==old_bytes
        results.append({'scenario':'paper-only material isolation','level':'real page/CLI failure check','task_id':paper_tid,'actual':'fidelity missing code; effectiveness independently launched; previous fidelity download unchanged'})
        click_stage(page,'intake');extra=OUT/'SAMPLE_EXTRA_CODE.zip';extra.write_bytes(archive({'repo/main.py':'# additional sample source\ndef add(a,b):\n    return a+b\n'}))
        with page.expect_file_chooser() as chooser:page.locator('[data-attach-materials]').click()
        with page.expect_response(lambda x:x.request.method=='POST' and x.url.endswith('/materials')) as attached:chooser.value.set_files(str(extra))
        assert attached.value.status==200
        page.locator('[data-input-override="code_root"]').wait_for()
        paths=attached.value.json()['input_candidates']['code_roots'];chosen=next(v for v in paths if v.startswith('attachments/') and v.endswith('/repo'))
        page.locator('[data-input-override="code_root"]').select_option(chosen)
        with page.expect_response(lambda x:x.request.method=='PATCH') as confirmed:page.locator('[data-save-configuration]').click()
        assert not confirmed.value.json()['readiness']['fidelity']['material_errors']
        assert client.get(old_download).content==old_bytes
        results.append({'scenario':'supplement missing materials','level':'real page and material persistence','task_id':paper_tid,'actual':'appended code under a new namespace; confirmed code selection; fidelity material check now ready; prior source/report unchanged'})
        assert not errors,errors
        browser.close()
    (OUT/'browser-acceptance.json').write_text(json.dumps({'real_successful_evaluation':False,'sample_task':tid,'checks':results,'page_errors':errors},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Multi-module browser acceptance passed',tid,flush=True)
finally:
    proc.terminate();proc.wait(10);server.shutdown();client.close()
