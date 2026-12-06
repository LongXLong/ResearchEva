from __future__ import annotations
import json, os, shutil, subprocess, sys, zipfile, io
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4
from urllib.parse import quote
from threading import Thread
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response
from . import storage as s, runs as mr
from . import model_config, execution, model_settings, admin_api

@asynccontextmanager
async def lifespan(app):
    s.init(); s.reconcile()
    from .scoring import store as score_store
    score_store.init()
    admin_api.start()
    yield

app=FastAPI(title='ResearchEva | Three-Dimensional Research Assessment',lifespan=lifespan)

@app.exception_handler(ValueError)
async def invalid(request: Request, exc: ValueError):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=400,content={'detail':str(exc)})

def package_root(pid):
    # package_path is an opaque server-issued identifier, never a client filesystem path.
    with s.connect() as db: row=db.execute('SELECT id FROM packages WHERE id=?',(pid,)).fetchone()
    if not row: raise ValueError('Uploaded material not found; upload again')
    return s.DATA/'packages'/pid/'materials'

def readiness():
    profiles=model_config.profiles()
    modules={m:{'ready':cfg['configured'],'errors':cfg['missing'],'config':cfg} for m,cfg in profiles.items()}
    fidelity=modules['fidelity:presence']
    return {'ready':fidelity['ready'],
            'all_profiles_configured':all(cfg['configured'] for cfg in profiles.values()),
            'checks':[{'label':'Model settings by module and mode','ready':fidelity['ready'],'hint':'; '.join(fidelity['errors'])},
                      {'label':'Script execution isolation','ready':not execution.environment_errors('effectiveness',{'mode':'execute'}),'hint':execution.REASON}],
            'summary':'Checks configuration presence by module and mode without model requests; actual runs verify connectivity.',
            'profiles':profiles,
            'execution':execution.status(),
            'modules':modules}

@app.get('/api/runtime/readiness')
def runtime(): return readiness()

@app.get('/api/evaluations/{tid}/readiness')
def task_readiness(tid: str):
    if mr.config(tid):
        result=mr.readiness(tid); result['execution']=execution.status(); return result
    row=s.get_task(tid); bundle=readiness(); bundle['legacy_fidelity']={'ready':bundle['modules']['fidelity:presence']['ready'],
        'errors':bundle['modules']['fidelity:presence']['errors']}; bundle['task_id']=tid; return bundle

@app.post('/api/packages/upload')
async def upload(archive: UploadFile=File(...)):
    pid=uuid4().hex; directory=s.DATA/'packages'/pid
    directory.mkdir(parents=True)
    try:
        target=directory/'upload.zip'; total=0
        with target.open('wb') as dst:
            while chunk:=await archive.read(1024*1024):
                total+=len(chunk)
                if total>256*1024**2: raise ValueError('Upload limit: 256 MiB')
                dst.write(chunk)
        s.extract(target,directory/'materials')
        with s.connect() as db: db.execute('INSERT INTO packages VALUES(?,?)',(pid,s.now()))
    except (ValueError,OSError,zipfile.BadZipFile,RuntimeError) as exc:
        shutil.rmtree(directory,ignore_errors=True)
        raise ValueError('Archive upload failed: '+str(exc))
    finally: await archive.close()
    return {'package_path':pid,'filename':archive.filename}

@app.post('/api/packages/inspect')
def inspect(body: dict): return s.inspect(package_root(body.get('package_path','')))

@app.post('/api/evaluations')
def create(body: dict):
    if 'modules' in body.get('options',{}):
        return view(mr.create(body,package_root))
    root=package_root(body.get('package_path',''))
    inputs=body.get('input_overrides',{})
    s.validate_inputs(root,inputs)
    if body.get('options',{}).get('run_novelty') or body.get('options',{}).get('run_effectiveness'):
        raise ValueError('The legacy fidelity API does not support novelty or effectiveness; use the modular task API')
    tid=uuid4().hex; directory=s.task_dir(tid)
    try:
        shutil.copytree(root,directory/'materials')
        s.validate_inputs(directory/'materials',inputs)
        (directory/'output').mkdir(); (directory/'logs').mkdir()
        selected={'paper':inputs['paper'],'code_root':inputs['code_root']}
        (directory/'inputs.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding='utf-8')
        timestamp=s.now()
        with s.connect() as db:
            db.execute('INSERT INTO tasks(id,name,status,created,updated,inputs,stage) VALUES(?,?,?,?,?,?,?)',
                       (tid,str(body.get('name') or 'Code Fidelity Assessment')[:120],'draft',timestamp,timestamp,json.dumps(selected),'Waiting to start'))
    except Exception:
        shutil.rmtree(directory,ignore_errors=True)
        raise
    s.event(tid,'Legacy fidelity paper and repository selection confirmed; task saved')
    return view(tid)

@app.post('/api/evaluations/{tid}/start')
def start(tid: str):
    if mr.config(tid):
        started=[]; skipped=[]
        for module in mr.MODULES:
            settings=mr.config(tid)[module]
            if settings['enabled']:
                try:
                    run=mr.start(tid,module)
                    started.append({'module':module,'run_id':run['id']})
                except ValueError as exc: skipped.append({'module':module,'reason':str(exc)})
        result=view(tid); result['start_errors']={x['module']:x['reason'] for x in skipped}
        result['start_results']={'started':started,'skipped':skipped,'rule':'at_least_one_selected_module'}
        return result
    row=s.get_task(tid)
    if row['status']!='draft': return view(tid)
    s.validate_inputs(s.task_dir(tid)/'materials',json.loads(row['inputs']))
    ready=readiness()
    if not ready['ready']: raise HTTPException(409,'；'.join(c['hint'] for c in ready['checks'] if not c['ready']))
    with s.connect() as db:
        changed=db.execute("UPDATE tasks SET status='queued',stage='Starting command-line worker',updated=? WHERE id=? AND status='draft'",(s.now(),tid)).rowcount
    if changed:
        s.event(tid,'Starting fidelity worker; the module supplies stages and events rather than exact progress percentages')
        try:
            env=os.environ.copy(); env['PYTHONPATH']=str(s.ROOT/'integration')+os.pathsep+str(s.ROOT/'fidelity'/'src')+os.pathsep+env.get('PYTHONPATH','')
            env['PYTHONUNBUFFERED']='1'; env['PYTHONDONTWRITEBYTECODE']='1'; env['RESEARCH_EVA_DATA']=str(s.DATA)
            with (s.task_dir(tid)/'logs'/'worker.log').open('ab') as log:
                proc=subprocess.Popen([sys.executable,'-m','research_eva.worker',tid],cwd=s.task_dir(tid),env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            # worker_pid/worker_birth are registered by the worker itself; the venv launcher may spawn
            # the actual interpreter, so the spawner PID may not identify the running worker.
            Thread(target=proc.wait,daemon=True).start()
        except Exception as exc:
            s.update(tid,status='failed',error='Background process failed to start: '+str(exc)); s.event(tid,str(exc))
    return view(tid)

@app.get('/api/evaluations')
def listing():
    s.reconcile()
    with s.connect() as db: ids=[r['id'] for r in db.execute('SELECT id FROM tasks ORDER BY created DESC')]
    fields={'id','name','status','createdAt','updatedAt','currentStage','currentTab','progress'}
    return {'items':[{k:v for k,v in mr.light_view(tid).items() if k in fields} for tid in ids]}

@app.get('/api/evaluations/{tid}')
def view(tid: str):
    if mr.config(tid): return mr.view(tid)
    row=s.get_task(tid); status=row['status']; directory=s.task_dir(tid)
    completed=status in {'completed','completed_with_issues'}; terminal=status in {'completed','completed_with_issues','failed','interrupted'}
    fidelity=None
    if (directory/'result.json').exists(): fidelity=json.loads((directory/'result.json').read_text(encoding='utf-8'))
    modules=[{'id':mid,'number':f'{i+1:02}','name':name,'status':('skipped' if mid in {'novelty','effectiveness'} else 'completed' if mid=='intake' or completed else status if mid=='fidelity' else 'queued'),
              'detail':'Not run in this round' if mid in {'novelty','effectiveness'} else row['stage']} for i,(mid,name) in enumerate([('intake','Material confirmation'),('novelty','Idea Novelty (not run)'),('fidelity','Code Fidelity Assessment'),('effectiveness','Idea Effectiveness (not run)'),('report','Original fidelity report')])]
    with s.connect() as db: events=[{'text':r['text'],'time':r['time'],'stage':'fidelity','tab':'Capability Block judgments'} for r in db.execute('SELECT * FROM events WHERE task_id=? ORDER BY seq DESC LIMIT 25',(tid,))]
    return {'id':tid,'name':row['name'],'createdAt':row['created'],'updatedAt':row['updated'],'status':status,'progress':100 if completed else 0,
            'progressIndeterminate':not terminal,'stageName':row['stage'],'currentStage':'fidelity' if status!='draft' else 'intake','currentTab':'Capability Block judgments' if status!='draft' else 'Material inventory',
            'modules':modules,'events':events,'error':row['error'],'inputs':json.loads(row['inputs']), 'options':{'run_novelty':False,'run_effectiveness':False},
            'snapshot':{'insights':{'fidelity':fidelity} if fidelity else None},'report':{'module':'fidelity','summary':'Original published fidelity artifacts','blocks':fidelity['blocks']} if completed and fidelity else None}

@app.get('/api/evaluations/{tid}/progress')
def progress(tid: str):
    s.reconcile(); return mr.light_view(tid)

@app.get('/api/evaluations/{tid}/report')
def report(tid: str):
    if mr.config(tid):
        from .module_api import unified
        return unified(tid)
    return download(tid,'system_fidelity.md')

@app.get('/api/evaluations/{tid}/files/{filename}')
def download(tid: str,filename: str):
    if mr.config(tid):
        from .module_api import compatible_download
        return compatible_download(tid,filename)
    row=s.get_task(tid); directory=s.task_dir(tid)
    if filename in {'run.log','worker.log'}:
        path=directory/'logs'/filename
    else:
        if row['status'] not in {'completed','completed_with_issues'}: raise HTTPException(409,'No report successfully published yet; check stage logs')
        _,paths=s.committed(directory/'output')
        aliases={'unified_report.md':'system_fidelity.md','unified_report.json':'system_fidelity.json'}
        name=aliases.get(filename,filename)
        if name not in paths: raise HTTPException(404,'Report asset not found')
        path=paths[name]
    if not path.is_file(): raise HTTPException(404,'Log not generated yet')
    return FileResponse(path,filename=path.name,media_type='text/plain' if path.suffix in {'.md','.log'} else None)

@app.get('/api/evaluations/{tid}/report-bundle')
def bundle(tid: str):
    if mr.config(tid):
        from .module_api import unified_bundle
        return unified_bundle(tid)
    if s.get_task(tid)['status'] not in {'completed','completed_with_issues'}: raise HTTPException(409,'Report not published yet')
    _,paths=s.committed(s.task_dir(tid)/'output'); buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
        for name,path in paths.items(): z.write(path,name)
    return Response(buffer.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="fidelity-report.zip"'})

@app.get('/api/evaluations/{tid}/source')
def source(tid: str,location: str):
    if mr.config(tid):
        from .module_api import latest_source
        return latest_source(tid,location)
    row=s.get_task(tid); directory=s.task_dir(tid)
    result_path=directory/'result.json'
    if not result_path.exists(): raise HTTPException(409,'No published evidence yet')
    projected=json.loads(result_path.read_text(encoding='utf-8'))
    if location not in {loc for b in projected['blocks'] for loc in b['locations']}: raise ValueError('This code location is not referenced by the module')
    match=s.re.match(r'^(.*?)(?::(\d+)(?:[-:](\d+))?)?$',location)
    relative,start,end=match.groups(); root=directory/'materials'/json.loads(row['inputs'])['code_root']
    # Absolute saved locations must still resolve into this task's selected code root.
    candidate=Path(relative)
    if candidate.is_absolute():
        try: relative=candidate.resolve().relative_to(root.resolve()).as_posix()
        except ValueError: raise ValueError('Code evidence path is outside the selected repository')
    target=s.inside(root,relative)
    if not target.is_file(): raise HTTPException(404,'Referenced source file not found: '+relative)
    if target.stat().st_size>5*1024**2: raise ValueError('Source file too large; inspect it in the task materials directory')
    lines=target.read_text(encoding='utf-8',errors='replace').splitlines()
    first=max(1,int(start or 1)); last=min(len(lines),int(end or (first+100)))
    return PlainTextResponse(location+'\n\n'+'\n'.join(f'{i}: {lines[i-1]}' for i in range(first,last+1)))

@app.delete('/api/evaluations/{tid}')
def delete(tid: str):
    row=s.get_task(tid)
    if row['status'] in {'running','queued'} or any(r['status'] in {'running','queued'} for r in mr.list_runs(tid)): raise HTTPException(409,'Cannot delete a running task')
    from .scoring import store as score_store
    score_store.init()
    if any(record['status'] in {'queued','running'} for record in score_store.list_for_task(tid)): raise HTTPException(409,'Cannot delete a task while composite scoring is active')
    with s.connect() as db:
        db.execute('DELETE FROM composite_scores WHERE task_id=?',(tid,)); db.execute('DELETE FROM score_applicability WHERE task_id=?',(tid,)); db.execute('DELETE FROM run_events WHERE run_id IN (SELECT id FROM module_runs WHERE task_id=?)',(tid,)); db.execute('DELETE FROM module_runs WHERE task_id=?',(tid,)); db.execute('DELETE FROM events WHERE task_id=?',(tid,)); db.execute('DELETE FROM tasks WHERE id=?',(tid,))
    shutil.rmtree(s.task_dir(tid))
    return {'id':tid,'deleted':True}

def control(tid: str, action: str):
    s.get_task(tid)
    raise HTTPException(409,'This integration endpoint does not pause, resume, or cancel runs. Create a new run from the module page; previous artifacts and logs remain available.')

from .module_api import router as module_router
from .scoring.api import router as scoring_router
app.include_router(module_router)
app.include_router(scoring_router)
app.include_router(model_settings.router)
app.add_api_route('/api/evaluations/{tid}/{action}',control,methods=['POST'])
