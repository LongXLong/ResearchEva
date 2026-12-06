"""Run-specific read-only evidence and unified dimension reports."""
from __future__ import annotations
import hashlib, io, json, shutil, subprocess, zipfile, re
from pathlib import Path
from uuid import uuid4
from urllib.parse import quote
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, Response
from . import storage as s, runs as r, adapters as a
from . import module_entry
router=APIRouter(prefix='/api')

@router.get('/evaluations/{tid}/materials')
def materials(tid:str):
    s.get_task(tid)
    return s.inspect(s.task_dir(tid)/'materials')

@router.post('/evaluations/{tid}/materials')
def attach_materials(tid:str,body:dict):
    task=s.get_task(tid)
    if task['status'] in {'queued','running'} or any(x['status'] in {'queued','running'} for x in r.list_runs(tid)):
        raise HTTPException(409,'Cannot append material while assessment is running; wait for completion')
    pid=body.get('package_path','')
    with s.connect() as db: found=db.execute('SELECT id FROM packages WHERE id=?',(pid,)).fetchone()
    if not found: raise ValueError('Supplementary material has not been uploaded')
    source=s.DATA/'packages'/pid/'materials'
    # Namespace every attachment so historical cited source files are never replaced.
    target=s.task_dir(tid)/'materials'/'attachments'/uuid4().hex
    try: shutil.copytree(source,target)
    except Exception:
        shutil.rmtree(target,ignore_errors=True)
        raise
    s.event(tid,'Appended material in an independent namespace; original inputs and historical evidence retained. Confirm the new selection')
    return s.inspect(s.task_dir(tid)/'materials')

@router.patch('/evaluations/{tid}/configuration')
def configure(tid:str,body:dict):
    r.configure(tid,body); return r.view(tid)

@router.post('/evaluations/{tid}/modules/{module}/start')
def start(tid:str,module:str,body:dict):
    try: run=r.start(tid,module,rerun=body.get('rerun') is True)
    except ValueError as exc: raise HTTPException(409,str(exc))
    return r.describe(run)

@router.get('/evaluations/{tid}/runs/{rid}')
def get_run(tid:str,rid:str): return r.describe(r.get(rid,tid))

@router.post('/evaluations/{tid}/runs/{rid}/resume')
def resume_run(tid:str,rid:str,body:dict):
    r.get(rid,tid)
    try: run=r.resume(rid,str(body.get('action') or ''))
    except ValueError as exc: raise HTTPException(409,str(exc))
    return r.describe(run)

@router.get('/evaluations/{tid}/runs/{rid}/files/{name:path}')
def artifact(tid:str,rid:str,name:str):
    run=r.get(rid,tid); directory=r.run_dir(run)
    if name in {'logs/run.log','logs/worker.log','inputs.json','commands.jsonl'}:
        target=s.inside(directory,name)
    elif run['legacy']:
        _,paths=s.committed(directory/'output'); target=s.inside(directory,name)
        if target not in paths.values(): raise HTTPException(404,'Not a report file published by the legacy task')
    else:
        index=a.read(directory/'artifacts.json',{})
        if name not in index: raise HTTPException(404,'This run did not publish that artifact')
        target=s.inside(directory,name)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=index[name]: raise HTTPException(409,'Original artifact hash changed; inspect the run directory')
    if not target.is_file(): raise HTTPException(404,'Artifact not generated yet')
    return FileResponse(target,filename=target.name)

@router.get('/evaluations/{tid}/runs/{rid}/source')
def source(tid:str,rid:str,location:str):
    run=r.get(rid,tid)
    if run['module']!='fidelity': raise ValueError('This is not a fidelity run')
    result=r.describe(run)['result'] or {}
    if location not in {p for b in result.get('blocks',[]) for p in b['locations']}: raise ValueError('Not a code reference published by this run')
    relative,start,end=re.match(r'^(.*?)(?::(\d+)(?:[-:](\d+))?)?$',location).groups()
    inputs=json.loads(run['config'])['inputs']; root=s.task_dir(tid)/'materials'/inputs['code_root']
    p=Path(relative)
    if p.is_absolute():
        try: relative=p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError: raise ValueError('Source reference escapes the selected repository')
    target=s.inside(root,relative)
    if not target.is_file(): raise HTTPException(404,'Referenced source file not found')
    if target.stat().st_size>5*1024**2: raise ValueError('Source file too large; inspect it in task materials')
    lines=target.read_text(encoding='utf-8',errors='replace').splitlines(); first=max(1,int(start or 1)); last=min(len(lines),int(end or (first+100)))
    return PlainTextResponse(location+'\n\n'+'\n'.join(f'{i}: {lines[i-1]}' for i in range(first,last+1)))

@router.get('/evaluations/{tid}/runs/{rid}/requirements/{requirement}')
def requirement(tid:str,rid:str,requirement:str):
    run=r.get(rid,tid); result=r.describe(run)['result'] or {}
    if run['module']!='effectiveness' or run['mode']!='paper': raise ValueError('This is not a paper effectiveness assessment')
    req=next((x for x in result.get('requirements',[]) if x['experiment_id']==requirement),None)
    if not req: raise HTTPException(404,'Validation requirement not found')
    assessment=next((x for x in result.get('assessments',[]) if x['system_experiment_id']==requirement),None)
    ids=(assessment or {}).get('author_experiment_ids',[])
    return {'run_id':rid,'requirement':req,'assessment':assessment,'author_experiments':[x for x in result.get('author_experiments',[]) if x['experiment_id'] in ids],'paper_source':result.get('paper_source'),
            'original_artifacts':['output/plan.json','output/assessment.json','output/author_experiments.json','output/paper_source.json']}

@router.get('/evaluations/{tid}/runs/{rid}/matches/{index}')
def match(tid:str,rid:str,index:int):
    run=r.get(rid,tid); result=r.describe(run)['result'] or {}; cases=result.get('cases',[])
    if run['module']!='novelty' or not 0<=index<len(cases): raise HTTPException(404,'Matching judgment not found in this run')
    return {'run_id':rid,'space_identity':result.get('space_identity'),'case':cases[index],'space':result.get('space')}

@router.post('/evaluations/{tid}/spaces/validate')
def validate_space(tid:str,body:dict):
    s.get_task(tid); source=s.inside(s.task_dir(tid)/'materials',body.get('space_path',''))
    for name in ('problem_taxonomy.json','solution_taxonomy.json','contribution_edges.json'):
        if not (source/name).is_file(): raise ValueError('Frozen landscape is missing '+name)
    destination=s.task_dir(tid)/'space_checks'/uuid4().hex; shutil.copytree(source,destination/'space')
    result=subprocess.run([module_entry('novelty-eva'),'validate-space','--space-dir',str(destination/'space')],cwd=destination,env=r.environment(),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    (destination/'validate.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    try: integrity=json.loads(result.stdout[result.stdout.index('{'):])
    except (ValueError,json.JSONDecodeError): integrity={'valid':False,'errors':[result.stderr[-1000:]]}
    return {'valid':result.returncode==0 and integrity.get('valid') is True,'integrity':integrity,'check_id':destination.name}

def report_document(tid):
    view=r.view(tid)
    from .scoring import store as score_store
    score_store.init()
    scores=[]
    for record in score_store.list_for_task(tid):
        result=record.get('result') or {}; total=result.get('total') or {}
        scores.append({'score_id':record['id'],'status':record['status'],'created':record['created'],
                       'source_runs':(record.get('config') or {}).get('source_runs'),
                       'total':{'status':total.get('status'),'score':total.get('score'),
                                'display':total.get('display'),'candidate_score':total.get('candidate_score'),
                                'candidate_display':total.get('candidate_display'),
                                'blockers':total.get('blockers')}})
    return {'task_id':tid,'name':view['name'],'status':view['status'],'notice':'Original conclusions are retained for each dimension. Composite scoring is published only when all three modules have formal scores.','composite_scores':scores,'dimensions':[
        {'module':m,'selected':view['config'][m]['enabled'],'readiness':view['readiness']['modules'][m],'runs':[{'id':run['id'],'mode':run['mode'],'status':run['status'],'stage':run['stage'],'error':run['error'],'inputs':run['inputs'],'build_status':run['build_status'],'evaluation_status':run['evaluation_status'],'model_snapshot':run.get('model_snapshot'),'statistics':run.get('statistics'),'resume':run.get('resume'),'original_conclusion':run['result'],
          'artifacts':[{'path':p,'url':f'/api/evaluations/{tid}/runs/{run["id"]}/files/'+quote(p,safe='/'),
                        'archive_path':m+'/'+run['id']+'/'+p} for p in run['artifacts']]} for run in view['runs'] if run['module']==m]} for m in r.MODULES]}

def report_markdown(doc):
    lines=['# Three-Dimensional Assessment Report','',f'Task: {doc["task_id"]}  {doc["name"]}',f'Status: {doc["status"]}',doc['notice'],'']
    for dim in doc['dimensions']:
        lines += ['## '+r.MODULES[dim['module']],f'Selected: {dim["selected"]}']
        if not dim['runs']: lines+=['Not run. '+'; '.join(dim['readiness']['material_errors']+dim['readiness']['runtime_errors']+dim['readiness'].get('environment_errors',[]))]
        for run in dim['runs']:
            lines += [f'### Run {run["id"]}',f'Mode: {run["mode"]}; status: {run["status"]}; stage: {run["stage"]}',run['error']]
            snapshot=run.get('model_snapshot') or {}
            if snapshot.get('recorded'):
                lines += ['Model usage:']
                for role in snapshot.get('roles',[]):
                    lines += [f'- {role.get("label")} ({role.get("source_label")}): model `{role.get("model")}`; endpoint {role.get("base_url") or "Not recorded"}']
            else:
                lines += ['Model usage: not recorded (this run predates model snapshots)']
            stats=run.get('statistics') or {}
            if stats.get('recorded'):
                retrieval=stats.get('retrieval') or {}; screening=stats.get('screening') or {}; build=stats.get('build') or {}
                shown=lambda value:'Not recorded' if value is None else value
                lines += [f'Retrieval: service returned {shown(retrieval.get("returned_records"))}; source-filtered {shown(retrieval.get("source_filtered_records"))}; local-term-filtered {shown(retrieval.get("local_retained_records"))}; deduplicated candidates {shown(retrieval.get("merged_candidates"))}',
                          f'Screening: this round {shown(screening.get("screened_this_round_count"))}; cumulative {shown(screening.get("screened_cumulative_count"))}; pending {shown(screening.get("pending_record_count"))}; eligible {shown(screening.get("eligible_record_count"))}; selected for full text {shown(screening.get("selected_for_build_count"))}',
                          ('Construction: not started' if not build.get('started') else
                           f'Construction: downloaded {shown(build.get("downloaded_pdf_count"))}; parsed {shown(build.get("parsed_paper_count"))}; contributions extracted {shown(build.get("extracted_paper_count"))}; admitted {shown(build.get("admitted_paper_count"))}; final corpus {shown(build.get("final_space_paper_count"))}')]
            lines += ['Inputs and original conclusions:','```json',json.dumps({'inputs':run['inputs'],'original_conclusion':run['original_conclusion']},ensure_ascii=False,indent=2),'```']
            lines += [f'- [{x["path"]}]({x["url"]}) | [File in report archive]({x["archive_path"]})' for x in run['artifacts']]
    if doc.get('composite_scores'):
        lines += ['## Composite Scoring Records']
        for record in doc['composite_scores']:
            total=record.get('total') or {}
            lines += [f'- `{record["score_id"]}` | {record["status"]} | Total status: {total.get("status")} | '
                      f'Formal: {total.get("score")} | Candidate: {total.get("candidate_score")}']
    return '\n'.join(lines)

@router.get('/evaluations/{tid}/unified-report')
def unified(tid:str,format:str='md'):
    doc=report_document(tid)
    body=json.dumps(doc,ensure_ascii=False,indent=2) if format=='json' else report_markdown(doc)
    return Response(body,media_type='application/json' if format=='json' else 'text/markdown',headers={'Content-Disposition':f'attachment; filename="unified_report.{"json" if format=="json" else "md"}"'})

def compatible_download(tid,name):
    if name in {'unified_report.md','unified_report.json'}: return unified(tid,'json' if name.endswith('.json') else 'md')
    records=r.list_runs(tid,'fidelity')
    # Historical fixed URLs remain bound to the historical fidelity result if it exists.
    legacy=next((x for x in records if x['legacy']),None)
    chosen=[legacy] if legacy else records
    for run in chosen:
        directory=r.run_dir(run)
        if name in {'run.log','worker.log'}: return artifact(tid,run['id'],'logs/'+name)
        if (directory/'output'/'result_manifest.json').is_file():
            _,paths=s.committed(directory/'output')
            if name in paths: return artifact(tid,run['id'],paths[name].relative_to(directory).as_posix())
    raise HTTPException(404,'No published fidelity report yet')

def latest_source(tid,location):
    records=r.list_runs(tid,'fidelity'); legacy=next((x for x in records if x['legacy']),None)
    for run in ([legacy] if legacy else records):
        if r.describe(run)['result']: return source(tid,run['id'],location)
    raise HTTPException(404,'No published code evidence yet')

def unified_bundle(tid):
    doc=report_document(tid); buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('unified_report.json',json.dumps(doc,ensure_ascii=False,indent=2)); z.writestr('unified_report.md',report_markdown(doc))
        for dim in doc['dimensions']:
            for run in dim['runs']:
                for item in run['artifacts']:
                    response=artifact(tid,run['id'],item['path'])
                    z.write(response.path,dim['module']+'/'+run['id']+'/'+item['path'])
    return Response(buffer.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="three-dimension-report.zip"'})
