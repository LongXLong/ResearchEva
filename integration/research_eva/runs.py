"""Append-only module runs over the original task and material store."""
from __future__ import annotations
import json, os, re, shutil, subprocess, sys, hashlib
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from threading import Thread
import psutil
from . import storage as s, model_config, execution, literature
from . import module_entry

MODULES={'fidelity':'Code Fidelity Assessment','effectiveness':'Idea Effectiveness Assessment','novelty':'Idea Novelty Assessment'}
TERMINAL={'completed','completed_with_issues','planned','failed','interrupted'}
# Resumable pauses recorded by underlying manifests; stopped modules without network/model/file failures.
PAUSED={'screening_incomplete','screening_insufficient','screening_scope_review_required','taxonomy_review_required','taxonomy_paused'}
COMPLETE={'completed','completed_with_issues','planned','failed','interrupted'}
TERMINAL |= PAUSED
RESUME_LABELS={
    'continue_screening':'Continue screening',
    'accept_over_limit':'Continue construction with full list',
    'resume_taxonomy':'Resume construction from checkpoint',
    'retry_review_tree':'Review taxonomy and continue',
    'finalize_space':'Validate built landscape and continue assessment',
}
SELECTION_PATTERN=re.compile(r'^[A-Za-z0-9_-]*$')

def init():
    with s.connect() as db:
        if 'config' not in {r['name'] for r in db.execute('PRAGMA table_info(tasks)')}:
            db.execute('ALTER TABLE tasks ADD COLUMN config TEXT')
        db.executescript('''CREATE TABLE IF NOT EXISTS module_runs (
          id TEXT PRIMARY KEY, task_id TEXT NOT NULL, module TEXT NOT NULL, mode TEXT NOT NULL,
          status TEXT NOT NULL, created TEXT, updated TEXT, config TEXT, stage TEXT DEFAULT '', error TEXT DEFAULT '',
          worker_pid INTEGER, worker_birth REAL, child_pid INTEGER, child_birth REAL, exit_code INTEGER,
          build_status TEXT DEFAULT 'not_run', evaluation_status TEXT DEFAULT 'not_run', legacy INTEGER DEFAULT 0);
          CREATE UNIQUE INDEX IF NOT EXISTS one_active_module ON module_runs(task_id,module) WHERE status IN ('queued','running');
          CREATE TABLE IF NOT EXISTS run_events(seq INTEGER PRIMARY KEY AUTOINCREMENT,run_id TEXT,text TEXT,time TEXT);''')
        # Added after the first release: worker-classified construction failures
        # (retrieval unavailable / rate limited / insufficient corpus / model
        # failure ...) plus their user-facing next-step advice, so the history
        # The view can show failure stage, category, and advice without requiring log inspection.
        columns={r['name'] for r in db.execute('PRAGMA table_info(module_runs)')}
        if 'error_category' not in columns:
            db.execute("ALTER TABLE module_runs ADD COLUMN error_category TEXT DEFAULT ''")
        if 'error_advice' not in columns:
            db.execute("ALTER TABLE module_runs ADD COLUMN error_advice TEXT DEFAULT ''")
        if 'queue_models' not in columns:
            db.execute("ALTER TABLE module_runs ADD COLUMN queue_models TEXT NOT NULL DEFAULT '[]'")

def run_dir(run):
    return s.task_dir(run['task_id']) if run.get('legacy') else s.task_dir(run['task_id'])/'runs'/run['id']


def queue_models(resolved):
    """Models one run must hold exclusively while it executes.

    A novelty BUILD executes in phases whose model needs do not overlap: the
    long screening phase calls only the construction model, and taxonomy
    design/audit/matching run later on the reasoning model.  Reserving the
    reasoning model for the whole run made every build mutually exclusive,
    because all builds share one reasoning model.  Locking only the
    construction model keeps runs that screen with the same model serialized,
    while builds with different construction models can screen in parallel;
    the concurrent reasoning calls later are assumed to be tolerated by the
    services.  Every other module (and novelty reuse) keeps the full set.
    """
    if resolved.get("module") == "novelty" and resolved.get("mode") == "build":
        construction = [role["model"] for role in resolved["roles"]
                        if role["name"] == "novelty_construction"]
        locked = {name.strip().casefold() for name in construction if name and name.strip()}
        if locked:
            return sorted(locked)
    roles = [role["model"] for role in resolved["roles"] if role["name"] != "novelty_reasoning"]
    roles.extend(step["model"] for step in model_config.novelty_step_models(resolved))
    return sorted({name.strip().casefold() for name in roles if name and name.strip()})


def claim_serial_slot(rid, worker_pid, worker_birth):
    """Reserve every model a run needs in one transaction, in FIFO order per model."""
    with s.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute("""SELECT id,status,queue_models,worker_pid,worker_birth FROM module_runs
                             WHERE status IN ('queued','running') ORDER BY created,rowid""").fetchall()
        run = next((row for row in rows if row['id'] == rid), None)
        if not run or (run['status'], run['worker_pid'], run['worker_birth']) != ('queued', worker_pid, worker_birth):
            return False
        models = set(json.loads(run['queue_models']))
        for row in rows:
            if row['id'] == rid:
                break
            other_models = set(json.loads(row['queue_models']))
            if not models or not other_models or models & other_models:
                return False
        for row in rows:
            if row['status'] != 'running':
                continue
            other_models = set(json.loads(row['queue_models']))
            if not models or not other_models or models & other_models:
                return False
        return db.execute("UPDATE module_runs SET status='running',stage=?,updated=? WHERE id=?",
                          ('Model queue released; preparing execution', s.now(), rid)).rowcount == 1

def get(rid,tid=None):
    with s.connect() as db: row=db.execute('SELECT * FROM module_runs WHERE id=?',(rid,)).fetchone()
    if not row or (tid and row['task_id']!=tid): raise ValueError('Run record not found or does not belong to this task')
    return dict(row)

def update(rid,**fields):
    fields['updated']=s.now()
    with s.connect() as db: db.execute('UPDATE module_runs SET '+','.join(k+'=?' for k in fields)+' WHERE id=?',(*fields.values(),rid))

def event(rid,text):
    with s.connect() as db: db.execute('INSERT INTO run_events(run_id,text,time) VALUES(?,?,?)',(rid,str(text)[:4000],s.now()))

def config(tid):
    raw=s.get_task(tid).get('config')
    return json.loads(raw) if raw else None

def selection(raw,label):
    """Validate one {credential_id, model} selection.  Missing values are allowed
    so a draft can be saved before the configuration is complete."""
    if raw is None: return {'credential_id':'','model':''}
    if not isinstance(raw,dict): raise ValueError(label+' must be an object')
    cid=str(raw.get('credential_id') or '').strip()
    model=str(raw.get('model') or '').strip()
    if len(cid)>64 or not SELECTION_PATTERN.match(cid): raise ValueError(label+' has an invalid credential ID')
    if len(model)>200: raise ValueError(label+' model name is too long')
    if any(ord(ch)<32 for ch in model): raise ValueError(label+' model name contains control characters')
    return {'credential_id':cid,'model':model}


def normalize(raw):
    if not isinstance(raw,dict): raise ValueError('Module options must be an object')
    unknown=set(raw)-set(MODULES)
    if unknown: raise ValueError('Unknown assessment module')
    result={}
    for name in MODULES:
        item=raw.get(name,{})
        if not isinstance(item,dict): raise ValueError('Module options must be an object')
        mode=item.get('mode',{'fidelity':'presence','effectiveness':'paper','novelty':'reuse'}[name])
        if mode not in {'fidelity':{'presence'},'effectiveness':{'paper','plan','execute'},'novelty':{'reuse','build'}}[name]: raise ValueError('Unsupported module mode: '+str(mode))
        result[name]={**item,'enabled':item.get('enabled') is True,'mode':mode}
        if name=='novelty':
            result[name]['input']=item.get('input','paper')
            if result[name]['input'] not in {'paper','idea'}: raise ValueError('Novelty input must be paper or idea')
            # Idea source for new construction: paper extraction or manual input. Historical settings
            # without this field retain manual-input semantics, never silently switching to paper extraction.
            idea_source=str(item.get('idea_source') or '').strip() or 'manual'
            if idea_source not in {'paper','manual'}: raise ValueError('Construction idea source must be paper or manual')
            if mode!='build': idea_source='manual'
            result[name]['idea_source']=idea_source
            space_path=str(item.get('space_path') or '').strip()
            reuse_run_id=str(item.get('reuse_run_id') or '').strip()
            if mode=='reuse' and space_path and reuse_run_id:
                raise ValueError('Select either an uploaded frozen landscape or a historical run, not both')
            result[name]['space_path']=space_path
            result[name]['reuse_run_id']=reuse_run_id
            result[name]['reasoning']=selection(item.get('reasoning'),'Reasoning model selection')
            result[name]['construction']=selection(item.get('construction'),'Construction model selection')
            for key,default,low,high in [('max_candidates',120,1,2000),('min_papers',10,1,1000),('max_papers',30,1,1000)]:
                try: value=int(item.get(key,default))
                except (TypeError,ValueError): raise ValueError('Literature count options must be integers')
                if not low<=value<=high: raise ValueError('Literature count option out of range')
                result[name][key]=value
            if result[name]['min_papers']>result[name]['max_papers']: raise ValueError('Minimum paper count must not exceed maximum')
        else:
            result[name]['llm']=selection(item.get('llm'),'Model selection')
    if not any(v['enabled'] for v in result.values()): raise ValueError('Select at least one assessment module')
    return result

def validate_paths(root,inputs):
    if not isinstance(inputs,dict): raise ValueError('Input selection must be an object')
    clean={}
    for key in ('paper','proposal','code_root'):
        value=inputs.get(key,'')
        if not value: continue
        p=s.inside(root,value)
        if key=='code_root':
            if not p.is_dir(): raise ValueError('Repository directory not found: '+str(value))
            if not any(x.is_file() and x.suffix.lower() in s.CODE_SUFFIXES for x in p.rglob('*')):
                raise ValueError('Repository contains no scannable source files: '+str(value))
        else:
            if not p.is_file(): raise ValueError('Material file not found: '+str(value))
        if key=='paper' and p.suffix.lower()!='.pdf': raise ValueError('Paper must be a PDF: '+str(value))
        if key=='proposal' and p.suffix.lower() not in s.PROPOSAL_SUFFIXES:
            raise ValueError('Research proposal must use '+ ', '.join(sorted(s.PROPOSAL_SUFFIXES)) +': '+str(value))
        clean[key]=value
    return clean

def missing(tid,module,settings,inputs=None):
    inputs=inputs if inputs is not None else json.loads(s.get_task(tid)['inputs'])
    root=s.task_dir(tid)/'materials'; errors=[]
    def need(role,label,suffixes=None):
        if not inputs.get(role): errors.append('Missing '+label); return
        try:
            p=s.inside(root,inputs[role])
            if not p.exists(): errors.append(label+' not found: '+str(inputs[role])); return
            if role=='code_root':
                if not p.is_dir(): errors.append('Repository path is not a directory: '+str(inputs[role]))
                elif not any(x.is_file() and x.suffix.lower() in s.CODE_SUFFIXES for x in p.rglob('*')):
                    errors.append('Repository contains no scannable source files: '+str(inputs[role]))
            elif suffixes and p.suffix.lower() not in suffixes:
                errors.append(f'Unsupported {label} type (expected {", ".join(sorted(suffixes))}): {inputs[role]}')
        except ValueError as exc: errors.append(str(exc))
    if module=='fidelity':
        need('paper','Paper PDF',{'.pdf'}); need('code_root','Source directory')
        if not errors:
            try: s.validate_inputs(root,inputs)
            except ValueError as exc: errors.append(str(exc))
    elif module=='effectiveness':
        if settings['mode']=='paper': need('paper','Paper PDF',{'.pdf'})
        else:
            need('proposal','Research proposal',s.PROPOSAL_SUFFIXES)
            if settings['mode']=='execute':
                need('code_root','Source directory')
                if settings.get('execution_confirmed') is not True: errors.append('Explicitly confirm execution of validation scripts')
    else:
        input_kind=settings.get('input','paper')
        idea_source=settings.get('idea_source','manual')
        mode=settings['mode']
        # Construction using a paper-extracted idea needs a valid PDF, not manually entered problem/solution text.
        seed_from_paper=mode=='build' and idea_source=='paper'
        if input_kind=='paper' or seed_from_paper: need('paper','Paper PDF',{'.pdf'})
        # Manual ideas are required for manual-source construction or idea assessment without a paper-extracted seed.
        requires_manual_idea=(mode=='build' and idea_source=='manual') or (input_kind=='idea' and not seed_from_paper)
        if requires_manual_idea:
            idea=settings.get('idea',{})
            if not isinstance(idea,dict) or not all(str(idea.get(k,'')).strip() for k in ('problem_text','solution_text')): errors.append('Research idea is missing its problem or solution')
        if settings['mode']=='reuse':
            space_path=str(settings.get('space_path') or '').strip()
            reuse_run_id=str(settings.get('reuse_run_id') or '').strip()
            if space_path and reuse_run_id:
                errors.append('Select either an uploaded frozen landscape or a historical run')
            elif reuse_run_id:
                try:
                    prev=get(reuse_run_id,tid)
                    if prev['build_status']!='completed' or not (run_dir(prev)/'output'/'space_snapshot').is_dir(): errors.append('Selected run has no validated frozen landscape')
                except ValueError as exc: errors.append(str(exc))
            elif space_path:
                try:
                    space=s.inside(root,space_path)
                    if not space.is_dir(): errors.append('Frozen landscape directory not found: '+space_path)
                    elif not all((space/n).is_file() for n in ('problem_taxonomy.json','solution_taxonomy.json','contribution_edges.json')): errors.append('Frozen landscape is missing a taxonomy or contribution-edge file')
                except ValueError as exc: errors.append(str(exc))
            else: errors.append('Select an uploaded frozen landscape or a completed construction run')
    return errors

def environment_errors(module,settings):
    result=execution.environment_errors(module,settings)
    if module=='effectiveness':
        from effectiveness_eva.core.private_memory import resolve_memory
        try:
            resolve_memory(s.ROOT/'validity'/'long_term_memory')
        except (ValueError, OSError) as exc:
            result.append(str(exc))
    if module=='novelty' and settings.get('mode')=='build':
        result+=literature.errors(literature.resolve())
    return result

def runtime(module,settings):
    errors=model_config.runtime_errors(module,settings)
    cmd={'fidelity':'fidelity-eva','effectiveness':'effectiveness-eva','novelty':'novelty-eva'}[module]
    if not module_entry(cmd): errors.append('Missing command-line entry '+cmd+'; reinstall the four local packages: python -m pip install -e ./fidelity -e ./validity -e ./novelty -e ./integration')
    return errors

def readiness(tid,cfg=None,inputs=None):
    cfg=cfg or config(tid)
    modules={}
    for m,v in cfg.items():
        material=missing(tid,m,v,inputs) if v['enabled'] else []
        runtime_errors=runtime(m,v) if v['enabled'] else []
        env_errors=environment_errors(m,v) if v['enabled'] else []
        modules[m]={'selected':v['enabled'],'mode':v['mode'],'material_errors':material,
                    'runtime_errors':runtime_errors,'environment_errors':env_errors,
                    'ready':bool(v['enabled'] and not (material or runtime_errors or env_errors)),
                    'config':model_config.public_module_config(m,v) if v['enabled'] else None}
        if m=='novelty' and v['enabled'] and v['mode']=='build':
            modules[m]['literature']=literature.public()
            modules[m]['warnings']=['Literature settings are frozen at run start from Model connections > Literature services. Connectivity is checked after launch; full-text availability is determined after downloading and parsing.']
    selected=[m for m in modules.values() if m['selected']]
    any_ready=any(m['ready'] for m in selected)
    all_ready=bool(selected) and all(m['ready'] for m in selected)
    result={'modules':modules,'any_ready':any_ready,'all_ready':all_ready,
            'overall_ready':any_ready,'overall_rule':'at_least_one_selected_module',
            'overall_label':'At least one selected module is ready','selected_modules':len(selected)}
    result.update(modules)
    return result

def create(body,package_root):
    cfg=normalize(body['options']['modules']); root=package_root(body.get('package_path',''))
    inputs=validate_paths(root,body.get('input_overrides',{}))
    tid=uuid4().hex; directory=s.task_dir(tid)
    try:
        shutil.copytree(root,directory/'materials'); (directory/'output').mkdir(); (directory/'logs').mkdir()
        stamp=s.now()
        with s.connect() as db:
            db.execute('INSERT INTO tasks(id,name,status,created,updated,inputs,stage,config) VALUES(?,?,?,?,?,?,?,?)',(tid,str(body.get('name') or 'Three-dimensional assessment')[:120],'draft',stamp,stamp,json.dumps(inputs),'Waiting for module start',json.dumps(cfg,ensure_ascii=False)))
        save_json(directory/'inputs.json',inputs); event_task='Module, mode, and input selections saved; each module can start independently'
        s.event(tid,event_task)
    except Exception:
        shutil.rmtree(directory,ignore_errors=True); raise
    return tid

def configure(tid,body):
    task=s.get_task(tid); cfg=normalize(body.get('modules',{}))
    inputs=validate_paths(s.task_dir(tid)/'materials',body.get('inputs',json.loads(task['inputs'])))
    # Import a historical fidelity result without rewriting any original artifacts or URLs.
    if not task.get('config'):
        with s.connect() as db:
            active=task['status'] in {'queued','running'}
            if active: raise ValueError('Legacy task is running; wait before adding modules')
            if task['status']!='draft':
                rid=uuid4().hex
                db.execute('INSERT INTO module_runs(id,task_id,module,mode,status,created,updated,config,stage,error,exit_code,legacy) VALUES(?,?,?,?,?,?,?,?,?,?,?,1)',(rid,tid,'fidelity','presence',task['status'],task['created'],task['updated'],json.dumps({'inputs':json.loads(task['inputs']),'settings':{'enabled':True,'mode':'presence'}}),task['stage'],task['error'],task['exit_code']))
    s.update(tid,config=json.dumps(cfg,ensure_ascii=False),inputs=json.dumps(inputs),stage='Module settings saved')
    return cfg

def save_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(temp,path)

def list_runs(tid,module=None):
    with s.connect() as db:
        query='SELECT * FROM module_runs WHERE task_id=?'+(' AND module=?' if module else '')+' ORDER BY created DESC,rowid DESC'
        return [dict(r) for r in db.execute(query,(tid,module) if module else (tid,))]

def start(tid,module,rerun=False,*,checkpoint_run=None):
    if module not in MODULES: raise ValueError('Unknown assessment module')
    cfg=config(tid)
    if not cfg: raise ValueError('Save module settings first')
    settings=cfg[module]
    if not settings['enabled']: raise ValueError('This module is not selected')
    active=list_runs(tid,module)
    for r in active:
        if r['status'] in {'queued','running'}: return r
    if active and not rerun: return active[0]
    problems=missing(tid,module,settings)+runtime(module,settings)+environment_errors(module,settings)
    if problems: raise ValueError(MODULES[module]+'：'+'；'.join(problems))
    resolved=model_config.resolve(module,settings)
    rid=uuid4().hex; timestamp=s.now(); payload={'inputs':json.loads(s.get_task(tid)['inputs']),'settings':settings}
    if checkpoint_run:
        previous = get(checkpoint_run, tid)
        original = json.loads(previous['config'])
        recoverable = ((module == 'effectiveness' and settings['mode'] == 'paper'
                        and previous['status'] in {'failed', 'interrupted'})
                       or (module == 'fidelity' and previous['status'] in {'failed','interrupted','completed_with_issues'}))
        if (not recoverable or previous['module'] != module or previous['mode'] != settings['mode']
                or original['inputs'] != payload['inputs'] or original['settings'] != settings):
            raise ValueError('Resume requires a recoverable run with the same task, materials, and model settings')
        payload['checkpoint_run'] = checkpoint_run
    import sqlite3
    try:
        with s.connect() as db: db.execute('INSERT INTO module_runs(id,task_id,module,mode,status,created,updated,config,stage,queue_models) VALUES(?,?,?,?,?,?,?,?,?,?)',(rid,tid,module,settings['mode'],'queued',timestamp,timestamp,json.dumps(payload,ensure_ascii=False),'Model queue: waiting for required models',json.dumps(queue_models(resolved))))
    except sqlite3.IntegrityError:
        return next(r for r in list_runs(tid,module) if r['status'] in {'queued','running'})
    run=get(rid); directory=run_dir(run); (directory/'logs').mkdir(parents=True); (directory/'output').mkdir()
    save_json(directory/'inputs.json',payload)
    # Freeze the non-sensitive model facts now; the worker re-resolves and
    # rewrites this file with the values it actually launches with.
    save_json(directory/'model_snapshot.json',model_config.snapshot(module,resolved,captured=s.now()))
    event(rid,'Inputs, mode, and model selection confirmed; created independent run '+rid)
    _launch(rid,directory)
    return get(rid)


def _launch(rid,directory):
    """Start the supervisor process for one queued run without duplicating it."""
    proc=None
    try:
        env=environment()
        (directory/'logs').mkdir(parents=True,exist_ok=True)
        with (directory/'logs'/'worker.log').open('ab') as log:
            proc=subprocess.Popen([sys.executable,'-m','research_eva.module_worker',rid],cwd=directory,env=env,stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        # module_worker registers its own worker_pid/worker_birth; see module_worker.main.
        Thread(target=proc.wait,daemon=True).start()
    except Exception as exc:
        update(rid,status='failed',error=str(exc)); event(rid,str(exc))
    return proc


def _construction_state(run):
    """Return (collection directory, manifest) for the run's latest build attempt."""
    base=run_dir(run)/'output'/'construction'
    manifests=list(base.rglob('space_manifest.json')) if base.is_dir() else []
    if not manifests: return None,{}
    latest=max(manifests,key=lambda p:p.stat().st_mtime)
    try: manifest=json.loads(latest.read_text(encoding='utf-8'))
    except (OSError,json.JSONDecodeError): return latest.parent,{}
    return latest.parent,manifest


def _known(manifest,key):
    value=manifest.get(key)
    return value if isinstance(value,(int,float)) and not isinstance(value,bool) else None


def resume_state(run):
    """Describe what the archived build can still do without guessing.

    The module row may say ``failed`` from older releases; the underlying
    manifest and required files decide whether an action is actually offered.
    """
    if run.get('legacy') or run.get('module')!='novelty' or run.get('mode')!='build':
        return {'available':False,'actions':[],'status':None}
    collection,manifest=_construction_state(run)
    status=str(manifest.get('status') or '') if manifest else ''
    counts={key:_known(manifest,key) for key in (
        'merged_candidate_count','automatic_candidate_count','screened_this_round_count',
        'screened_cumulative_count','pending_record_count','eligible_record_count',
        'selected_record_count','selected_for_build_count','final_space_paper_count',
    )}
    counts['min_space_papers']=(manifest.get('selection_config') or {}).get('min_space_papers')
    counts['max_space_papers']=(manifest.get('selection_config') or {}).get('max_space_papers')
    report=(manifest.get('screening_report') or {})
    if not report and collection:
        try: report=json.loads((collection/'reports'/'screening_report.json').read_text(encoding='utf-8'))
        except (OSError,json.JSONDecodeError): report={}
    counts['eligible_pass_rate']=(report.get('counts') or {}).get('eligible_pass_rate')
    build_report=collection/'reports'/'taxonomy_build_report.json' if collection else None
    scope_card=collection/'scope_card.json' if collection else None
    space_records=collection/'candidate_pool'/'space_records.csv' if collection else None
    merged=collection/'candidate_pool'/'merged_candidates.csv' if collection else None
    actions=[]
    if collection and status=='screening_incomplete' and merged and merged.is_file():
        actions.append('continue_screening')
    if (collection and status=='screening_scope_review_required' and counts.get('pending_record_count')==0
            and space_records and space_records.is_file() and scope_card and scope_card.is_file()):
        actions.append('accept_over_limit')
    if collection and status=='taxonomy_review_required' and build_report and build_report.is_file():
        actions=['retry_review_tree','resume_taxonomy']
    if collection and status in {'taxonomy_paused','taxonomy_classification_unavailable','taxonomy_audit_unavailable','taxonomy_reconciliation_unavailable','taxonomy_reconciliation_output_invalid'}:
        actions=['resume_taxonomy']
    if (collection and status=='space_built' and run['status'] in {'failed','interrupted'}
            and not (run_dir(run)/'output'/'space_snapshot').exists()
            and all((collection/'space'/name).is_file() for name in (
                'problem_taxonomy.json','solution_taxonomy.json','contribution_edges.json'))):
        actions=['finalize_space']
    messages={
        'screening_incomplete':'Round completed; candidates remain pending',
        'screening_insufficient':'All candidates screened; insufficient references',
        'screening_scope_review_required':'Eligible count reached suggested maximum; awaiting scope review',
        'taxonomy_review_required':'Taxonomy review needed',
        'taxonomy_paused':'Taxonomy construction paused; checkpoint available',
        'taxonomy_classification_unavailable':'Taxonomy model unavailable; resume after recovery',
        'taxonomy_audit_unavailable':'Taxonomy audit unavailable; resume after recovery',
        'taxonomy_reconciliation_unavailable':'Taxonomy repair unavailable; resume after recovery',
        'taxonomy_reconciliation_output_invalid':'Invalid taxonomy repair output; correct before resuming',
        'space_built':'Landscape constructed',
    }
    return {
        'available':bool(actions),'actions':[{'id':a,'label':RESUME_LABELS[a]} for a in actions],
        'status':status,'message':messages.get(status,''),'counts':counts,
        'collection_dir':str(collection) if collection else None,
        'scope_card':str(scope_card.relative_to(collection)) if collection and scope_card and scope_card.is_file() else None,
        'build_report':str(build_report.relative_to(collection)) if collection and build_report and build_report.is_file() else None,
        'screening_report':str((collection/'reports'/'screening_report.json').relative_to(collection)) if collection and (collection/'reports'/'screening_report.json').is_file() else None,
        'eligible_records':str((collection/'candidate_pool'/'eligible_records.csv').relative_to(collection)) if collection and (collection/'candidate_pool'/'eligible_records.csv').is_file() else None,
    }


def statistics(run):
    """Stage-separated counts with explicit unknowns for historical archives.

    Retrieval counts distinguish raw backend entries, source-level filtering,
    local term filtering and unique merged papers.  Screening and build counts
    are read from their own persisted stages; absent fields stay ``None`` so the
    UI can render Not recorded instead of fabricating zero or reusing another count.
    """
    collection,manifest=_construction_state(run)
    if not manifest:
        return {'retrieval':{}, 'screening':{}, 'build':{}, 'recorded':False}
    diagnostics=manifest.get('retrieval_diagnostics') or []
    has_returned=all('returned_records' in item for item in diagnostics) if diagnostics else False
    has_source_filtered=all('source_filtered_records' in item for item in diagnostics) if diagnostics else False
    retrieval={
        'returned_records':_known(manifest,'automatic_returned_record_count') if manifest.get('automatic_returned_record_count') is not None else (sum(int(i.get('returned_records') or 0) for i in diagnostics) if has_returned else None),
        'source_filtered_records':_known(manifest,'automatic_source_filtered_record_count') if manifest.get('automatic_source_filtered_record_count') is not None else (sum(int(i.get('source_filtered_records') or 0) for i in diagnostics) if has_source_filtered else None),
        'local_retained_records':_known(manifest,'automatic_local_retained_record_count') if manifest.get('automatic_local_retained_record_count') is not None else _known(manifest,'automatic_raw_record_count'),
        'unique_candidates':_known(manifest,'automatic_candidate_count'),
        'merged_candidates':_known(manifest,'merged_candidate_count'),
        'diagnostics':diagnostics,
    }
    screening={key:_known(manifest,key) for key in (
        'screened_this_round_count','screened_cumulative_count','pending_record_count',
        'eligible_record_count','selected_for_build_count','needs_evidence_count','out_of_scope_count',
    )}
    reports=manifest.get('screening_report') or {}
    screening['eligible_pass_rate']=(reports.get('counts') or {}).get('eligible_pass_rate')
    build=manifest.get('build_funnel') or {}
    build_counts={key:build.get(key) if isinstance(build.get(key),(int,float)) else None for key in (
        'selected_for_build_count','downloaded_pdf_count','parsed_paper_count',
        'extracted_paper_count','admitted_paper_count','final_space_paper_count',
    )}
    if not build:
        # Legacy manifests exposed some pre-build counters separately; final
        # space count remains unknown rather than being filled with eligibility.
        for key in ('downloaded_pdf_count','parsed_paper_count','extracted_paper_count','admitted_paper_count'):
            build_counts[key]=_known(manifest,key)
        build_counts['final_space_paper_count']=_known(manifest,'final_space_paper_count')
        build_counts['selected_for_build_count']=_known(manifest,'selected_for_build_count')
    build_counts['started']=bool(
        manifest.get('space_started_at') or manifest.get('build_funnel')
        or manifest.get('downloaded_pdf_count') is not None
    )
    build_report=(collection/'reports'/'taxonomy_build_report.json') if collection else None
    return {'retrieval':retrieval,'screening':screening,'build':build_counts,
            'status':manifest.get('status'),'recorded':True,
            'build_report':'reports/taxonomy_build_report.json' if build_report and build_report.is_file() else None}


def resume(rid,action):
    """Queue one explicit resume action on the original run and build directory."""
    run=get(rid)
    if action not in RESUME_LABELS: raise ValueError('Unsupported continuation action')
    state=resume_state(run)
    allowed={item['id'] for item in state['actions']}
    if action not in allowed:
        raise ValueError('Underlying status does not support this action: '+(state.get('message') or state.get('status') or 'Not recorded'))
    if action=='accept_over_limit' and state['counts'].get('pending_record_count'):
        raise ValueError('Pending candidates remain; continue screening first')
    directory=run_dir(run)
    previous=run['status']
    stage=RESUME_LABELS[action]
    resolved=model_config.resolve(run['module'],json.loads(run['config'])['settings'],include_secret=False)
    with s.connect() as db:
        current=db.execute('SELECT status FROM module_runs WHERE id=?',(rid,)).fetchone()
        if current and current['status'] in {'queued','running'}:
            return get(rid)
        updated=db.execute(
            "UPDATE module_runs SET status='queued',stage=?,error='',error_category='',error_advice='',worker_pid=NULL,worker_birth=NULL,child_pid=NULL,child_birth=NULL,queue_models=?,updated=? WHERE id=? AND status NOT IN ('queued','running')",
            (stage+': waiting for model queue',json.dumps(queue_models(resolved)),s.now(),rid)).rowcount
    if not updated: return get(rid)
    control=directory/'control'; control.mkdir(parents=True,exist_ok=True)
    save_json(control/'resume.json',{'action':action,'requested_at':s.now(),'previous_status':previous,'collection_dir':state.get('collection_dir')})
    event(rid,f'Construction continuation requested: {stage}; reusing original directory and saved judgments')
    _launch(rid,directory)
    return get(rid)

def environment(extra=None):
    env=os.environ.copy(); env['PYTHONPATH']=os.pathsep.join(str(s.ROOT/name) for name in ('integration','fidelity/src','validity/src','novelty/src'))+os.pathsep+env.get('PYTHONPATH','')
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8',RESEARCH_EVA_DATA=str(s.DATA))
    # Do not allow dotenv discovery to load an uploaded .env file.
    env['PYTHON_DOTENV_DISABLED']='1'
    if extra:
        env.update({k:str(v) for k,v in extra.items() if v is not None and str(v)!=''})
    return env

def reconcile():
    with s.connect() as db: active=[dict(r) for r in db.execute("SELECT * FROM module_runs WHERE status IN ('queued','running')")]
    for r in active:
        if s.process_alive(r['worker_pid'],r['worker_birth']): continue
        if r['status']=='queued' and not r['worker_pid'] and (datetime.now(timezone.utc)-datetime.fromisoformat(r['updated'])).total_seconds()<15: continue
        if s.process_alive(r['child_pid'],r['child_birth']):
            try:
                p=psutil.Process(r['child_pid'])
                for c in p.children(recursive=True): c.kill()
                p.kill()
            except psutil.Error: pass
        phase_updates={key:'interrupted' for key in ('build_status','evaluation_status') if r[key]=='running'}
        update(r['id'],status='interrupted',error='Run supervisor interrupted; artifacts retained. Create a new run to retry',**phase_updates)
        event(r['id'],'Interruption detected; orphaned assessment processes cleaned up')

_snapshot_cache={}


def _archived_json(path):
    """Read a worker-archived JSON file if present; None otherwise."""
    if not path.is_file(): return None
    try: value=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,json.JSONDecodeError): return None
    return value if isinstance(value,dict) else None


def model_snapshot(run):
    """Non-sensitive record of the model facts this run used."""
    path=run_dir(run)/'model_snapshot.json'
    try:
        stamp=path.stat().st_mtime_ns
    except OSError:
        return {'recorded':False,'note':'Not recorded','detail':'This run predates model snapshots, or its snapshot is unreadable.'}
    cached=_snapshot_cache.get(str(path))
    if cached and cached[0]==stamp: return cached[1]
    try:
        value=json.loads(path.read_text(encoding='utf-8'))
        if isinstance(value,dict) and value.get('recorded') is not False:
            _snapshot_cache[str(path)]=(stamp,value)
            return value
    except (OSError,json.JSONDecodeError):
        pass
    return {'recorded':False,'note':'Not recorded','detail':'This run predates model snapshots, or its snapshot is unreadable.'}


def describe(run):
    directory=run_dir(run); record={k:v for k,v in run.items() if k not in {'config','worker_pid','worker_birth','child_pid','child_birth'}}
    record['inputs']=json.loads(run['config']); record['artifacts']=[]
    settings=record['inputs'].get('settings',{}) if isinstance(record['inputs'],dict) else {}
    record['model_snapshot']=model_snapshot(run)
    record['model_selection']=model_config.describe_selection(run['module'],settings)
    if run['module']=='novelty':
        # Frozen literature settings and preflight results belong to this run; display archived values, not current globals.
        record['literature_snapshot']=_archived_json(directory/'literature_snapshot.json')
        record['literature_preflight']=_archived_json(directory/'literature_preflight.json')
    if run['module']=='novelty':
        record['statistics']=statistics(run)
        record['resume']=resume_state(run)
        evaluated=settings.get('input','paper')
        fallback={
            'idea_source':settings.get('idea_source','manual') if settings.get('mode')=='build' else '',
            'construction':{'idea_source':settings.get('idea_source','manual'),'idea':settings.get('idea',{}),'domain':settings.get('domain',''),'seed_paper':None} if settings.get('mode')=='build' else None,
            'evaluation':{'input':evaluated,
                          'paper':record['inputs'].get('inputs',{}).get('paper','') if evaluated=='paper' else '',
                          'idea':settings.get('idea',{}) if evaluated=='idea' else {},
                          'reused_seed_extraction':False},
            'reuse_run_id':settings.get('reuse_run_id',''),
            'space_path':settings.get('space_path',''),
        }
        # The worker's archived space_sources.json records the actual seed idea,
        # paper source, and reuse information; prefer it over saved configuration when available.
        archived={}
        path=directory/'space_sources.json'
        if path.is_file():
            try:
                value=json.loads(path.read_text(encoding='utf-8'))
                if isinstance(value,dict): archived=value
            except (OSError,json.JSONDecodeError): archived={}
        record['space_sources']={**fallback,**archived} if archived else fallback
    p=directory/'result.json' if run.get('legacy') else directory/'projection.json'
    record['report_available']=p.is_file()
    record['result']=json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
    index=directory/'artifacts.json'
    if index.exists(): record['artifacts']=list(json.loads(index.read_text(encoding='utf-8')))
    elif run.get('legacy') and (directory/'output'/'result_manifest.json').exists():
        _,paths=s.committed(directory/'output'); record['artifacts']=['output/'+p.relative_to(directory/'output').as_posix() for p in paths.values()]
    with s.connect() as db: record['events']=[dict(r) for r in db.execute('SELECT text,time FROM run_events WHERE run_id=? ORDER BY seq DESC LIMIT 15',(run['id'],))]
    if run.get('legacy') and not record['events']:
        with s.connect() as db: record['events']=[dict(x) for x in db.execute('SELECT text,time FROM events WHERE task_id=? ORDER BY seq DESC LIMIT 15',(run['task_id'],))]
    return record

def aggregate(statuses):
    if any(st in {'running','queued'} for st in statuses): return 'running'
    if not statuses: return 'draft'
    if any(st in {'draft','blocked'} for st in statuses):
        return 'partially_ready' if any(st in TERMINAL for st in statuses) else 'draft'
    if all(st in {'completed','planned'} for st in statuses): return 'completed'
    if any(st in {'completed','completed_with_issues','planned'} for st in statuses): return 'completed_with_issues'
    if any(st in PAUSED for st in statuses): return 'partial'
    if any(st in {'failed','interrupted'} for st in statuses): return 'failed'
    return 'draft'

def report_status(records,cfg,ready):
    selected=[m for m,v in cfg.items() if v['enabled']]
    modules=[]
    for name in selected:
        runs=[x for x in records if x['module']==name]
        last=runs[0] if runs else None
        ended=bool(last and last['status'] in TERMINAL)
        success=bool(last and last['status'] in {'completed','completed_with_issues','planned'})
        available=bool(last and (run_dir(last)/('result.json' if last.get('legacy') else 'projection.json')).is_file())
        modules.append({'module':name,'run_id':last['id'] if last else None,
                        'status':last['status'] if last else ('blocked' if ready['modules'][name]['material_errors'] or ready['modules'][name]['runtime_errors'] or ready['modules'][name]['environment_errors'] else 'draft'),
                        'ended':ended,'success':success,'report_available':available})
    all_ended=bool(modules) and all(x['ended'] for x in modules)
    any_available=any(x['report_available'] for x in modules)
    if all_ended:
        if all(x['success'] for x in modules): status='completed'
        elif any(x['success'] for x in modules): status='completed_with_issues'
        elif any(x['status'] in PAUSED for x in modules): status='partial'
        else: status='failed'
    elif any_available: status='partial'
    else: status='draft'
    return {'available':any_available,'partial':status=='partial','complete':all_ended,'status':status,
            'summary':'Partial results available' if status=='partial' else 'All selected modules finished' if all_ended else 'Waiting for module run',
            'modules':modules}

def view(tid):
    task=s.get_task(tid); cfg=config(tid); records=[describe(r) for r in list_runs(tid)]
    ready=readiness(tid,cfg); modules=[]; insights={}; latest={}
    for i,(name,label) in enumerate(MODULES.items(),1):
        runs=[r for r in records if r['module']==name]; last=runs[0] if runs else None; latest[name]=last
        selected=cfg[name]['enabled']; check=ready['modules'][name]
        state=last['status'] if last else 'blocked' if selected and (check['material_errors'] or check['runtime_errors'] or check['environment_errors']) else 'draft' if selected else 'skipped'
        modules.append({'id':name,'number':f'{i+1:02}','name':label,'status':state,'detail':last['stage'] if last else '；'.join(check['material_errors']+check['runtime_errors']+check['environment_errors']) if selected else 'Not run','run_id':last['id'] if last else None,'selected':selected,'model':model_config.describe_selection(name,cfg[name])})
        if last and last['result']: insights[name]=last['result']
    report=report_status(list_runs(tid),cfg,ready)
    selected=[m['status'] for m in modules if m['selected'] or m['status'] in {'queued','running'}]; status=aggregate(selected)
    active=next((m for m in modules if m['status'] in {'running','queued'}),None)
    current=active or next((m for m in modules if m['selected']),modules[0]); done=sum(st in COMPLETE for st in selected)
    events=sorted([{'text':e['text'],'time':e['time'],'stage':r['module'],'tab':''} for r in records for e in r['events']],key=lambda e:e['time'],reverse=True)[:25]
    report_module_status=report['status'] if report['available'] or report['complete'] else 'draft'
    return {'id':tid,'name':task['name'],'createdAt':task['created'],'updatedAt':max([task['updated']]+[r['updated'] for r in records]),'status':status,
            'config':cfg,'inputs':json.loads(task['inputs']),'readiness':ready,'runs':records,'latest':{m:r['id'] if r else None for m,r in latest.items()},
            'model_selections':{name:model_config.describe_selection(name,cfg[name]) for name in MODULES},
            'currentStage':current['id'],'currentTab':{'fidelity':'Capability Block judgments','effectiveness':'Validation requirements','novelty':'Research Landscape'}[current['id']],
            'stageName':current['detail'],'progress':100 if selected and done==len(selected) else 0,'progressIndeterminate':bool(active),'completedModules':done,'selectedModules':len(selected),
            'modules':[{'id':'intake','number':'01','name':'Materials and modules','status':'completed','detail':'Inputs and options saved'},*modules,{'id':'report','number':'05','name':'Three-dimensional report','status':report_module_status,'detail':report['summary']}],
            'events':events,'error':'','snapshot':{'insights':insights},'report_urls':{'markdown':f'/api/evaluations/{tid}/unified-report','json':f'/api/evaluations/{tid}/unified-report?format=json','bundle':f'/api/evaluations/{tid}/report-bundle'},
            'report':{'status':report['status'],'available':report['available'],'partial':report['partial'],'complete':report['complete'],'summary':report['summary'],'dimensions':report['modules']}}

def light_view(tid):
    """Progress payload only: no projection/report/paper/tree contents are read."""
    task=s.get_task(tid)
    if not config(tid):
        directory=s.task_dir(tid); status=task['status']
        terminal=status in {'completed','completed_with_issues','failed','interrupted'}
        report_available=(directory/'result.json').is_file()
        modules=[{'id':'intake','number':'01','name':'Materials and modules','status':'completed','detail':'Inputs and options saved'},
                 {'id':'fidelity','number':'02','name':MODULES['fidelity'],'status':status if status in {'queued','running'} else 'completed' if status in {'completed','completed_with_issues'} else status,'detail':task['stage'],'selected':True},
                 {'id':'report','number':'05','name':'Three-dimensional report','status':'completed' if report_available else 'draft','detail':'Partial results available' if report_available else 'Waiting for module run'}]
        return {'id':tid,'name':task['name'],'createdAt':task['created'],'updatedAt':task['updated'],'status':status,
                'progress':100 if status in {'completed','completed_with_issues'} else 0,'progressIndeterminate':status in {'queued','running'},
                'stageName':task['stage'],'stageNameRaw':task['stage'],'currentStage':'fidelity' if status!='draft' else 'intake','currentTab':'Capability Block judgments' if status!='draft' else 'Material inventory',
                'modules':modules,'events':[],'error':task['error'],
                'latest':{'fidelity':None},
                'runs':[],'report':{'status':'completed' if report_available else 'draft','available':report_available,'partial':False,'complete':report_available,'summary':'Fidelity report available' if report_available else 'Waiting for module run','dimensions':[]}}
    cfg=config(tid); ready=readiness(tid,cfg); raw=list_runs(tid); latest={}
    for name in MODULES: latest[name]=next((x for x in raw if x['module']==name),None)
    modules=[]
    for i,(name,label) in enumerate(MODULES.items(),2):
        last=latest[name]; check=ready['modules'][name]; selected=cfg[name]['enabled']
        state=last['status'] if last else 'blocked' if selected and (check['material_errors'] or check['runtime_errors'] or check['environment_errors']) else 'draft' if selected else 'skipped'
        modules.append({'id':name,'number':f'{i:02}','name':label,'status':state,'detail':last['stage'] if last else '；'.join(check['material_errors']+check['runtime_errors']+check['environment_errors']) if selected else 'Not run','run_id':last['id'] if last else None,'selected':selected})
    report=report_status(raw,cfg,ready)
    selected=[m['status'] for m in modules if m['selected'] or m['status'] in {'queued','running'}]; status=aggregate(selected)
    active=next((m for m in modules if m['status'] in {'running','queued'}),None)
    current=active or next((m for m in modules if m['selected']),modules[0]); done=sum(st in COMPLETE for st in selected)
    with s.connect() as db:
        events=[{'text':e['text'],'time':e['time'],'stage':e['module'],'tab':''} for e in db.execute(
            'SELECT e.text,e.time,r.module FROM run_events e JOIN module_runs r ON r.id=e.run_id WHERE r.task_id=? ORDER BY e.seq DESC LIMIT 25',(tid,))]
    run_rows=[{'id':x['id'],'module':x['module'],'mode':x['mode'],'status':x['status'],'stage':x['stage'],'created':x['created'],'updated':x['updated'],
               'build_status':x['build_status'],'evaluation_status':x['evaluation_status'],
               'model_snapshot':model_snapshot(x),
               'report_available':(run_dir(x)/('result.json' if x.get('legacy') else 'projection.json')).is_file()} for x in raw]
    return {'id':tid,'name':task['name'],'createdAt':task['created'],'updatedAt':max([task['updated']]+[x['updated'] for x in raw]),'status':status,
            'config':cfg,'progress':100 if selected and done==len(selected) else 0,'progressIndeterminate':bool(active),
            'currentStage':current['id'],'currentTab':{'fidelity':'Capability Block judgments','effectiveness':'Validation requirements','novelty':'Research Landscape'}[current['id']],
            'stageName':current['detail'],'completedModules':done,'selectedModules':len(selected),
            'modules':[{'id':'intake','number':'01','name':'Materials and modules','status':'completed','detail':'Inputs and options saved'},*modules,{'id':'report','number':'05','name':'Three-dimensional report','status':report['status'] if report['available'] or report['complete'] else 'draft','detail':report['summary']}],
            'latest':{m:(x['id'] if x else None) for m,x in latest.items()},'runs':run_rows,'events':events,'error':'',
            'report':{'status':report['status'],'available':report['available'],'partial':report['partial'],'complete':report['complete'],'summary':report['summary'],'dimensions':report['modules']}}
