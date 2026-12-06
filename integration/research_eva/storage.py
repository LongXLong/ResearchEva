from __future__ import annotations
import hashlib, json, os, sqlite3, zipfile, stat, re
from pathlib import Path, PureWindowsPath
from datetime import datetime, timezone
from uuid import uuid4
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[2]
# Resolve relative RESEARCH_EVA_DATA paths against the repository root, not the launch directory,
# so manual startup from any directory uses the same data location.
_data_env = os.environ.get('RESEARCH_EVA_DATA', '').strip()
DATA = Path(_data_env) if _data_env else ROOT / 'integration' / 'data'
if not DATA.is_absolute():
    DATA = ROOT / DATA
DATA = DATA.resolve()
CODE_SUFFIXES = {'.py','.js','.ts','.tsx','.jsx','.java','.cpp','.c','.h','.cs','.rs','.go','.rb','.sh','.m','.r','.jl','.ipynb'}
PROPOSAL_SUFFIXES = {'.md','.txt','.json'}
PROJECT_MARKERS = {'pyproject.toml','package.json','setup.py','setup.cfg','Cargo.toml','go.mod','pom.xml','build.gradle','build.gradle.kts','Gemfile','composer.json','CMakeLists.txt'}

def now(): return datetime.now(timezone.utc).isoformat()
@contextmanager
def connect():
    DATA.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATA / 'tasks.sqlite3', timeout=30)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()

def init():
    with connect() as db:
        db.executescript('''PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS packages (id TEXT PRIMARY KEY, created TEXT);
        CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, name TEXT, status TEXT, created TEXT, updated TEXT,
          inputs TEXT, stage TEXT, error TEXT DEFAULT '', worker_pid INTEGER, worker_birth REAL, child_pid INTEGER, child_birth REAL, exit_code INTEGER);
        CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, text TEXT, time TEXT);''')
    from . import credentials
    credentials.init()
    from . import runs
    runs.init()

def task_dir(tid): return DATA / 'tasks' / tid

def get_task(tid):
    with connect() as db: row = db.execute('SELECT * FROM tasks WHERE id=?', (tid,)).fetchone()
    if row is None: raise ValueError('Task not found')
    return dict(row)

def update(tid, **values):
    values['updated'] = now()
    with connect() as db:
        db.execute('UPDATE tasks SET '+','.join(k+'=?' for k in values)+' WHERE id=?', (*values.values(),tid))

def event(tid, text):
    with connect() as db: db.execute('INSERT INTO events(task_id,text,time) VALUES(?,?,?)',(tid,str(text)[:4000],now()))

def inside(root, relative):
    raw = str(relative)
    win = PureWindowsPath(raw)
    if not raw or win.drive or win.root or ':' in raw or any(p in {'..'} for p in win.parts):
        raise ValueError('Input path must be relative to the materials directory')
    path = (root / raw.replace('\\','/')).resolve()
    if path != root.resolve() and root.resolve() not in path.parents: raise ValueError('Path escapes the materials directory')
    return path

def extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        if len(entries)>20000 or sum(i.file_size for i in entries)>1024**3: raise ValueError('Extraction limits: 20000 entries and 1 GiB')
        for item in entries:
            target = inside(destination,item.filename)
            mode = item.external_attr >> 16
            if stat.S_ISLNK(mode): raise ValueError('Archive symbolic links are not accepted')
            if any(p.endswith((' ','.')) or p.split('.')[0].upper() in {'CON','PRN','AUX','NUL',*[f'COM{i}' for i in range(1,10)],*[f'LPT{i}' for i in range(1,10)]} for p in PureWindowsPath(item.filename).parts):
                raise ValueError('Archive contains an invalid Windows path')
            if item.is_dir(): target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(item) as src, target.open('xb') as dst:
                    import shutil
                    shutil.copyfileobj(src,dst)

def detect_code_roots(root, files):
    """Infer repository boundaries from project markers and source distribution.

    A ``repo/pyproject.toml`` with ``repo/src/pkg/main.py`` resolves to
    ``repo``.  Several marker directories mean the boundary is ambiguous: all
    candidates are returned and the caller must not auto-select one.
    """
    root = Path(root)
    relative = [p.relative_to(root) for p in files]
    code_parents = sorted({p.parent for p in relative if p.suffix.lower() in CODE_SUFFIXES and p.parent != Path('.')})
    markers = {}
    for p in relative:
        if p.name in PROJECT_MARKERS:
            markers.setdefault(p.parent.as_posix(), []).append(p.name)
    candidates = []
    if markers:
        for path, names in markers.items():
            base = root / path
            if any(p == Path(path) or Path(path) in p.parents for p in code_parents):
                candidates.append({'path': path, 'markers': sorted(names), 'reason': 'Project-root marker'})
        # Keep independent nested markers; do not guess between them.
    if not candidates:
        direct = sorted({p.parent.as_posix() for p in relative if p.suffix.lower() in CODE_SUFFIXES})
        candidates = [{'path': path, 'markers': [], 'reason': 'Source overview'} for path in direct]
    # Root-level source is a real candidate when the package has files at the top.
    if any(p.suffix.lower() in CODE_SUFFIXES and p.parent == Path('.') for p in relative):
        if not any(c['path'] == '.' for c in candidates):
            candidates.append({'path': '.', 'markers': [], 'reason': 'Source files at package root'})
    return sorted(candidates, key=lambda c: c['path'])

def inspect(root):
    files = sorted(p for p in root.rglob('*') if p.is_file())
    docs = [p.relative_to(root).as_posix() for p in files if p.suffix.lower() == '.pdf']
    code_candidates = detect_code_roots(root, files)
    roots = [c['path'] for c in code_candidates]
    proposals = [p.relative_to(root).as_posix() for p in files
                 if p.suffix.lower() in PROPOSAL_SUFFIXES
                 and p.name not in {'problem_taxonomy.json','solution_taxonomy.json','contribution_edges.json'}]
    spaces = sorted({p.parent.relative_to(root).as_posix() for p in files if p.name=='problem_taxonomy.json' and (p.parent/'solution_taxonomy.json').is_file() and (p.parent/'contribution_edges.json').is_file()})
    chosen={}
    if len(docs)==1: chosen['paper']=docs[0]
    if len(proposals)==1: chosen['proposal']=proposals[0]
    # Auto-select only when project-marker/source resolution found one boundary.
    if len(code_candidates)==1: chosen['code_root']=code_candidates[0]['path']
    checks=[
        {'label':'Paper PDF','ready':bool(docs),'hint':'Upload at least one PDF'},
        {'label':'Source directory','ready':bool(roots),'hint':'Upload scannable source code'},
        {'label':'Research proposal','ready':bool(proposals),'hint':'Upload a .md, .txt, or .json proposal'},
        {'label':'Frozen Research Landscape','ready':bool(spaces),'hint':'To reuse a landscape, upload its two taxonomies and contribution edges'},
    ]
    return {'recognized_inputs':[{'id':k,'path':v} for k,v in chosen.items()],
            'input_candidates':{'documents':docs,'proposals':proposals,'code_roots':roots,'code_root_candidates':code_candidates,'spaces':spaces},
            'readiness':{'ready':bool(docs or roots or proposals or spaces),'checks':checks,'scope':'materials_only',
                         'summary':'Material candidates identified; requirements depend jointly on selected modules, modes, and inputs.'}}

def validate_inputs(materials, inputs):
    paper=inside(materials,inputs.get('paper',''))
    code=inside(materials,inputs.get('code_root',''))
    if not paper.is_file() or paper.suffix.lower()!='.pdf': raise ValueError('Selected paper must be a PDF inside the materials directory')
    if not code.is_dir() or not any(p.is_file() and p.suffix.lower() in CODE_SUFFIXES for p in code.rglob('*')): raise ValueError('The selected source directory has no scannable files')
    return paper,code

def committed(output):
    manifest=json.loads((output/'result_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema_version')!=1: raise ValueError('Unsupported result publication version')
    paths={}
    for name, record in manifest['files'].items():
        target=inside(output,record['path'])
        if hashlib.sha256(target.read_bytes()).hexdigest()!=record['sha256']: raise ValueError('Result artifact integrity check failed: '+name)
        paths[name]=target
    for name in ['system_fidelity.json','system_fidelity.md']:
        if name not in paths: raise ValueError('Missing required published artifact: '+name)
    raw=json.loads(paths['system_fidelity.json'].read_text(encoding='utf-8'))
    if not isinstance(raw.get('run_metadata',{}).get('fidelity_scoring',{}).get('blocks'),list): raise ValueError('Missing final module V5 scoring')
    return raw,paths

def projection(raw):
    # This is the module report's location resolver. It only reads saved citations, never rescores.
    from fidelity_eva.system_ir import system_result_from_dict
    from fidelity_eva.system_report_v5 import SavedLocations
    result=system_result_from_dict(raw)
    resolver=SavedLocations(result)
    mappings={m.block_id:m for m in result.block_mappings}
    blocks=[]
    for score in raw['run_metadata']['fidelity_scoring']['blocks']:
        bid=score['block_id']; mapping=mappings.get(bid)
        judgments=mapping.commitment_judgments if mapping else []
        locations=list(dict.fromkeys(loc for j in judgments for loc in resolver.for_judgment(bid,j)))
        blocks.append({**score, 'status':mapping.status if mapping else 'not_reviewed','locations':locations,
                       'commitment_judgments':[j for m in raw.get('block_mappings',[]) if m['block_id']==bid for j in m.get('commitment_judgments',[])]})
    return {'blocks':blocks,'input':raw.get('paper_system',{}).get('paper_locator',''),
            'policy_version':raw['run_metadata']['fidelity_scoring'].get('policy_version'),
            'execution':raw.get('run_metadata',{}).get('execution_summary',{}),
            'summary':raw.get('run_metadata',{}).get('major_capability_summary',{})}

def process_alive(pid,birth):
    import psutil
    try: return bool(pid and birth and abs(psutil.Process(pid).create_time()-birth)<.01 and psutil.Process(pid).is_running())
    except psutil.Error: return False

def reconcile():
    import psutil
    with connect() as db: rows=db.execute("SELECT * FROM tasks WHERE status IN ('queued','running')").fetchall()
    for row in rows:
        if row['config']: continue
        if process_alive(row['worker_pid'],row['worker_birth']): continue
        if row['status']=='queued' and not row['worker_pid'] and (datetime.now(timezone.utc)-datetime.fromisoformat(row['updated'])).total_seconds()<15: continue
        if process_alive(row['child_pid'],row['child_birth']):
            try: psutil.Process(row['child_pid']).kill()
            except psutil.Error: pass
        update(row['id'],status='interrupted',error='Execution supervisor interrupted; materials, stage logs, and existing artifacts retained.')
        event(row['id'],'Execution interrupted: background supervisor exited')

    from . import runs
    runs.reconcile()
