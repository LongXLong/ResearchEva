"""Read authoritative artifacts without introducing integration-side judgements."""
from __future__ import annotations
import json, hashlib
from pathlib import Path
from . import storage as s

def read(path,default=None):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default

def effectiveness(output,mode,strict=True):
    if mode=='paper':
        result=read(output/'result.json',{})
        if strict and (result.get('ok') is not True or result.get('status')!='completed'): raise ValueError('Paper effectiveness assessment incomplete: '+str(result.get('error',result)))
        plan=read(output/'plan.json',{}); author=read(output/'author_experiments.json',{}); assessment=read(output/'assessment.json',{})
        if strict:
            for name in ('report.md','plan.json','author_experiments.json','assessment.json','paper_source.json'):
                if not (output/name).is_file(): raise ValueError('Missing effectiveness artifact: '+name)
            if not isinstance(assessment.get('assessments'),list) or not assessment['assessments']: raise ValueError('Missing requirement-level effectiveness judgments')
        structured=plan.get('structured_plan',{})
        experiments=[]
        if structured:
            from effectiveness_eva.plan_alignment import generated_experiments
            experiments=generated_experiments(structured)
        return {'mode':mode,'publication':result,'conclusion':assessment.get('conclusion'),'plan':plan,'requirements':experiments,
                'author_experiments':author.get('experiments',[]),'assessments':assessment.get('assessments',[]),'paper_source':read(output/'paper_source.json',{}),
                'report_path':'output/report.md'}
    plan=read(output/'to_plan'/'evaluation_plan.json',{}); wm=read(output/'wm_state.json',{}).get('collections',{})
    health=read(output/'health_report.json',{}); checkpoints=read(output/'wm_checkpoint.json',{})
    if strict and (not plan.get('structured_plan') or not (output/'to_plan'/'evaluation_plan.md').is_file()): raise ValueError('Missing structured evaluation plan or plan document')
    if strict and mode=='execute' and (not health or checkpoints.get('results_extraction',{}).get('status')!='completed'): raise ValueError('Script workflow has not completed result extraction')
    executions=list(wm.get('run_records',{}).values()); raw_results=list(wm.get('experiment_results',{}).values())
    # Preserve raw extraction records; show measurements only if the module validated them AND execution exists.
    measured=[r for r in raw_results if r.get('validated') is True and r.get('status') in {'final','partial'}] if executions and mode=='execute' else []
    return {'mode':mode,'plan':plan,'planned_experiments':plan.get('structured_plan',{}),'script_plans':list(wm.get('script_plans',{}).values()),
            'execution_records':executions,'extracted_records':raw_results,'measured_results':measured,'health':health,'checkpoints':checkpoints,
            'conclusion':'Plan generated' if mode=='plan' else 'Execution artifacts available' if executions else 'No execution artifacts yet',
            'report_path':'output/health_report.md' if (output/'health_report.md').exists() else 'output/to_plan/evaluation_plan.md'}

def space_snapshot(space):
    return {'problems':read(space/'problem_taxonomy.json',{}).get('nodes',[]),'solutions':read(space/'solution_taxonomy.json',{}).get('nodes',[]),'edges':read(space/'contribution_edges.json',{}).get('edges',[])}

def owned(root,value):
    p=Path(value)
    if p.is_absolute():
        try: value=p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError: raise ValueError('Artifact reference escapes this output directory')
    return s.inside(root,value)

def novelty(output,strict=True):
    snapshot=output/'space_snapshot'; evaluation=output/'evaluation'
    result={'space':space_snapshot(snapshot),'space_identity':read(output/'space_identity.json',{}),'cases':[]}
    summary=read(evaluation/'summary.json',{})
    if strict and (summary.get('interrupted') or not summary.get('cases')): raise ValueError('No completed novelty assessment case published')
    for case in summary.get('cases',[]):
        if case.get('error'):
            if strict: raise ValueError('Novelty assessment failed: '+case['error'])
            result['cases'].append({'summary':case}); continue
        if strict and not all(case.get(k) for k in ('result_file','report_json','report_markdown')): raise ValueError('Missing novelty result or report paths')
        data=read(owned(evaluation,case['result_file']),{})
        report=read(owned(evaluation,case['report_json']),{})
        if strict and (not data.get('decision') or not report or not owned(evaluation,case['report_markdown']).is_file()): raise ValueError('Missing novelty decision or original report')
        result['cases'].append({'summary':case,'evaluation':data,'report':report,'report_path':owned(evaluation,case['report_markdown']).relative_to(output.parent).as_posix()})
    return result

def index_artifacts(directory):
    index={}
    for p in (directory/'output').rglob('*'):
        if not p.is_file() or any(part in {'.llm-cache','.checkpoints','llm_cache','workspace'} for part in p.relative_to(directory).parts): continue
        if p.suffix.lower() not in {'.json','.md','.txt','.csv','.tsv','.svg','.py','.log','.jsonl'}: continue
        index[p.relative_to(directory).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return index
