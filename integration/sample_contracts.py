"""Sample artifacts are explicit contract fixtures, never a successful real evaluation."""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
from uuid import uuid4
from research_eva import storage as s, runs as r, adapters as a
from test_integration import archive, pdf

SAMPLE='SAMPLE CONTRACT ONLY - NOT A REAL EVALUATION'

def sample_pdf():
    import pymupdf
    document=pymupdf.open()
    for heading in ['Introduction and Method','Experiments and Results']:
        page=document.new_page()
        text=heading+'\n\n'+('This is a synthetic integration test paper. The proposed program adds numbers. We compare its output with a reference addition function. This text is not real research evidence.\n\n'*12)
        assert page.insert_textbox(pymupdf.Rect(50,50,545,790),text,fontsize=10)>=0
    return document.tobytes()

def sample_space(root):
    from novelty_eva.storage.taxonomy_repository import TaxonomySpaceRepository
    from novelty_eva.schemas.taxonomy import TaxonomyNode,TaxonomyTreeDocument,ContributionEdge,ContributionEdgeDocument
    from novelty_eva.schemas.common import Evidence,EvidenceInstance
    repository=TaxonomySpaceRepository(root); repository.initialize()
    for kind,prefix in [('problem','P'),('solution','S')]:
        nodes=[TaxonomyNode(node_id=prefix+'ROOT',tree=kind,node_kind='category',label='SAMPLE '+kind,definition=SAMPLE),
               TaxonomyNode(node_id=prefix+'LEAF',tree=kind,node_kind='paper_leaf',parent_id=prefix+'ROOT',semantic_rank=1,label='SAMPLE '+kind+' leaf',definition=SAMPLE,paper_id='SAMPLE_PAPER',contribution_id='C001',evidence=[Evidence(paper_id='SAMPLE_PAPER',title='Sample source',quote='Sample source evidence',source_location='sample://paper/section2')])]
        repository.write_tree(TaxonomyTreeDocument(tree=kind,nodes=nodes))
    repository.write_edges(ContributionEdgeDocument(edges=[ContributionEdge(edge_id='EDGE001',paper_id='SAMPLE_PAPER',contribution_id='C001',problem_leaf_id='PLEAF',solution_leaf_id='SLEAF',evidence=[EvidenceInstance(paper_id='SAMPLE_PAPER',contribution_id='C001',quote='Sample source evidence',source_location='sample://paper/section2')])]))
    return root

def sample_archive():
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        root=sample_space(Path(temp)/'space')
        files={'paper.pdf':sample_pdf(),'proposal.md':'# SAMPLE CONTRACT ONLY\nA program adds two numbers.','repo/main.py':'def add(a,b):\n    return a+b\n'}
        files.update({'space/'+p.name:p.read_bytes() for p in root.iterdir() if p.is_file()})
        return archive(files)

def settings_all():
    return {'fidelity':{'enabled':True,'mode':'presence'},'effectiveness':{'enabled':True,'mode':'paper'},'novelty':{'enabled':True,'mode':'reuse','input':'paper','space_path':'space'}}

def write_fidelity(output):
    blocks=[{'block_id':'BLK001','block_name':SAMPLE,'score':.2,'level':'white','review_required':True,'white_fact_gate':{'status':'mixed_uncertainty_pending_review','confirmed':False},'reasons':[SAMPLE],'details':[]}]
    raw={'schema_version':'1.2','run_metadata':{'fidelity_scoring':{'blocks':blocks}},'block_mappings':[{'block_id':'BLK001','status':'not_found','commitment_judgments':[{'commitment_id':'C001','status':'insufficient_evidence','code_references':[{'path':'main.py:1-2'}]}]}]}
    records={}
    for name,data in {'system_fidelity.json':json.dumps(raw).encode(),'system_fidelity.md':('# '+SAMPLE).encode()}.items():
        path=output/'.results'/'sample'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        records[name]={'path':path.relative_to(output).as_posix(),'sha256':hashlib.sha256(data).hexdigest()}
    r.save_json(output/'result_manifest.json',{'schema_version':1,'files':records})
    return s.projection(raw)

def write_effectiveness(output,mode='paper',executed=False):
    plan={'structured_plan':{'main_experiments':[{'experiment_id':'G001','name':'Sample verification requirement','description':SAMPLE}],'auxiliary_experiments':[],'ablation_experiments':[]}}
    if mode=='paper':
        files={'result.json':{'ok':True,'status':'completed','workflow':'paper_assessment'},'plan.json':plan,'author_experiments.json':{'experiments':[{'experiment_id':'A001','name':'Sample author experiment','description':SAMPLE,'evidence':{'claim':[{'paragraph_id':'P001','quote':'Sample source evidence'}]}}]},
               'assessment.json':{'conclusion':'Validation design has gaps','assessments':[{'system_experiment_id':'G001','author_experiment_ids':['A001'],'coverage':'Partially covered','criteria':{'claim':{'aligned':True,'reason':SAMPLE,'reference_evidence':[{'paragraph_id':'P001','quote':'Sample source evidence'}],'generated_evidence':[{'experiment_id':'G001','quote':SAMPLE}]},'procedure':{'aligned':False,'reason':'Sample missing procedure evidence','reference_evidence':[],'generated_evidence':[]}}}]},
               'paper_source.json':{'paragraphs':[{'paragraph_id':'P001','text':'Sample source evidence','page':1}]}}
        for name,data in files.items(): r.save_json(output/name,data)
        (output/'report.md').write_text('# '+SAMPLE,encoding='utf-8')
    else:
        r.save_json(output/'to_plan'/'evaluation_plan.json',plan); (output/'to_plan'/'evaluation_plan.md').write_text('# '+SAMPLE,encoding='utf-8')
        r.save_json(output/'health_report.json',{'executed_runs':1 if executed else 0,'valid_results':1 if executed else 0})
        (output/'health_report.md').write_text('# '+SAMPLE,encoding='utf-8')
        r.save_json(output/'wm_checkpoint.json',{'results_extraction':{'status':'completed'}})
        r.save_json(output/'wm_state.json',{'collections':{'run_records':{'R1':{'run_id':'R1','status':'success','stdout':'sample'}} if executed else {},'experiment_results':{'E1':{'validated':True,'status':'final','metrics':[{'name':'accuracy','value':.7}]}}}})
    return a.effectiveness(output,mode)

def write_novelty(output):
    sample_space(output/'space_snapshot')
    r.save_json(output/'space_identity.json',{'source':'SAMPLE','sha256':'SAMPLE_SHA','files':{}})
    target=output/'evaluation';target.mkdir(exist_ok=True)
    decision={'verdict':'SAMPLE partial overlap','problem_match':{'leaf_id':'PLEAF','status':'partial_overlap','reason':SAMPLE},'solution_match':{'leaf_id':'SLEAF','status':'insufficient_evidence','reason':SAMPLE},'relationship_match':{'edge_id':'EDGE001','status':'undetermined','reason':SAMPLE},'novelty_assessment':{'evidence_completeness':'insufficient','novelty_status':'undetermined'}}
    r.save_json(target/'sample.json',{'decision':decision});r.save_json(target/'report.json',{'sample_only':True,'decision':decision,'sources':['SAMPLE_PAPER']});(target/'report.md').write_text('# '+SAMPLE,encoding='utf-8')
    r.save_json(target/'summary.json',{'interrupted':False,'cases':[{'idea_id':'SAMPLE','result_file':str(target/'sample.json'),'report_json':str(target/'report.json'),'report_markdown':str(target/'report.md')}]})
    return a.novelty(output)

def seed_run(tid,module,mode=None,status=None):
    cfg=r.config(tid)[module];cfg={**cfg,'mode':mode or cfg['mode']};rid=uuid4().hex;stamp=s.now();payload={'inputs':json.loads(s.get_task(tid)['inputs']),'settings':cfg}
    with s.connect() as db:
        db.execute('INSERT INTO module_runs(id,task_id,module,mode,status,created,updated,config,stage) VALUES(?,?,?,?,?,?,?,?,?)',(rid,tid,module,cfg['mode'],status or ('completed_with_issues' if module=='fidelity' else 'planned' if cfg['mode']=='plan' else 'completed'),stamp,stamp,json.dumps(payload),'SAMPLE CONTRACT ONLY'))
    run=r.get(rid);directory=r.run_dir(run);(directory/'output').mkdir(parents=True);(directory/'logs').mkdir()
    if module=='fidelity': result=write_fidelity(directory/'output')
    elif module=='effectiveness': result=write_effectiveness(directory/'output',cfg['mode'],cfg['mode']=='execute')
    else:
        result=write_novelty(directory/'output');r.update(rid,build_status='completed',evaluation_status='completed')
    r.save_json(directory/'projection.json',result);r.save_json(directory/'artifacts.json',a.index_artifacts(directory));r.event(rid,SAMPLE)
    return r.get(rid)
