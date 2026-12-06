"""Check the supplied release records without model calls or paid services."""
from pathlib import Path
import csv, hashlib, json

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'datasets'
def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def csvrows(path): return list(csv.DictReader(path.open(encoding='utf-8-sig',newline='')))

def validate():
    manifest=read(DATA/'raw_integrity.json')
    for row in manifest['files']:
        p=ROOT/row['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],row['path']
    for row in manifest.get('privacy_derivatives', []):
        assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['release_sha256'], row['path']
    counts={'preserved_raw_files':len(manifest['files'])}
    a={}
    for split in ('random_holdout','temporal_holdout'):
        a[split]={p.parent.name:len(csvrows(p)) for p in sorted((DATA/'dataset_a'/split).glob('*/test_papers.csv'))}
    assert sum(a['random_holdout'].values())==256
    assert sum(a['temporal_holdout'].values())==491
    counts['dataset_a_test_papers']=a
    b=read(DATA/'dataset_b/benchmark.json')['papers']
    assert len(b)==43
    assert sum(len(p['gold_blocks']) for p in b)==207
    counts['dataset_b']={'papers':43,'reference_blocks':207}
    c=read(DATA/'dataset_c/reference_experiments.json')
    exps=[e for p in c.values() for e in p['experiments']]
    # Use source labels without changing the archived annotation schema.
    new=sum(e['attribution']=='\u672c\u6587\u65b0\u5b9e\u9a8c' for e in exps)
    assert len(c)==200 and len(exps)==1689 and new==1683
    assert len(csvrows(DATA/'dataset_c/papers.en.csv'))==200
    counts['dataset_c']={'papers':200,'new_experiments':new,'prior_work_reviews':len(exps)-new}
    files=list((DATA/'aaar_1_0').glob('*/data_text.json'))
    assert len(files)==100
    counts['aaar_1_0']={'paper_files':len(files)}
    print(json.dumps(counts,indent=2))
    return counts

if __name__=='__main__':validate()
