"""Read-only frozen artifact regression; no network calls or data writes."""
import sqlite3
from contextlib import contextmanager
from research_eva import storage
from research_eva.scoring.sources import bind
from research_eva.scoring.fidelity import score_fidelity
from research_eva.scoring.effectiveness import score_effectiveness
from research_eva.scoring.novelty import score_novelty, build_payload, _validate_output
from research_eva.scoring.aggregate import score_total, validate_weights

@contextmanager
def readonly():
    db = sqlite3.connect((storage.DATA / 'tasks.sqlite3').as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    try: yield db
    finally: db.close()
storage.connect = readonly
TASKS = {
 '02': '9b3a7f2001354c4d90e92364c2ecdc80', '03': 'e1bd904d63bc4f389217d36c7879d1e2',
 '04': '382f9364b7794445b91474c8cbf043d1', '05': 'e274933c66c4413f99dfec1703b0866b',
 '07b': 'bb09922a94514f3b8f5b17c6b74add3a', '08': '82f21c1ba6764abe938aaca843813c5b'}
class Stub:
    def judge(self, payload):
        targets = payload['evidence_catalog']['target']
        refs = payload['evidence_catalog']['reference']
        if not targets or not refs: return {k: {'score': None} for k in 'PMR'}
        ref = refs[0]
        item = {'score': 50, 'comparison_ids': [ref['source_id']], 'target_evidence_ids': [targets[0]['evidence_id']], 'reference_evidence_ids': [ref['evidence_id']], 'shared_content': 'Shared content exists', 'essential_differences': 'Differences exist', 'justification': 'Offline test only', 'next_tier_reason': 'Offline test only'}
        return {**{k: dict(item) for k in 'PMR'}, 'overall_note': 'Test stub'}

for name, task in TASKS.items():
    with readonly() as db:
        rows = db.execute('select module,id from module_runs where task_id=? order by created desc', (task,)).fetchall()
    runs = {}
    for row in rows: runs.setdefault(row['module'], row['id'])
    source = bind(task, runs)
    assert source['identity_consistent'], source['identity_errors']
    f = score_fidelity(source['modules']['fidelity'])
    e = score_effectiveness(source['modules']['effectiveness'])
    n = score_novelty(source['modules']['novelty'], Stub())
    total = score_total({'fidelity': f, 'effectiveness': e, 'novelty': n}, validate_weights())
    if name in ('02', '04'): assert f['status'] == 'scored' and f['coverage']['pending_white_audit_block_ids'], f
    if name == '02': assert e['status'] == 'scored' and e['score'] == 0 and e['reason_contradictions'], e
    if name == '07b':
        assert e['status'] == 'scored' and round(e['score'], 1) == 5.9 and not e['applicability_flags'] and e['reason_contradictions'], e
        assert n['status'] == 'unscorable' and n['candidate_score'] is None and n['dimensions']['R']['score'] is None and n['dimensions']['M']['score'] == 50, n
    if name in ('03', '04'):
        payload, context = build_payload(source['modules']['novelty'])
        assert payload['evidence_catalog']['target'] and payload['evidence_catalog']['reference']
        assert n['dimensions']['P']['reference_evidence'][0]['evidence_id'].startswith('R'), n
        node = {'03': 'leaf_175014061e1b232c', '04': 'leaf_66413a2b343735f0'}[name]
        ref = next(x for x in payload['evidence_catalog']['reference'] if x['source_id'] == node)
        output = Stub().judge(payload)
        for item in (output[k] for k in 'PMR'):
            item['comparison_ids'] = [node]
            item['reference_evidence_ids'] = [ref['evidence_id']]
        _validate_output(output, payload, context)
        assert output['P']['reference_evidence'][0]['quote'] == ref['quote']
        assert output['P']['reference_evidence'][0]['location'] == ref['location']
    print(name, 'F', f['status'], f['display'], 'E', e['status'], e['display'], 'N', n['status'], 'formal', total['formal_module_count'])
