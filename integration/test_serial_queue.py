"""Cross-process serial scheduling without real evaluators or model calls."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
from research_eva import storage as s, runs as r


class SerialQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_data = s.DATA
        s.DATA = Path(self.temp.name)
        s.init()
        self.children = []
        self.birth = psutil.Process().create_time()

    def tearDown(self):
        for proc in self.children:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        s.DATA = self.old_data
        self.temp.cleanup()

    def seed(self, registered=False):
        for index, module in enumerate(r.MODULES):
            rid = str(index)
            with s.connect() as db:
                db.execute('''INSERT INTO module_runs
                    (id,task_id,module,mode,status,created,updated,config,worker_pid,worker_birth)
                    VALUES(?,?,?,?,?,?,?,?,?,?)''',
                    (rid, 'task'+rid, module, 'test', 'queued', f'2026-01-01T00:00:0{index}+00:00',
                     s.now(), '{}', os.getpid() if registered else None,
                     self.birth if registered else None))
            directory = r.run_dir(r.get(rid))
            (directory/'logs').mkdir(parents=True)
            (directory/'output').mkdir()

    def test_atomic_fifo_across_tasks_and_failure_continuation(self):
        self.seed(registered=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: r.claim_serial_slot('0', os.getpid(), self.birth), range(8)))
        self.assertEqual(sum(results), 1)
        self.assertFalse(r.claim_serial_slot('1', os.getpid(), self.birth))
        r.update('0', status='failed')
        self.assertFalse(r.claim_serial_slot('2', os.getpid(), self.birth))
        self.assertTrue(r.claim_serial_slot('1', os.getpid(), self.birth))
        r.update('1', status='completed')
        self.assertTrue(r.claim_serial_slot('2', os.getpid(), self.birth))

    def test_waiting_workers_are_not_interrupted_by_reconcile(self):
        self.seed(registered=True)
        for rid in ('0', '1', '2'):
            with s.connect() as db:
                db.execute("UPDATE module_runs SET updated='2020-01-01T00:00:00+00:00' WHERE id=?", (rid,))
        r.reconcile()
        self.assertEqual([r.get(str(i))['status'] for i in range(3)], ['queued']*3)

    def test_disjoint_models_run_together_and_shared_models_wait(self):
        self.seed(registered=True)
        with s.connect() as db:
            db.executemany("UPDATE module_runs SET queue_models=? WHERE id=?", [
                ('["gpt"]', '0'), ('["deepseek"]', '1'), ('["gpt","spark"]', '2'),
            ])
        self.assertFalse(r.claim_serial_slot('2', os.getpid(), self.birth))
        self.assertTrue(r.claim_serial_slot('1', os.getpid(), self.birth))
        self.assertTrue(r.claim_serial_slot('0', os.getpid(), self.birth))
        self.assertFalse(r.claim_serial_slot('2', os.getpid(), self.birth))
        r.update('0', status='completed')
        self.assertTrue(r.claim_serial_slot('2', os.getpid(), self.birth))
        self.assertEqual(r.get('1')['status'], 'running')

    def test_dead_predecessor_does_not_block_queue(self):
        self.seed(registered=True)
        with s.connect() as db:
            db.execute("UPDATE module_runs SET worker_pid=NULL,worker_birth=NULL,updated='2020-01-01T00:00:00+00:00' WHERE id='0'")
        r.reconcile()
        self.assertEqual(r.get('0')['status'], 'interrupted')
        self.assertTrue(r.claim_serial_slot('1', os.getpid(), self.birth))

    def test_real_workers_wait_then_continue_after_failure(self):
        self.seed()
        code = '''import json,sys,time
from research_eva import module_worker as w, runs as r, storage as s
def workflow(run):
    with (s.DATA/'order.jsonl').open('a') as out:
        out.write(json.dumps({'id':run['id'],'event':'start'})+'\\n')
    time.sleep(.2)
    with (s.DATA/'order.jsonl').open('a') as out:
        out.write(json.dumps({'id':run['id'],'event':'end'})+'\\n')
    if run['id']=='1': raise ValueError('synthetic failure')
    return {},'completed'
w.workflow=workflow
w.main(sys.argv[1])
'''
        # Start in reverse order: database order, not process arrival, must win.
        for rid in ('2', '1', '0'):
            self.children.append(subprocess.Popen([sys.executable, '-c', code, rid], env=r.environment(),
                                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
        for proc in self.children:
            _, err = proc.communicate(timeout=30)
            self.assertEqual(proc.returncode, 0, err.decode(errors='replace'))
        events = [json.loads(line) for line in (s.DATA/'order.jsonl').read_text().splitlines()]
        self.assertEqual([(x['id'], x['event']) for x in events],
                         [(str(i), event) for i in range(3) for event in ('start', 'end')])
        self.assertEqual([r.get(str(i))['status'] for i in range(3)], ['completed', 'failed', 'completed'])


if __name__ == '__main__':
    unittest.main()
