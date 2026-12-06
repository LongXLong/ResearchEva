"""Grammar-only JSONL worker. It never imports or executes target source."""
from __future__ import annotations

import atexit
import json
from pathlib import Path
import subprocess
import sys
import threading


class SyntaxWorker:
    def __init__(self):
        self.process = None

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=5)

    def parse(self, text: str, language: str, path: str = "") -> dict:
        if self.process is None or self.process.poll() is not None:
            self.close()
            self.process = subprocess.Popen(
                [sys.executable, '-u', str(Path(__file__).resolve()), '--worker'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding='utf-8',
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
        process = self.process
        timed_out = threading.Event()
        def expire():
            timed_out.set()
            if process.poll() is None:
                process.kill()
        timer = threading.Timer(30, expire)
        timer.daemon = True
        timer.start()
        try:
            process.stdin.write(json.dumps({'text': text, 'language': language, 'path': path},
                                           ensure_ascii=True) + '\n')
            process.stdin.flush()
            line = process.stdout.readline()
            if line:
                return json.loads(line)
            process.wait(timeout=5)
            return dict(units=[], classes={}, parser='isolated_tree_sitter',
                        error='parser_worker_timeout' if timed_out.is_set() else f'parser_worker_exit:{process.returncode}')
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            self.close()
            return dict(units=[], classes={}, parser='isolated_tree_sitter', error=f'parser_worker_failure:{type(exc).__name__}')
        finally:
            timer.cancel()


_local = threading.local()
_workers = []


def parse_isolated(text: str, language: str, path: str = "") -> dict:
    worker = getattr(_local, 'worker', None)
    if worker is None:
        worker = _local.worker = SyntaxWorker()
        _workers.append(worker)
    return worker.parse(text, language, path)


def close_workers():
    for worker in _workers:
        worker.close()


atexit.register(close_workers)


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from fidelity_eva.repository_analysis.parsers import SyntaxParser
    for line in sys.stdin:
        request = json.loads(line)
        try:
            result = SyntaxParser(request['text'], request['language'],
                                  request.get('path', '')).parse()
        except Exception as exc:
            result = dict(units=[], classes={}, parser='isolated_tree_sitter', error=f'parser_exception:{type(exc).__name__}')
        sys.stdout.write(json.dumps(result, ensure_ascii=True) + '\n')
        sys.stdout.flush()
