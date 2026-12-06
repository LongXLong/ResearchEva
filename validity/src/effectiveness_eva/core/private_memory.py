"""Encrypted local knowledge store with keyed lexical-vector retrieval.

This is an at-rest privacy mechanism, not an embedding confidentiality claim.
The model still receives selected records while generating a plan.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

DIMENSIONS = 8192
VERSION = 'private-memory-v1'

def _key(path: Path) -> bytes:
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError('Private memory requires a 32-byte key file')
    return key

def _relative(value: str) -> str:
    path = PurePosixPath(value.replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts or ':' in str(path):
        raise ValueError('Invalid knowledge-record path')
    return str(path)

def _vector(text: str, key: bytes) -> dict[int, float]:
    tokens = re.findall(r'[a-z0-9_]+|[\u4e00-\u9fff]', text.lower())
    # Character bigrams support Chinese records without saving a vocabulary.
    tokens += [text[i:i+2] for i in range(len(text)-1)
               if all('\u4e00' <= c <= '\u9fff' for c in text[i:i+2])]
    counts = Counter(int.from_bytes(hmac.new(key, t.encode(), hashlib.sha256).digest()[:4], 'big') % DIMENSIONS for t in tokens)
    weighted = {i: 1 + math.log(n) for i,n in counts.items()}
    norm = math.sqrt(sum(v*v for v in weighted.values())) or 1
    return {i:v/norm for i,v in weighted.items()}

def _seal(key: bytes, value: bytes, context: str) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, value, context.encode())

def _open(key: bytes, value: bytes, context: str) -> bytes:
    return AESGCM(key).decrypt(value[:12], value[12:], context.encode())

def build(source: Path, destination: Path, key_file: Path) -> dict:
    source, destination, key_file = source.resolve(), destination.resolve(), key_file.resolve()
    if destination.exists():
        raise FileExistsError('Destination already exists; choose a new store path')
    if source in key_file.parents or source in destination.parents:
        raise ValueError('Keep the private key and store outside the source knowledge directory')
    records = []
    for p in sorted(source.rglob('*.json')):
        data = p.read_bytes()
        parsed = json.loads(data)
        records.append((p.relative_to(source).as_posix(), data, parsed))
    if not records:
        raise ValueError('Source contains no JSON knowledge records')
    key_file.parent.mkdir(parents=True, exist_ok=True)
    if not key_file.exists():
        with key_file.open('xb') as f: f.write(os.urandom(32))
        key_file.chmod(0o600)
    key = _key(key_file)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        with closing(sqlite3.connect(destination)) as db, db:
            db.executescript('CREATE TABLE files(path TEXT PRIMARY KEY, payload BLOB NOT NULL); '
                             'CREATE TABLE vectors(id TEXT PRIMARY KEY, domain TEXT, vector BLOB, record BLOB); '
                             'CREATE TABLE metadata(version TEXT);')
            db.execute('INSERT INTO metadata VALUES(?)', (VERSION,))
            for path, data, parsed in records:
                db.execute('INSERT INTO files VALUES(?,?)', (path, _seal(key,data,'file:'+path)))
                if not path.startswith('claim_kb_split/') or not isinstance(parsed,list): continue
                for item in parsed:
                    if not isinstance(item,dict) or not item.get('claim_id'): continue
                    identifier = item['claim_id']
                    text = json.dumps(item,ensure_ascii=False)
                    vector = json.dumps(_vector(text,key)).encode()
                    db.execute('INSERT INTO vectors VALUES(?,?,?,?)', (identifier,item.get('domain_id',''),
                        _seal(key,vector,'vector:'+identifier),_seal(key,text.encode(),'claim:'+identifier)))
                    count += 1
        destination.chmod(0o600)
    except Exception:
        # Keep a failed store for diagnosis; never fall back to cleartext.
        raise
    return {'files':len(records),'claim_vectors':count,'dimensions':DIMENSIONS,'version':VERSION}

@dataclass(frozen=True)
class PrivatePath:
    store: Path
    key_file: Path
    relative: str = '.'

    def __truediv__(self, name: str) -> 'PrivatePath':
        return PrivatePath(self.store,self.key_file,_relative(str(PurePosixPath(self.relative)/name)))

    def exists(self) -> bool:
        with closing(sqlite3.connect(self.store.as_uri()+'?mode=ro',uri=True)) as db:
            return db.execute('SELECT 1 FROM files WHERE path=?',(self.relative,)).fetchone() is not None

    def read_text(self, encoding='utf-8') -> str:
        with closing(sqlite3.connect(self.store.as_uri()+'?mode=ro',uri=True)) as db:
            row = db.execute('SELECT payload FROM files WHERE path=?',(self.relative,)).fetchone()
        if row is None: raise FileNotFoundError(self.relative)
        return _open(_key(self.key_file),row[0],'file:'+self.relative).decode(encoding)

    def search_claims(self, query: str, domains: set[str], limit: int) -> list[dict]:
        if limit < 0: raise ValueError('Candidate limit must be nonnegative (zero retains all candidates)')
        key = _key(self.key_file); q = _vector(query,key); ranked=[]
        with closing(sqlite3.connect(self.store.as_uri()+'?mode=ro',uri=True)) as db:
            for identifier,domain,vec,record in db.execute('SELECT id,domain,vector,record FROM vectors'):
                if domain not in domains: continue
                values=json.loads(_open(key,vec,'vector:'+identifier))
                score=sum(q.get(int(i),0)*v for i,v in values.items())
                ranked.append((score,identifier,record))
        ranked.sort(key=lambda x:(-x[0],x[1]))
        selected = ranked[:limit] if limit else ranked
        return [json.loads(_open(key,record,'claim:'+identifier)) for _,identifier,record in selected]

def resolve_memory(default: Path) -> Path | PrivatePath:
    store, key = os.getenv('RESEARCH_EVA_MEMORY_STORE'),os.getenv('RESEARCH_EVA_MEMORY_KEY_FILE')
    if store or key:
        if not (store and key): raise ValueError('Set both RESEARCH_EVA_MEMORY_STORE and RESEARCH_EVA_MEMORY_KEY_FILE')
        result=PrivatePath(Path(store).resolve(),Path(key).resolve())
        if not result.store.is_file(): raise FileNotFoundError('Private memory store is missing')
        _key(result.key_file)
        return result
    if not any(default.rglob('*.json')):
        raise ValueError('No knowledge store configured. Build a private store and set RESEARCH_EVA_MEMORY_STORE and RESEARCH_EVA_MEMORY_KEY_FILE; see docs/PRIVATE_MEMORY.md.')
    return default

def references(records: list[dict], kind: str) -> list[dict]:
    fields=('claim_id','domain_id') if kind=='claim' else ('schema_id','dimension_type','dimension_subtype')
    return [{k:item[k] for k in fields if k in item} for item in records]


def public_pattern_trace(trace: dict | None) -> dict | None:
    """Export stable pattern references without copying private knowledge labels.

    These references support comparison across runs; they do not disclose the
    underlying pattern definition. Generated plans can still reflect retrieved
    knowledge, so encryption is not a promise of inference-proof secrecy.
    """
    if not trace:
        return trace
    import hashlib
    return {
        "contribution_types": trace.get("contribution_types", []),
        "experiments": [
            {"experiment_id": item.get("experiment_id"),
             "evaluation_pattern": "PAT_" + hashlib.sha256(
                 str(item.get("evaluation_pattern") or "Other").encode("utf-8")
             ).hexdigest()[:12]}
            for item in trace.get("experiments", [])
        ],
    }

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--key-file',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(build(args.source,args.store,args.key_file),indent=2))

if __name__=='__main__':main()
