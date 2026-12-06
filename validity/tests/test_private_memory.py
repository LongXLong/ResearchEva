import json
from pathlib import Path
import tempfile
import unittest
from contextlib import closing
from cryptography.exceptions import InvalidTag
from effectiveness_eva.core.private_memory import build, PrivatePath, references

class PrivateMemoryTest(unittest.TestCase):
    def test_encryption_retrieval_and_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/'source'; (source/'claim_kb_split').mkdir(parents=True)
            records=[{'claim_id':'A','domain_id':'test','canonical_claim':'quartz quasar accuracy'},
                     {'claim_id':'B','domain_id':'test','canonical_claim':'banana fruit sweetness'}]
            content=json.dumps(records).encode()
            (source/'claim_kb_split/test.json').write_bytes(content)
            result=build(source,root/'store.sqlite',root/'key')
            self.assertEqual(result['claim_vectors'],2)
            private=PrivatePath(root/'store.sqlite',root/'key')
            self.assertEqual((private/'claim_kb_split/test.json').read_text().encode(),content)
            self.assertNotIn(b'quartz quasar accuracy',(root/'store.sqlite').read_bytes())
            self.assertEqual(private.search_claims('quartz quasar',{'test'},1)[0]['claim_id'],'A')
            self.assertEqual(private.search_claims('quartz',{'another-domain'},2),[])
            self.assertEqual(references(records,'claim'),[{'claim_id':'A','domain_id':'test'},{'claim_id':'B','domain_id':'test'}])
            (root/'wrong-key').write_bytes(b'x'*32)
            with self.assertRaises(InvalidTag):
                (PrivatePath(root/'store.sqlite',root/'wrong-key')/'claim_kb_split/test.json').read_text()
            with self.assertRaises(ValueError):private/'../escape'
            import sqlite3
            with closing(sqlite3.connect(root/'store.sqlite')) as db, db:
                value=db.execute('SELECT payload FROM files').fetchone()[0]
                db.execute('UPDATE files SET payload=?',(value[:-1]+bytes([value[-1]^1]),))
            with self.assertRaises(InvalidTag):(private/'claim_kb_split/test.json').read_text()

if __name__=='__main__':unittest.main()
