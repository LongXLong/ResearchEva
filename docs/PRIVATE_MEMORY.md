# Private knowledge storage and retrieval

The publication package contains the loader and index builder, but does not contain the author's knowledge text, encrypted database, or decryption key. The author's local installation uses an encrypted SQLite store outside this repository.

## Representation

- JSON knowledge documents are encrypted with AES-256-GCM, with a fresh nonce per record and an authenticated record path.
- Claim records have normalized 8,192-dimensional keyed feature-hashing vectors. The tokenizer uses Latin tokens and Chinese character bigrams; no plaintext vocabulary is stored. Vector records are also encrypted.
- Queries are vectorized locally. Cosine similarity ranks claims within the routed domain and the general domain. By default, all candidates are retained; the existing model-based selection step selects up to six applicable memories. A positive candidate limit optionally enables pruning.
- Taxonomy and evaluation-pattern documents are decrypted in process memory only when needed. The loader does not extract plaintext JSON files to disk.

These are lexical vectors, **not multilingual semantic embeddings**. The existing LLM performs semantic selection after retrieval. The final English demonstration retained all 96 routed candidates before model selection. Optional candidate pruning changes the original full-catalog selection and has not been validated against the paper's benchmark, so the release default is zero (retain all). The demonstration validates operation, not equivalence of evaluation scores.

The current local store contains 62 source documents and 347 claim vectors. The count describes this installation; the code accepts other compatible knowledge collections.

## Build your own store

Install the package dependencies, then use your existing compatible knowledge directory:

```bash
python -m effectiveness_eva.core.private_memory \
  --source /private/knowledge-source \
  --store /private/knowledge.sqlite \
  --key-file /private/knowledge.key
```

The builder refuses to overwrite an existing store. It creates a 32-byte key if the specified key file does not exist. Keep both paths outside the repository and restrict access using the operating system's file permissions. Back up the key privately; losing it prevents decryption.

Configure the server before startup:

```text
RESEARCH_EVA_MEMORY_STORE=/private/knowledge.sqlite
RESEARCH_EVA_MEMORY_KEY_FILE=/private/knowledge.key
RESEARCH_EVA_MEMORY_CANDIDATES=0
RESEARCH_EVA_OUTPUT_LANGUAGE=english
```

## What this protects

The public package cannot expose knowledge files it does not contain. Encryption protects the stored documents and vectors from readers who do not have the key. Vectorization by itself is not encryption, and it does not establish confidentiality.

An authorized local process can decrypt records. The configured model provider receives selected knowledge as part of planning requests. Generated plans may reveal ideas derived from that knowledge. If end users must never have access to the private database or key, keep evaluation on an owner-controlled server rather than distributing them with the client.

## Reports and archives

New plan exports retain selected claim/schema IDs rather than full memory records. Evaluation-pattern traces use stable hashed IDs instead of private pattern text. One historical ARIS plan in the dataset bundle is an explicitly documented privacy derivative. Its experimental content and scores are unchanged; source and release hashes are listed separately in `datasets/raw_integrity.json`. Local originals and model-response caches remain private.

## Verification

`python -m unittest discover -s validity/tests -v` checks encrypted round trips, lexical ranking, domain filtering, reference-only exports, invalid paths, wrong keys, and tampered ciphertext. No external service is required.
