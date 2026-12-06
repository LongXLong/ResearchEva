# Validation of the English release preparation

Checked locally on Windows on December 6, 2026. The initial release checks were offline. A follow-up ARIS plan-generation demonstration used the authorized `deepseek-flash` API; see [run evidence](DEMO_GUIDE.md). No external service was used to batch-translate the source knowledge corpus.

| Check | Result |
| --- | --- |
| Vite production build | Passed |
| Focused Python regression suite | 177 passed: composite scoring, English applicability, literature settings, private memory, planning-language validation, and DeepSeek request contract |
| Windows PowerShell script parsing | Passed |
| Model-default utility checks | 9 assertions passed |
| ZIP utility checks | 12/12 passed |
| Folder packaging checks | 17/17 passed; server upload explicitly skipped |
| Reference-landscape folder checks | Passed |
| Python source parsing | See `release_audit.json` for file count |
| JSON parsing | See `release_audit.json` for file count |
| Raw dataset SHA-256 comparison | 205/205 unchanged; one archived plan is an explicitly documented privacy derivative |
| Dataset counts | Dataset A: 256 random and 491 temporal test papers; Dataset B: 43 papers and 207 blocks; Dataset C: 200 papers, 1,683 new experiments, six prior-work review records; AAAR-1.0: 100 paper files |
| Browser inspection | Workbench, three dimension cards, task setup, live planning, completed plan, and expanded experiment inspected; five locally captured screenshots and five author-supplied desktop screenshots embedded in the root README |
| Live English example | 18 plan entries (8 main, 4 ablation, 6 supplementary); zero executed experiments; zero N/F/E scores produced |

The English preview uses a separate local task store. The original workbench and data remain separate. A local preview server is a preparation aid and is not included in the publication package.

## Not verified

Full PDF-input assessments were not completed: Windows application control blocked the native PDF parser DLL on the preparation computer. The follow-up JSON-input plan-generation run completed with real model calls. Novelty, fidelity, paper-coverage scoring, and training/benchmark execution were not rerun. Passing source parsing and frontend checks does not establish complete backend correctness or equivalence of translated prompts.

An earlier full integration-suite attempt recorded 259 passes, 17 failures, and two teardown errors. It was not a passing suite. Several failures were stale translated-message assertions subsequently corrected; other cases require a configured private knowledge store or subprocesses blocked by Windows application control (WinError 4551). Two failed workers also left locked log files during teardown. The focused 177-test rerun above passed after the relevant corrections; it does not replace a complete environment-compatible integration run. The PDF/native-executable restriction was not bypassed.

The live run needed two annotation-format retries and reported no experiment assigned to claim C005. Its completion status confirms that valid plan artifacts were produced, not full claim coverage. No post-generation translation was applied to the displayed result.

## Follow-up checks

The private memory store recovered all 62 source documents exactly. Unit tests passed for encryption, candidate ranking, domain filtering, invalid paths, wrong keys, tampered ciphertext, reference-only export fields, and the official DeepSeek JSON-output request shape. The standard Python module launcher completed planning after the generated Windows console launcher was blocked. No OS security policy was changed.

## Recheck after installation

```bash
python scripts/validate_datasets.py
npm run build --prefix frontend
cd frontend
node verification/model-defaults-check.mjs
node verification/zip-check.mjs
node verification/folder-check.mjs --no-upload
node verification/space-folder-check.mjs
```

These checks do not require a model API key. Some fixtures contain deliberate Unicode names and invalid ZIPs to test input handling. Do not replace these with sanitized ordinary files.
