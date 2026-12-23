# Dataset B: Code Fidelity

`papers.csv` lists 43 papers and their repository URLs. `benchmark.json` contains 207 human-reference Capability Blocks under the top-level `papers` key. Each paper has a `paper_title` and `gold_blocks`.

Each block records `block_id`, `name`, `purpose`, `inputs`, `outputs`, `process`, `boundaries`, `paper_location`, and `pdf_pages`. Identifiers are retained verbatim. Nonconsecutive identifiers are intentional: the original `p02-G05` was merged into other blocks and must not be recreated.

## What this reference measures

This is a reference for **Capability Block extraction**. It does not contain the human implementation grades needed to reproduce implementation-status agreement. Do not treat the 207 reference blocks as the 187 blocks used for the paper's paired implementation judgments.

The supplied bundle does not include the 225 system-extracted blocks, the full human/system implementation-grade alignment, the 35 missing human grades and three missing system grades, the complete functional-claim judgments, or the BASE/A/B/C perturbation snapshots and paired predictions. Those materials are needed to recompute the corresponding agreement and perturbation results.

Repository URLs are discovery metadata, not frozen source snapshots. Reproduction also requires paper PDFs and traceable repository revisions. No missing grade has been filled with zero or inferred from extraction matching.

## English release

The reference annotations were translated into English using a local language model. They describe what each paper claims. They do not certify what the corresponding repository implements. Use `paper_location` and `pdf_pages` to verify technical wording and equations against the source paper. Paper titles, block IDs, page lists, field names and block membership are preserved. Match the title to `papers.csv` for the repository URL.
