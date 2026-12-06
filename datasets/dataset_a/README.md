# Dataset A: Idea Novelty

The collection contains five research areas. Each split supplies a test-paper manifest and a reference Problem–Solution Research Landscape.

| Area | Random reference | Random test | Temporal reference | Temporal test |
| --- | ---: | ---: | ---: | ---: |
| S1: Vulnerability discovery and analysis | 406 | 45 | 379 | 72 |
| S2: LLM reasoning and learning | 587 | 65 | 507 | 145 |
| S3: Program analysis and automated software engineering | 344 | 38 | 335 | 47 |
| S4: LLM systems and resource optimization | 450 | 50 | 356 | 144 |
| S5: Autonomous systems: perception, decision, coordination | 520 | 58 | 495 | 83 |
| Total | 2,307 | 256 | 2,072 | 491 |

`random_holdout/` contains `test_papers.csv` and `reference_landscape/` for each area. `temporal_holdout/` additionally contains `reference_papers.csv`. Temporal reference papers were first published on or before February 28, 2026; temporal test papers were first published after that date.

The landscape files contain problem/solution taxonomies, contribution edges, and construction audit records. They are frozen reference structures, not independent human novelty labels. For Random Hold-out, reference paper identifiers can be recovered from contribution edges; this does not recreate the original full retrieval log.

The bundle does not include the complete PDF corpus, the initial 10,082 retrieval records, or per-test-paper novelty predictions. Running a new assessment requires the appropriate test paper or research idea, model configuration, and the corresponding reference landscape. Do not add test papers to the reference landscape before evaluation.
