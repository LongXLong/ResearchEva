# Modules, inputs, outputs, and model configuration

## Code Fidelity

Given a paper PDF and a code snapshot, the module extracts Capability Blocks and functional claims, retrieves candidate source locations, and checks correspondence. Outputs include block grades, reasons, paper/code evidence, review flags, and `result_manifest.json`. The assessment applies to the supplied snapshot. Code presence alone does not establish experimental validity or performance gains.

## Idea Effectiveness

Plan mode accepts a research proposal and generates a structured evaluation plan using domain-specific claim knowledge and cross-domain evaluation patterns. It writes JSON and Markdown; it does not run experiments.

Paper mode extracts the research idea and reported experiments, generates validation requirements, and compares reported evidence with each requirement along four dimensions: claim, objective, key experimental factors, and evidence-producing procedure. It exports `plan.json`, `author_experiments.json`, `assessment.json`, `paper_source.json`, and `report.md`. Coverage is labeled Fully covered, Partially covered, or Insufficient evidence. These are assessments of paper-reported evidence, not independent reproductions.

The legacy module contains script-planning/execution stages, but the integrated workbench blocks execution mode because an isolated executor is not established. Private knowledge must be configured separately; see [private memory](../docs/PRIVATE_MEMORY.md).

## Idea Novelty

A Research Landscape contains a problem tree, a solution tree, and paper-contribution edges. Reuse mode validates a frozen landscape and matches a paper or idea against its nodes and relations. Results retain matched nodes, edges, references, evidence completeness, and JSON/Markdown reports. Novelty is relative to the selected literature coverage, not proof of absolute originality.

Build mode first obtains a seed idea from a paper or manual input, determines the research scope, retrieves literature, filters candidates, extracts contributions, builds and audits the two trees and edges, then evaluates the target. A paper-derived seed requires a unique main contribution; failure stops construction. Recognized seed-paper identities are excluded and logged, while unrecognized variants may remain. Construction and evaluation statuses are separate, so a successfully built landscape can be reused after a later evaluation failure.

## Model selection

Choose a provider-supported model ID on the Model connections page. The following are code fallback names, not verified provider recommendations:

| Role | Fallback | Environment override |
|---|---|---|
| Code Fidelity | `gpt-6-luna` | `FIDELITY_MODEL`, then `OPENAI_MODEL` |
| Idea Effectiveness | `gpt-6-sol` | `EFFECTIVENESS_MODEL`, then `OPENAI_MODEL` |
| Novelty construction | `qwen3-30b` | `NOVELTY_QWEN_MODEL` |
| Novelty design/audit/matching/verification | `gpt-5.4` | Step-specific `NOVELTY_*_MODEL`, then `OPENAI_MODEL` |

Relation verification additionally falls back to `NOVELTY_SEMANTIC_MATCHING_MODEL` before `OPENAI_MODEL`. Paper extraction uses the semantic-matching client. Reusing a landscape needs matching and relation verification; constructing one also needs extraction, taxonomy design, and audit capabilities.

Explicit workbench selections take precedence for that run. Fidelity receives `--llm-base-url`, `--llm-model`, and the name of a child-only key variable. Effectiveness receives its endpoint/model arguments and `OPENAI_*` / `EFFECTIVENESS_MODEL` variables. Novelty reasoning overwrites all four step-model variables; construction uses `NOVELTY_QWEN_BASE_URL`, `NOVELTY_QWEN_MODEL`, and `NOVELTY_QWEN_API_KEY`. Reuse mode removes the construction variables.

Service defaults use module-specific addresses (`FIDELITY_BASE_URL`, `EFFECTIVENESS_BASE_URL`) before `OPENAI_BASE_URL`. Fidelity/effectiveness normally use `OPENAI_API_KEY`, with configurable key-variable names. Put trusted startup settings in `integration/local.env` or the service environment, never uploaded archives. Model snapshots record names, IDs, roles, and sanitized endpoints without keys.

## Typical workflow

Upload materials, choose modes and model connections, check readiness, run the ready modules, inspect judgments and evidence, and download reports. Drafts may be incomplete. Reruns preserve earlier outputs. Composite scoring is separate from module execution and depends on the available evidence and scoring gates. See [current validation](../docs/VALIDATION.md) for what has actually been tested.
