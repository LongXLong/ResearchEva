# ResearchEva: features and a live case walkthrough

The root [README](../README.md#workbench-and-live-demonstration) embeds screenshots from the running English workbench. This page records what the demonstration actually did.

## Features

| Feature | Purpose | Demonstrated here |
| --- | --- | --- |
| Idea Novelty | Locate a contribution in a frozen Research Landscape and retain matching evidence | Interface overview |
| Code Fidelity | Check supplied code against paper claims with source references | Interface overview |
| Idea Effectiveness | Generate evaluation plans or compare reported experiments with validation requirements | Live plan generation |
| Task management | Configure dimensions, inspect independent runs, and retain outputs | Live task and run |
| Model connections | Select providers and models without embedding keys in task records | Service defaults used for the live run |

## Input and configuration

The ARIS noisy-label learning case describes a sparse class-dependent noise transition matrix, forward loss correction, and evaluation under a fixed training budget. Codex translated the archived structured research input into English without treating its supplied claims as independently verified findings. The [English input](demo/aris-noisy-label/planning_input.en.json) and [translation provenance](demo/aris-noisy-label/translation_provenance.json) are included.

Idea Effectiveness ran in `plan` mode with `deepseek-flash`. Novelty and fidelity were disabled. The input was structured JSON; it did not require a new PDF parse. The private encrypted knowledge store routed 96 candidate claim memories and the model selected six. Candidate pruning was disabled, matching the release default.

## Process

The final run performed domain routing, claim-memory selection, experiment planning, and interface annotation. The annotation stage retried twice: the first response was invalid JSON and the second violated the schema. The third response passed validation. These retries are part of this actual run; screenshots do not imply a failure-free workflow.

![Live English planning run](screenshots/03-running.jpg)

## Result

The completed run produced **18 proposed experiment entries: eight main, four ablation, and six supplementary**. The plan includes structured objectives, metrics, controls, and implementation procedures. It links experiments to research claims and reference IDs without exporting the underlying private memory records.

![English plan overview](screenshots/04-plan-overview.jpg)

The system reported that **C005 has no assigned experiment**. A completed workflow therefore does not establish that the plan is exhaustive. Some proposed extensions also require review against the source task's fixed backbone and data settings.

![Expanded experiment](screenshots/05-experiment-detail.jpg)

The health report records **zero executed experiments and zero valid empirical results**. No novelty, fidelity, or effectiveness score was produced. Expected results, significance thresholds, and proposed comparisons are planning criteria, not measured findings. The demonstration verifies English plan generation and its interface; it does not reproduce the paper's benchmark or establish scientific correctness of every recommendation.

## Evidence files

- [English research input](demo/aris-noisy-label/planning_input.en.json)
- [Generated report](demo/aris-noisy-label/evaluation_plan.md)
- [Structured plan](demo/aris-noisy-label/evaluation_plan.json)
- [Health report](demo/aris-noisy-label/health_report.json)
- [Run summary and artifact hashes](demo/aris-noisy-label/run_summary.json)
- [Private knowledge implementation](PRIVATE_MEMORY.md)

The result files are copied from the final run without rewriting generated prose after completion. Earlier development runs remain private. Keys, local paths, caches, encrypted knowledge databases, and runtime directories are excluded from this example. Model-generated plans can still reflect retrieved knowledge; encryption does not prevent disclosure through authorized inference.
