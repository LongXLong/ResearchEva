# Workflow audit

[audit.csv](audit.csv) transcribes the 16 observations in Table 1 of the paper. The study used DeepSeek-v4.1-Flash-1017 across eight AutoResearch systems. Each system attempted noisy-label learning (A) and top-K recommendation (B). The table records independent checks, not model scores. Raw runs are outside this release.

* **Status** describes the workflow. Only the 12 rows marked Done count as completed. The notes preserve qualifications on human intervention and invalid results.
* **Output** distinguishes a paper or report (P), an evaluable submission (S), both (P+S), and an idea alone (Idea). Blank fields denote missing data.
* **Artifact checks** retain the short descriptions in Table 1. App./comb. denotes the application or combination of prior methods. Aligned applies only to the checked items. BPR denotes Bayesian personalized ranking. A negative finding can still provide useful evidence.

The [25-case assessment](../real_artifacts/README.md) uses a different protocol. Do not pool the two tables.
