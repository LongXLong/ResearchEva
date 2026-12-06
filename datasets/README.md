# ResearchEva evaluation data

This directory separates reference inputs, annotations, and recorded evaluation outputs. The repository does not contain installed dependencies, local credentials, task databases, or duplicate dataset exports.

| Collection | Paper experiment | Contents | Size |
| --- | --- | --- | --- |
| [Dataset A](dataset_a/README.md) | Idea Novelty | Reference landscapes and held-out paper manifests | 2,563 papers across five areas |
| [Dataset B](dataset_b/README.md) | Code Fidelity | Paper/repository manifest and reference Capability Blocks | 43 papers; 207 blocks |
| [Dataset C](dataset_c/README.md) | Idea Effectiveness | Paper manifest and reference experiments | 200 papers; 1,683 new experiments |
| [AAAR-1.0](aaar_1_0/README.md) | External experiment-planning comparison | ExperimentDesign inputs and reference outputs | 100 papers; 570 experiments |
| [Real artifacts](real_artifacts/README.md) | Real-artifact assessment | Score summary and one ARIS case report bundle | 25 cases; 22 scored |

Two Dataset A splits refer to the same literature collection; do not add their sizes together. AAAR-1.0 is separate from Dataset C. The 25 real-artifact cases are separate from the 16 runs in the paper's motivation study.

## Evidence and reproducibility

Reference annotations alone do not reproduce model predictions. Each dataset card states which materials are present and which additional materials are needed to reproduce the corresponding experiment. No absent annotation or prediction has been reconstructed from a summary statistic.

English translations are derivative representations. Stable identifiers, numeric values, formulas, source URLs, and the distinction between reference labels and system predictions must be retained. Translation does not constitute reannotation or a new evaluation run. The local preparation process preserves the original files outside this publication tree.

## Third-party material

Dataset records may contain third-party paper text, quotations, metadata, and benchmark annotations. Their applicable rights and source terms remain separate from the ResearchEva code license. Inclusion here does not grant additional rights to the underlying papers, repositories, or third-party benchmarks. See [data rights](../docs/DATA_RIGHTS.md).
