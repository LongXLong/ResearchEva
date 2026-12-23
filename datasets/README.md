# ResearchEva data

The collections below correspond to distinct analyses in the paper. Each directory includes a data card explaining its inputs, labels, and limits.

| Collection | Unit of analysis | Released material |
| --- | --- | --- |
| [Workflow audit](motivation/README.md) | 16 runs, eight systems, two tasks | Observations transcribed from Table 1 |
| [Dataset A · Idea Novelty](dataset_a/README.md) | Five areas and two hold-out protocols | Ten frozen Research Landscapes and test manifests. Random Hold-out uses 2,307 reference and 256 test papers. Temporal Hold-out uses 2,072 reference and 491 test papers. |
| [Dataset B · Code Fidelity](dataset_b/README.md) | 43 paper–repository pairs | Repository links and 207 human-reference Capability Blocks |
| [Dataset C · Idea Effectiveness](dataset_c/README.md) | 200 papers across ten areas | 1,683 new experiments and six reviews of prior work, with evidence passages |
| [AAAR-1.0 · ExperimentDesign](aaar_1_0/README.md) | 100 papers | Evaluation inputs and 570 reference experiments |
| [Real AutoResearch artifacts](real_artifacts/README.md) | 25 cases across three areas | 22 scored cases, three without a manuscript, and one example proposal |

## Using the collections

- Treat the two Dataset A protocols separately. Adding their counts would double-count shared papers. For the workbench, supply one `reference_landscape/` folder with the paper or research idea to assess.
- For Dataset B, distinguish reference blocks used to evaluate extraction from labels assigned to system outputs. The latter require separate human and system judgments.
- Do not pass reference experiments to the planner as part of the idea. Dataset C and AAAR-1.0 are independent collections.
- The workflow audit and the 25-case evaluation use different protocols. The [example proposal](real_artifacts/aris_proposal.json) is a planning input. The score table records historical assessments.

## Provenance and integrity

English translations preserve the identifiers used for joining records. Some descriptions were translated locally with machine assistance. Consult the linked papers or evidence excerpts when exact technical wording matters. The cards document adaptations and missing materials. The release does not include all original papers, repository snapshots, model responses, or run logs.

[SHA256SUMS](SHA256SUMS) covers the distributed data files, excluding Markdown and the checksum file itself. Paths are relative to this directory. To verify them on a system with GNU coreutils, run `sha256sum -c SHA256SUMS` from `datasets/`.

## Data attribution

This release includes research metadata, annotations, paper excerpts, and a subset of AAAR-1.0 ExperimentDesign. Third-party materials remain subject to their original licenses and terms of use, including when translated. Retain source links and credits, and check the applicable terms before redistributing these materials.
