# Dataset C: Idea Effectiveness

`papers.en.csv` is the English metadata view of `papers.csv`. Both describe the same 200 papers; do not concatenate them as separate samples. Original annotations and metadata remain unchanged for provenance.

`papers.csv` lists 200 papers across ten computer-science areas. `reference_experiments.json` contains 1,689 annotated records: **1,683 experiments conducted in the papers** and **six reviews of prior work**. Only the former enter the paper's experiment-coverage denominator. The six prior-work records are retained for provenance and must not be silently counted as new experiments.

Each paper record is indexed by `paper_id`; its `experiments` list contains the reference experiment identifiers, objectives, factors, procedures, attribution, and evidence. Preserve the pairing of `paper_id` and `experiment_id`, since experiment identifiers repeat across papers.

The planning model should receive a research-idea input that excludes the paper's experiment designs and results. Reference experiments are evaluation targets and must not be passed to the planner as input.

This bundle does not supply the complete PDF collection, the exact experiment-excluded planning inputs, all generated plans, or per-experiment coverage decisions. Reference annotations alone cannot reproduce the reported 87.9% coverage. A new English-language assessment is a new run; it is not a replay of the original predictions.
