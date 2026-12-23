# Dataset C · Idea Effectiveness

[papers.csv](papers.csv) lists 200 papers in ten computer science areas. [reference_experiments.json](reference_experiments.json) contains 1,689 records indexed by paper. The pair `(paper_id, experiment_id)` identifies an experiment. Identifiers such as `R001` recur across papers.

## Inclusion rule

| Value of `attribution` | Rows | Used in the coverage denominator |
| --- | ---: | --- |
| New experiment | 1,683 | Yes |
| Review of prior work | 6 | No |

The paper-level counts in `new_experiments` and `prior_work_reviews` correspond to these labels. A paper's coverage is the fraction of its new experiments covered by the plan. Overall experiment coverage uses the sum of covered experiments divided by 1,683. Averaging the individual paper fractions gives equal weight to each paper.

## Reading the annotations

Each record describes the claim, objective, experimental factors, and procedure. The `evidence` fields link these descriptions to paper excerpts and paragraph identifiers. Use the reference annotations as evaluation targets. An input to the planner should exclude the paper's experiment designs and results.

## English edition

The release uses one English metadata table. Descriptive annotations were translated locally with machine assistance and selected terminology checks. The original experiment IDs, field structure, paper membership, and inclusion labels were retained. English evidence passages retain the extracted source wording with corrections to byte-swapped PDF ligatures. The annotations have not undergone a new independent human review. For technical details, consult the cited passages and original papers.

This collection omits the original PDF corpus, the complete set of planning inputs and predictions, and the individual coverage decisions. Reference annotations alone cannot reproduce the reported 87.9% coverage.
