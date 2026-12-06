# AAAR-1.0: ExperimentDesign comparison subset

This collection is separate from Dataset C. It contains 100 paper directories, each with a `data_text.json`, and an `all_paper_ids.txt` manifest.

- `input`: paper-text lines supplied as experiment-design input.
- `output["What experiments do you suggest doing?"]`: reference experiments, totaling 570.
- `paper_info`, `annotator`, and `raw_data`: retained source metadata and supplementary fields.

Keep input and reference output separate. Reference answers must not be included in the planner prompt. The bundle contains benchmark inputs and references, not the complete ResearchEva and baseline predictions or the paired bootstrap samples used in the paper.

AAAR-1.0 is a third-party benchmark. Preserve the source metadata; consult its original distribution for applicable terms before redistributing its full text or annotations. The ResearchEva code license does not automatically cover these records.
