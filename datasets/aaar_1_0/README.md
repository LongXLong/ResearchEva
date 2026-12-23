# AAAR-1.0: ExperimentDesign comparison subset

This collection is separate from Dataset C. It contains 100 paper directories, each with a `data_text.json`, and an `all_paper_ids.txt` manifest.

- `input`: paper-text lines supplied as experiment-design input.
- `output["What experiments do you suggest doing?"]`: reference experiments, totaling 570.
- `paper_info`, `annotator`, and `raw_data`: source metadata and supplementary fields.

Keep input and reference output separate. Reference answers must not be included in the planner prompt. The bundle contains benchmark inputs and references, not the complete ResearchEva and baseline predictions or the paired bootstrap samples used in the paper.

AAAR-1.0 is a third-party benchmark. Consult the original distribution for terms governing redistribution of text and annotations. The ResearchEva code license does not automatically cover these records.

## English release

All 100 paper IDs and all reference answers are unchanged. Two records contain English adaptations of Chinese text.

- `2203.02932` retains the English terms in bilingual tables in the supplementary context.
- `2305.15075` retains English versions of bilingual examples and prompts. Remaining Chinese excerpts were translated in the input and supplementary context. The examples reproduce source claims, including potentially incorrect model responses. They are research material, not medical guidance.

For exact replication of the original model inputs, use the upstream text for `2305.15075`. Only this record has a modified `input` field.
