# English localization scope

Codex translated and revised the system directly. No external API was used for bulk translation. The authorized DeepSeek API was used for the live planning demonstration.

| Component | Current scope |
| --- | --- |
| Frontend | Navigation, forms, settings, module descriptions, status messages, and report presentation use English. |
| Backend | Prompts, generated-report templates, comments, docstrings, configuration messages, and diagnostics use English. |
| Generation | Model requests instruct English prose while preserving schemas, identifiers, and verbatim evidence. Planning additionally detects CJK prose and retries invalid responses. |
| Scripts and documentation | Windows launch/setup/stop/diagnostic scripts and release guides use English. Historical workstation notes were replaced with current English summaries; originals remain private. |
| Tests | Explanations and expectations use English. Escaped legacy-language input and Unicode-path fixtures deliberately test compatibility. |
| Live example | The supplied English input and the final 18-entry generated plan contain no CJK characters. Original run outputs are retained without post-hoc prose translation. |
| Research archives | Original dataset annotations and historical reports retain their source language, labels, and numerical evidence. English data cards and metadata explain their use. These are not new system outputs. |

## Verification and limits

`remaining_chinese.csv` inventories files containing literal CJK characters. `release_audit.json` separates original datasets from system files. A mechanical scan is not a semantic translation-quality assessment. Legacy strings written as Unicode escapes remain intentional input compatibility rules or test fixtures, rather than English output text.

The live plan-generation example is English. Full live novelty, fidelity, and PDF-based coverage runs were not repeated on this workstation because native PDF processing was blocked by Windows application control. Their translated prompts and output instructions do not constitute a guarantee that every future model response will be English. Verbatim quotations and user-supplied paths can legitimately retain their original language.

## Research data integrity

The 205 original dataset files match the recorded source SHA-256 hashes. Their raw annotation text was not translated in place. One historical plan is a documented privacy derivative that removes private knowledge text; its separate source and release hashes are recorded. English metadata and the demonstration input are derivative views, not extra benchmark samples.

## Behavioral changes

The release preserves identifiers, schema keys, categorical values, and scoring formulas. English applicability and absence-diagnostic patterns were added alongside legacy input handling. Private-memory exports use stable IDs rather than source records or pattern text. Prompt translation can affect model behavior; benchmark equivalence has not been established by this localization pass.
