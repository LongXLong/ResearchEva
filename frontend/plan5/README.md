# Workbench behavior

## Task creation

1. Select fidelity, effectiveness, and/or novelty. Each dimension expands its modes, model selection, and input fields.
2. A paper is shared across the task. Replacing its content requires confirmation for affected dimensions, even when its filename is unchanged.
3. Deselecting a dimension or changing modes retains selected files. Remove unused files before uploading the package to the local service.
4. Source inputs support ZIP archives or browser folder selection. Relative paths are retained. Dependency/cache directories are excluded by exact component name; similarly named source directories remain. Limits are 20,000 entries and 1 GiB expanded size.
5. Invalid paths, empty source folders, corrupt archives, and ambiguous roots produce explicit errors. Existing materials are replaced only after successful reading and validation.
6. Importing an existing package uses the same server scan. It preserves selected dimensions, modes, and local files. Multiple candidate roots require explicit selection.
7. Idea-only novelty assessment can package entered problem/solution text as `idea/research_idea.md` without a paper file.
8. Materials are marked uploaded only after the server receives and scans the package.
9. Frozen landscapes accept ZIP or folder input. A complete landscape directory contains `problem_taxonomy.json`, `solution_taxonomy.json`, and `contribution_edges.json`. Multiple complete landscapes require a selection.

## Model connections

Connections have a name, base URL, API format, key, and enabled state. An empty key during editing retains the previous key. Catalog retrieval, manual model registration, and connection testing are separate actions. Saving, reading, and routine polling do not invoke model inference.

Model identifiers retain case and provider prefixes. A failed refresh retains the previous successful catalog. Changing the URL or key invalidates earlier test results and marks the catalog stale. Manually registered identifiers survive catalog refreshes. Switching task connections clears the previous model selection and requires confirmation.

Administration is available only on the loopback admin service, normally port 8011. Write operations require an admin token held in page memory. Read-only remote users cannot edit shared keys. Keys are not returned to the browser or stored in task snapshots.

Defaults apply to new tasks. Existing runs retain their input and model snapshots. Reusing a landscape requires a reasoning model. Building a new landscape also requires a construction model.

## Results and scope

Each module retains its own run history, original findings, and evidence. Composite scoring operates on explicitly selected archived source runs. Formal and provisional scores are displayed separately; routine polling does not trigger scoring model calls.

In Idea Effectiveness, select **Generate evaluation plan** and enable **Offline preview** to use the bundled vectors without provider credentials. This produces a deterministic sample plan. Leave the checkbox off for a model-backed plan. Paper coverage compares reported experiments with generated validation requirements and does not independently execute the reported experiments.

Interface text uses English, and backend prompts request English generated prose. The renderer preserves user materials, verbatim quotations, and archived reports as stored. It does not silently translate historical evidence.

## Interface modules

- `composer.js`: input selection, task creation, and configuration.
- `model-settings.js`: connections, model catalogs, and literature settings.
- `modules.js`: module details and composite-score views.
- `zip.js`: archive parsing, folder ingestion, path validation, and packaging.
- `api.js`: main and local-admin requests.
