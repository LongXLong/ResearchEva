# ResearchEva integration

The local API coordinates Idea Novelty, Code Fidelity, and Idea Effectiveness. Each module has independent readiness checks, processes, run history, evidence, and downloads. Rerunning a module creates a new run instead of replacing earlier evidence. Composite scoring is a separate operation over selected module outputs.

## Start the workbench

Follow the [root installation guide](../README.md). On Windows:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\doctor.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\stop.ps1
```

Default loopback addresses are API `127.0.0.1:8010`, local model administration `127.0.0.1:8011`, and workbench `http://127.0.0.1:5174/plan5/`. Run only one API instance against a data directory. The workbench has no account authentication and is intended for local use.

The backend loads trusted `integration/local.env` at startup; existing process variables take precedence. It does not load `.env` files from uploaded archives. Relative `RESEARCH_EVA_DATA` paths resolve against the repository root. Restart the API after changing startup configuration.

## Model connections

1. Add an OpenAI-compatible Chat Completions connection with a name, API root, and key.
2. Fetch its model list or manually enter an exact model ID. Discovery does not establish inference availability.
3. Test the selected model explicitly. Saving settings or polling task status does not invoke inference.
4. Select connections and models separately for each assessment module. New-landscape construction also has a construction-model role.

Connections to the same address may use different keys and have independent catalogs. Manual model IDs survive catalog refreshes. Failed refreshes retain the last successful catalog. Address or key changes invalidate earlier connection tests, and stale refresh responses are discarded. Existing task selections are retained even if a model disappears from the provider catalog.

Explicit selections override service defaults only for that run. The novelty reasoning selection overrides all four step-specific model variables; reuse mode removes construction-model variables. Missing or disabled credentials cause a specific error rather than silent fallback. Drafts can be saved with incomplete materials or settings; one unready module does not block another ready module.

Keys remain in the backend: Windows uses user-bound DPAPI; other platforms use Fernet with a restricted key file. The administration listener accepts trusted origins and requires an administration token for mutations. The main API exposes only read-only connection information. Model snapshots contain names, IDs, sanitized addresses, and roles, not keys. Renaming a connection or rotating a key does not rewrite old snapshots.

## Literature services

Configure OpenAlex, Semantic Scholar, arXiv, or IEEE for new-landscape construction. IEEE requires a key when enabled. Retrieval-source checks distinguish authentication failures, rate limits, empty valid results, and network failures. Clearing a saved credential prevents fallback to an old environment value. Changed settings invalidate prior connectivity checks. A successful check does not guarantee sufficient full-text evidence or successful landscape construction.

## Inputs and modes

| Module/mode | Required materials | Result |
|---|---|---|
| Code Fidelity | Paper PDF and corresponding code | Capability Block judgments and source evidence |
| Idea Effectiveness: plan | Research proposal (`.md`, `.txt`, or structured `.json`) | Structured evaluation plan |
| Idea Effectiveness: paper | Paper PDF | Requirements, reported experiments, and coverage judgments |
| Idea Novelty: reuse | Frozen Research Landscape and paper or idea | Historical matches and novelty assessment |
| Idea Novelty: build | Research area and paper-derived or manually entered seed idea | Constructed landscape and assessment |

Execution mode is disabled in the integrated workbench until an isolated executor is available. Plans are not executed experiments, and paper-mode coverage does not reproduce reported results. Configure private evaluation knowledge as described in [PRIVATE_MEMORY.md](../docs/PRIVATE_MEMORY.md).

For new landscapes, a paper-derived seed must have a unique main contribution. Extraction failures stop construction rather than falling back to manual input. The seed paper is excluded by recognized identity (normalized title/DOI), with exclusions archived; unrecognized title variants can remain. Uploaded and previously validated landscape sources are mutually exclusive.

## Runs and evidence

The default data directory is `integration/data/`. Runs preserve input snapshots, logs, command records, model snapshots, outputs, and manifests. A failed module does not remove completed reports from other modules. Lightweight progress polling uses run IDs and timestamps; detailed projections load separately. Historical selections survive refreshes, and late responses cannot overwrite newer selections.

Useful API routes include `GET /api/runtime/readiness`, `GET /api/evaluations/:id/readiness`, and `GET /api/evaluations/:id/runs/:run`. Consult `research_eva/api.py` for the complete interface. The module entry points are registered by their respective packages, not duplicated by integration.

## Verification

See [current release validation](../docs/VALIDATION.md) and [historical acceptance scope](ACCEPTANCE.md). Offline tests use synthetic fixtures or local endpoints unless explicitly documented otherwise. They do not establish the quality of a real provider's assessment.
