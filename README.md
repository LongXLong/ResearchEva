# ResearchEva

**Is Completing the Workflow Enough? Assessing Automated Research Quality with ResearchEva**

ResearchEva assesses automated research artifacts through Idea Novelty, Code Fidelity, and Idea Effectiveness. The workbench brings together reference-landscape matching, paper–code verification, and knowledge-guided evaluation planning and coverage assessment.

> Release preparation: source comments, prompts, interface text, and documentation are in English. A real English planning run is included below. Historical research annotations remain in their original language to preserve the published evaluation record; see [localization scope](docs/LOCALIZATION_STATUS.md). A code license is pending the owner's decision.

## Workbench and live demonstration

ResearchEva connects assessment setup, independent module runs, and evidence review in one workbench. The following screenshots show the actual interface. The desktop views introduce the system's functions; the live ARIS example then illustrates an executed planning workflow and its generated output. Click a screenshot to inspect it at its original resolution.

**Workflow:** explore the assessment dimensions → configure model connections → select dimensions and materials → inspect runs and outputs → revisit archived tasks.

### 1. Home: three complementary assessment dimensions

The home page introduces Idea Novelty, Code Fidelity, and Idea Effectiveness and provides entry points for creating or continuing an assessment. It makes the three questions explicit: how the contribution relates to prior research, whether code implements the paper's claims, and what validation those claims require.

[![ResearchEva desktop home showing the three assessment dimensions and assessment entry points](docs/screenshots/06-desktop-home.png)](docs/screenshots/06-desktop-home.png)

### 2. Model connections: configure assessment services

The model-connections page separates provider configuration from task materials. Users can select connections and models for fidelity and effectiveness, as well as distinct construction and reasoning roles for novelty. Literature-service settings support reference-landscape construction independently of model credentials. The screenshot shows the read-only view with service defaults and no saved connections; secret values are not displayed.

[![Model connections, per-dimension defaults, and literature-service settings in the read-only view](docs/screenshots/07-model-connections.png)](docs/screenshots/07-model-connections.png)

### 3. Assessment creation: choose dimensions and attach materials

The creation page lets users select the dimensions relevant to an artifact and supply the corresponding paper, research proposal, source code, or frozen Research Landscape. A shared paper is uploaded once. The side panel summarizes selected materials and models, while an existing artifact package can be imported through the alternative entry point. This view shows the configuration stage before dimensions or files have been selected.

[![Assessment creation with independent dimension selection, material inventory, model selection, and package status](docs/screenshots/10-assessment-creation.png)](docs/screenshots/10-assessment-creation.png)

### 4. Assessment workspace: connect inputs, runs, and reports

The workspace entry page outlines the assessment lifecycle: create a task snapshot from the supplied artifacts, run selected modules independently, and inspect the resulting evidence and reports. Each task retains its own inputs, run history, and outputs. The screenshot shows the initial state before a task is selected; populated run and result views appear in the live example below.

[![Initial assessment workspace describing artifact intake, independent module runs, and assessment archives](docs/screenshots/08-workspace-entry.png)](docs/screenshots/08-workspace-entry.png)

### 5. Task center: revisit assessment records

The task center presents saved assessments with their names, identifiers, current stages, and progress. Users can reopen a task to inspect its records and results. The three visible entries are development runs of the ARIS example, rather than three independent benchmark cases. A completed task indicates workflow completion, not a favorable research-quality judgment.

[![Task center with three saved ARIS assessment records and links to their results](docs/screenshots/09-task-center.png)](docs/screenshots/09-task-center.png)

### 6. Live example: follow a run and inspect its plan

The ARIS noisy-label learning demonstration used `deepseek-flash` and generated **18 experiment entries: 8 main, 4 ablation, and 6 supplementary**. The running view exposes the active stage and model; the result view groups proposed experiments by type and provides report downloads.

<table>
<tr><td width="50%"><strong>Run in progress</strong><br>Follow the active stage, model, and run state.<br><a href="docs/screenshots/03-running.jpg"><img src="docs/screenshots/03-running.jpg" alt="ARIS planning run in progress" width="100%"></a></td><td width="50%"><strong>Completed plan</strong><br>Inspect experiment groups and download the original output.<br><a href="docs/screenshots/04-plan-overview.jpg"><img src="docs/screenshots/04-plan-overview.jpg" alt="Completed English evaluation plan with 18 entries" width="100%"></a></td></tr>
</table>

Expanding an experiment reveals its validation objective, metrics, controls, and procedure. This connects the plan summary to actionable details that a researcher can review before implementation.

<a href="docs/screenshots/05-experiment-detail.jpg"><img src="docs/screenshots/05-experiment-detail.jpg" alt="Expanded English experiment with metrics, controls, and procedure" width="580"></a>

This was **plan generation only**: no experiments were executed and no N, F, or E score was produced. The final plan leaves claim C005 without an assigned experiment. See the [case walkthrough](docs/DEMO_GUIDE.md), [English plan](docs/demo/aris-noisy-label/evaluation_plan.md), and [structured output](docs/demo/aris-noisy-label/evaluation_plan.json) for the actual result and its limits.

<details>
<summary>Additional views: home and assessment dimensions at a narrow viewport</summary>

The workbench also presents its navigation and assessment cards in a stacked layout at a narrow viewport. These supplementary captures show the same functions introduced in the desktop overview.

<table>
<tr><td width="50%"><a href="docs/screenshots/01-workbench.jpg"><img src="docs/screenshots/01-workbench.jpg" alt="ResearchEva home at a narrow viewport" width="100%"></a></td><td width="50%"><a href="docs/screenshots/02-assessment-dimensions.jpg"><img src="docs/screenshots/02-assessment-dimensions.jpg" alt="Three assessment dimension cards in a stacked layout" width="100%"></a></td></tr>
</table>

</details>

## Repository layout

```text
frontend/       Browser workbench
integration/    Local API, task management, model connections, and scoring
novelty/        Idea Novelty module
fidelity/       Code Fidelity module
validity/       Idea Effectiveness module
scripts/        Installation, startup, and diagnostic scripts
datasets/       Reference data and archived assessment outputs
docs/           Data cards, localization status, and publication notes
```

## Quick start

The author's private evaluation knowledge is no longer included in this package. Before using Idea Effectiveness, configure your own knowledge store as described in [private knowledge setup](docs/PRIVATE_MEMORY.md). For screenshots and an actual model run, see the [feature and case walkthrough](docs/DEMO_GUIDE.md).

Use Python 3.12 and Node.js 22.12 or newer. Install from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements-constraints.txt -e .\fidelity -e .\validity -e .\novelty -e .\integration
npm.cmd ci --prefix frontend --no-audit --no-fund
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Open <http://127.0.0.1:5174/plan5/>. The main API uses port 8010; local model administration uses port 8011. Services bind to loopback by default. Windows setup, startup, shutdown, and diagnostic messages are in English.

For manual startup, activate the environment, run the API, and start the frontend in another terminal:

```bash
python -m uvicorn research_eva.api:app --host 127.0.0.1 --port 8010
npm run dev --prefix frontend
```

On Linux/macOS, create the environment with `python3 -m venv .venv`, activate it with `source .venv/bin/activate`, and use the same pip installation with forward-slash package paths. These platform commands are provided for setup; this preparation run tested the interface on Windows only.

Configure your model connections in the interface. Saving a connection or polling task status does not invoke model inference. Explicit connection tests and assessment runs can call the configured provider. Do not commit API keys or local settings. The example environment files describe optional configuration; runtime data is stored under `integration/data/` and is excluded by `.gitignore`.

To stop services started by the Windows launcher:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\stop.ps1
```

The launcher refuses to stop active assessment jobs unless explicitly forced. Keep completed runs and their source snapshots together.

## Assessment modes

- **Idea Novelty:** assess a paper or research idea against a frozen Research Landscape, or build a new reference landscape first.
- **Code Fidelity:** inspect whether the supplied source implements paper claims, retaining judgments and source evidence.
- **Idea Effectiveness:** generate an evaluation plan or check reported experiments against validation requirements. Coverage is not a performance-gain estimate.

The integrated script-execution mode is disabled because an isolated executor has not been established. An evaluation plan is not an executed experiment, and paper-based coverage does not independently reproduce the reported results.

## Evaluation data

See [datasets](datasets/README.md) for Dataset A, Dataset B, Dataset C, the AAAR-1.0 comparison subset, and real-artifact outputs. Duplicate exports are excluded. Dataset C contains 1,683 new experiments and six prior-work review records; the latter do not enter the coverage denominator.

Some raw inputs and per-item predictions needed to reproduce the paper are not present in the supplied bundle. Each data card states these limits. The preparation process did not invent missing labels, reconstruct predictions from aggregate scores, or rerun the reported experiments.

## Validation and known limits

Run `npm run build --prefix frontend` for the frontend build. Offline browser-utility checks are available under `frontend/verification/`. Publication checks and actual local results are recorded in `docs/VALIDATION.md` and `docs/release_audit.json` when present.

On the preparation computer, Windows application control prevented the native PDF parser DLL from loading. The web interface can run, but complete PDF-input assessments were not verified on that machine. `requirements-constraints.txt` records the PDF-library versions selected for this preview; it is not a full environment lock.

## License and attribution

A code license is **pending the repository owner's decision**; no MIT or Apache-2.0 grant is implied. See [license status](LICENSE_PENDING.md). Third-party papers, excerpts, and benchmark data retain their own rights; see [data rights](docs/DATA_RIGHTS.md). This package is prepared for repository review and upload, not a claim that every included third-party record has a verified redistribution license.
