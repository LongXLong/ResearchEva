# ResearchEva

**ResearchEva: Evidence-Grounded Evaluation of Automated Scientific Research**

[Overview](#overview) · [System walkthrough](#system-walkthrough) · [Repository structure](#repository-structure) · [Running ResearchEva](#running-researcheva)

## Overview

ResearchEva helps reviewers trace a research claim from the idea to its implementation and experimental support. It accepts a paper, a research proposal, or a package of research artifacts. Each assessment records the inputs, findings, and evidence for the selected dimensions.

| Dimension | Question | Evidence to inspect |
| --- | --- | --- |
| **Idea Novelty** | How does the contribution differ from prior work? | Matching problems, solutions, and links in a selected Research Landscape |
| **Code Fidelity** | Does the submitted code implement the capabilities claimed in the paper? | Capability Blocks, functional claims, source locations, and unresolved discrepancies |
| **Idea Effectiveness** | What evidence would support the claims, and what has the paper tested? | Proposed experiments or a comparison of validation requirements with reported experiments |

Novelty depends on the available literature. Code Fidelity examines the submitted source snapshot. Idea Effectiveness plans experiments and checks reported coverage. It does not execute uploaded code or independently reproduce experimental results.

## System walkthrough

**Start or resume an assessment.** Select any combination of dimensions. The workspace requests the corresponding inputs and lets you reuse a paper across dimensions.

[![ResearchEva home page with the three assessment dimensions](docs/screenshots/home.png)](docs/screenshots/home.png)

### A guided example with noisy labels

The [ARIS proposal](datasets/real_artifacts/aris_proposal.json) asks whether a method can recover structured label noise and improve classification under a fixed training budget. The following screenshots show a local **Offline preview** of this proposal. You can [run the example without an API key](#try-the-offline-preview).

<table>
  <tr>
    <th width="50%">1. Select the proposal</th>
    <th width="50%">2. Inspect a proposed comparison</th>
  </tr>
  <tr>
    <td valign="top">
      <a href="docs/screenshots/configuration.png"><img src="docs/screenshots/configuration.png" alt="Offline preview selected with the ARIS proposal attached" width="100%"></a>
      <p>Choose Idea Effectiveness and attach the proposal. The readiness check confirms which materials are available.</p>
    </td>
    <td valign="top">
      <a href="docs/screenshots/plan-detail.png"><img src="docs/screenshots/plan-detail.png" alt="The first planned comparison and its proposed metrics" width="100%"></a>
      <p>Expand an experiment to inspect its objective and proposed metrics. This comparison calls for the same tasks and data splits across methods.</p>
    </td>
  </tr>
</table>

**Review and export the plan.** This run produced two main experiments, one ablation, and two supplementary experiments. The workspace keeps earlier runs and offers both a readable report and structured JSON. The progress indicator tracks completion of the planning task. It is not a research quality score.

[![Completed ARIS planning preview, experiment counts, report links, and run history](docs/screenshots/workspace.png)](docs/screenshots/workspace.png)

<details>
<summary><strong>Task center and model connections</strong> · View two more screens</summary>

**Task center.** Reopen a saved assessment to inspect its inputs, run history, and reports.

[![Task center with a completed ARIS task](docs/screenshots/tasks.png)](docs/screenshots/tasks.png)

**Model connections.** Configure an OpenAI-compatible service locally and select model defaults for each dimension. Novelty can use separate models for landscape construction and reasoning.

[![Local model connection setup and defaults by assessment dimension](docs/screenshots/models.png)](docs/screenshots/models.png)

</details>

## Repository structure

| Path | Contents |
| --- | --- |
| [`frontend/`](frontend/README.md) | Browser workbench, task setup, evidence views, and report downloads |
| [`integration/`](integration/README.md) | FastAPI service, task storage, model connections, module coordination, and scoring |
| [`novelty/`](novelty/README.md) | Research Landscape construction and contribution matching |
| [`fidelity/`](fidelity/README.md) | Claim extraction and verification against source code |
| [`validity/`](validity/README.md) | Evaluation planning and coverage assessment |
| [`validity/long_term_memory/`](validity/long_term_memory/) | Four binary float32 matrices for local retrieval |
| [`datasets/`](datasets/README.md) | Paper data, reference annotations, recorded scores, and the ARIS example |
| [`scripts/`](scripts/) | Windows setup, diagnostics, startup, and shutdown |
| [`docs/screenshots/`](docs/screenshots/) | Workbench screenshots for the system walkthrough |

**Scope of this release.** The [data guide](datasets/README.md) identifies each collection and its unit of analysis. The release excludes paper-specific batch runners, experimental perturbation scripts, and duplicate exports. The [public memory](validity/README.md#what-the-vectors-contain) stores aggregate weights for validation criteria. The source records are private. Aggregation loses detail, so new assessments may differ from those reported in the paper. English translations of annotations are derivative data.

## Running ResearchEva

Use **Python 3.12 or 3.13**, **Node.js 22.12+** and npm. The Windows workflow was checked with Python 3.13 and Node.js 24. Install dependencies from the repository root. An internet connection is required for the initial dependency download.

### Windows

Run in PowerShell from the project root.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\doctor.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Open [the workbench](http://127.0.0.1:5174/plan5/) if the browser does not open automatically. The launcher starts the web interface on port 5174, the API on 8010, and local model administration on 8011. A **CONFIGURE** message about an unconfigured provider is expected before adding a model. A **BLOCKED** message identifies a failed prerequisite.

To stop the services launched by the script, run

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\stop.ps1
```

<details>
<summary><strong>Manual startup on macOS or Linux</strong></summary>

Use two terminals in the repository root. In the first, install and start the backend.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-constraints.txt -e ./fidelity -e ./validity -e ./novelty -e ./integration
python -m uvicorn research_eva.api:app --host 127.0.0.1 --port 8010
```

In the second, start the web interface.

```bash
cd frontend
npm ci --no-audit --no-fund
npm run dev
```

Open [the workbench](http://127.0.0.1:5174/plan5/). Stop each process with Ctrl+C. The manual commands assume a compatible Python environment and were not tested on macOS or Linux for this release.

</details>

### Try the offline preview

1. Click **Create assessment** and select only **Idea Effectiveness**.
2. Choose **Generate evaluation plan** and check **Offline preview**.
3. Select [`datasets/real_artifacts/aris_proposal.json`](datasets/real_artifacts/aris_proposal.json). Optionally name the task.
4. Click **Start ready dimensions**. Open the plan in **Assessment workspace** and expand an experiment. Use **Download structured plan** to inspect the JSON.

The preview uses the bundled vectors and a deterministic template. It requires no credentials after installation. It illustrates the workflow and does not reproduce a model-backed assessment.

### Run a model-backed assessment

1. In **Model connections**, add an OpenAI-compatible endpoint, enter your own credentials, and select an available model. Use a model that accepts the requested structured outputs. Test the connection before starting a task.
2. Choose the dimensions, supply their materials, and leave **Offline preview** unchecked. A proposal plan accepts Markdown, text, or JSON. Paper-based assessment needs a PDF with extractable text. Code Fidelity also needs the corresponding source folder or ZIP.
3. For Idea Novelty, reuse a [frozen Research Landscape](datasets/dataset_a/README.md) with a paper or idea. To build one, configure the literature services and construction model first.
4. Start the ready dimensions. Review source evidence, coverage judgments, and unresolved items before interpreting scores. See [inputs and model roles](integration/MODULES_AND_MODELS.md) for configuration details.

**Local data and privacy.** The model provider receives the materials needed for inference. Literature retrieval can contact external services. Remove unused files from the package before uploading. Use only materials you are authorized to share. Local tasks, logs, and credentials are stored under `integration/data/` by default. Keep that directory and `integration/local.env` out of submissions. No provider keys are included.

[Code license status](LICENSE_PENDING.md) · [Data attribution](datasets/README.md#data-attribution)
