# Idea Effectiveness Assessment

Given a paper or research proposal, the module routes its domain, retrieves two layers of evaluation knowledge, independently generates an evaluation plan, and checks coverage by the experiments reported in the paper. An optional execution workflow can plan, generate, and run validation scripts when a repository is supplied; this is separate from plan generation and coverage assessment.

## Directory Structure

- `src/effectiveness_eva/`: module source
  - `cli.py`: command-line entry point
  - `paper_*.py`, `plan_alignment.py`: paper workflow, including material preparation, idea extraction, plan generation, and comparison with reported experiments
  - `core/`: shared model client, pipeline, working memory, and sandbox utilities
  - `stages/`: 13 stages
    - `phase0_to_plan`: plan generation
    - `phase1` through `phase6`: repository inspection
    - `phase7` through `phase12`: script planning, generation, execution, diagnosis, repair, and result extraction
- `long_term_memory/`: configuration documentation; private knowledge is loaded from an encrypted vector store (see `../docs/PRIVATE_MEMORY.md`)
  - `taxonomy.json`: domain taxonomy used for routing, inside the private store
  - `claim_kb_split/`: domain-specific Claim Memory, inside the private store
  - `layer2_evaluation_schema/`: evaluation dimensions, contribution patterns (`contribution_patterns.json`), and domain profiles (`domain_profiles.json`), inside the private store

## Installation

Requires Python 3.10 or later. The original module was exercised on Python 3.11.

```bash
python3 -m pip install -e .
```

Install in editable mode (`-e`), or run from this directory with `PYTHONPATH=src`. Configure your own private knowledge store before planning; the public release does not contain the private knowledge corpus.

## Configuration

```bash
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`, and optionally set `OPENAI_BASE_URL` and `EFFECTIVENESS_MODEL`. Configure the private memory store as described in `../docs/PRIVATE_MEMORY.md`.

## Usage

Paper input (PDF):

```bash
effectiveness-eva --paper path/to/paper.pdf --output output/effectiveness
```

Research proposal and repository:

```bash
effectiveness-eva --proposal path/to/proposal.md --code-root path/to/code --output output/effectiveness
```

Common options:

- `--plan-only`: generate an evaluation plan without `--code-root`
- `--no-llm`: run deterministic stages without model calls
- `--model`, `--base-url`: override model and endpoint environment variables
- `--start-from`, `--stop-after`, `--phase`: select pipeline stages
- `--resume`: reuse completed, compatible results
- `--sandbox-type subprocess|docker`: choose the script execution backend
- `--no-proxy`: ignore environment and system proxy settings

See `effectiveness-eva --help` for all options.
