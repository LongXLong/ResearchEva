# Idea Novelty Assessment

The module retrieves and screens literature for a research idea, then constructs a problem tree, a solution tree, and paper contribution edges, collectively forming a Research Landscape. It compares a candidate idea or paper against this landscape and generates novelty judgments and reports.

## Directory Structure

- `src/novelty_eva/`: module source
  - `cli.py`: command-line entry point
  - `research/`: retrieval scope (`ScopeCard`), multiple-source retrieval, metadata enrichment, full-text download/parsing, and evidence packages
  - `taxonomy/`: screening, contribution extraction, tree construction, quality audits, scope review, matching, and novelty assessment
  - `services/`: orchestration of landscape construction and assessment
  - `llm/`: OpenAI-compatible client and task-specific model routing
  - `schemas/`, `storage/`, `utils/`, `reporting.py`: data structures, atomic storage, utilities, and reporting

## Installation

Requires Python 3.10 or later. The original module was exercised on Python 3.11.

```bash
python3 -m pip install -e .
```

## Configuration

```bash
cp .env.example .env
```

- Construction tasks (scope, query planning, screening, contribution extraction, and leaf assignment) use `NOVELTY_QWEN_*`; the default endpoint is local `http://127.0.0.1:18000/v1` with model `qwen3-30b`.
- Taxonomy design/audit, semantic matching, and relation verification use `OPENAI_*`; override individual tasks with `NOVELTY_*_MODEL`.
- Literature retrieval accesses OpenAlex, Semantic Scholar, arXiv, and IEEE over the network. IEEE requires `IEEE_API_KEY`.

## Idea Input

```json
{"idea_id": "example", "title": "Research title", "problem_text": "Problem to address", "solution_text": "Proposed method"}
```

## Usage

Retrieve, screen, construct, and assess in one workflow:

```bash
novelty-eva auto-research --idea idea.json --runs-dir runs --domain 'Research area'
```

Construct in stages to add manually collected candidates:

```bash
novelty-eva collect-corpus --idea idea.json --runs-dir runs --domain 'Research area'
novelty-eva prepare-space --collection-dir runs/corpus_collection_TIMESTAMP --manual-corpus-csv manual_candidates.csv
novelty-eva screen-space --collection-dir runs/corpus_collection_TIMESTAMP
novelty-eva build-space --collection-dir runs/corpus_collection_TIMESTAMP
```

- Use the `collection_dir` returned by `collect-corpus` in subsequent commands.
- A manual candidate CSV needs at least `record_id`, `title`, `abstract`, and `source`. Omit `--manual-corpus-csv` when no manual candidates are supplied.
- Pause construction with `pause-space` and continue with `build-space --resume`. `--rebuild-taxonomy` reuses downloaded full text and extracted contributions, rebuilding only the taxonomy.

Assess an idea or paper against an existing landscape:

```bash
novelty-eva evaluate-space --space-dir runs/corpus_collection_TIMESTAMP/space --idea idea.json --output-dir output/novelty
novelty-eva evaluate-space --space-dir runs/corpus_collection_TIMESTAMP/space --paper paper.pdf --output-dir output/novelty
```

Validate tree and contribution-edge integrity:

```bash
novelty-eva validate-space --space-dir runs/corpus_collection_TIMESTAMP/space
```

See `novelty-eva --help` for all commands and options.
