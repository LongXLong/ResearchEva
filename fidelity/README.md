# Code Fidelity Assessment

Assess how a repository implements the capabilities claimed in a paper. Results are organized by Capability Block, with code evidence retrieved and checked at the function level.

## Installation and Usage

Requires Python 3.10 or later. Run from this directory:

```powershell
python -m pip install -e .
$env:OPENAI_API_KEY = "your-api-key"
python -m fidelity_eva --help
python -m fidelity_eva --paper paper.pdf --code-root repository --output output
```

Use `--llm-model` and `--llm-base-url` to configure the model and OpenAI-compatible endpoint; see `--help` for other options. Use a new output directory for each assessment. Supply the paper, repository, and model service in your environment.
