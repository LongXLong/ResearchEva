# Idea Effectiveness

ResearchEva designs experiments to test a research idea. Given a paper, it also compares the proposed checks with experiments reported by the authors. A coverage judgment indicates what the paper tested. It does not establish that the method improved performance. This module never runs the submitted code.

## Try a proposal offline

Run these commands from the repository root with Python 3.10 or later in an activated virtual environment. Skip installation if you have already installed the full application.

```bash
python -m pip install -c requirements-constraints.txt -e ./validity
python -m effectiveness_eva.cli --proposal datasets/real_artifacts/aris_proposal.json --plan-only --no-llm --output output/aris-preview
```

Open `output/aris-preview/to_plan/evaluation_plan.md`. The preview preserves the supplied claims and suggests checks using a general domain and the top three retrieved facets. It requires no network connection after installation. The preview uses a rule-based template and does not assess the paper.

## Generate a plan or assess a paper

Set `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `EFFECTIVENESS_MODEL` for a model that accepts OpenAI-compatible chat requests and structured JSON output. Use environment variables or a local `.env` file. The model service receives the supplied research material, including paper text in paper mode. Keep credentials and generated output directories private.

```bash
python -m effectiveness_eva.cli --proposal datasets/real_artifacts/aris_proposal.json --plan-only --output output/aris-plan
python -m effectiveness_eva.cli --paper path/to/paper.pdf --output output/paper
```

- **Proposal mode** accepts text, Markdown or JSON. The planner selects a research domain and relevant validation facets, designs experiments and links them to claims. Read the Markdown plan or inspect `to_plan/evaluation_plan.json` for the generated design and vector references.
- **Paper mode** requires a PDF with extractable text. ResearchEva generates a plan from the extracted idea and separately identifies the authors’ reported experiments. It checks each requirement against the paper for agreement on the claim, objective, experimental factors and procedure. Open `report.md` for citations or inspect `assessment.json` for individual judgments. Use a fresh output directory for each paper. Add `--resume` to reuse compatible checkpoints.

## What the vectors contain

The four files in [long_term_memory](long_term_memory/) contain only numeric vectors. Each row has 15 little-endian float32 values in the order of `EVALUATION_DIMENSIONS` in [contracts.py](src/effectiveness_eva/core/contracts.py). Each coordinate describes a broad validation facet such as robustness or scalability.

| File | Rows | Source and purpose |
| --- | ---: | --- |
| `claims.f32` | 42 | Domain-level weights pooled from 347 claim records guide retrieval. |
| `profiles.f32` | 42 | Domain profiles prioritize common validation criteria. |
| `patterns.f32` | 14 | Contribution types suggest complementary checks. |
| `facets.f32` | 15 | Pairs of schema records describe the relatedness of validation facets. |

We grouped source cues by facet, applied logarithmic weighting, pooled normalized contributions within each group and coarsened the weights before final normalization. The public files omit source sentences, individual records, token vocabularies and keys. Aggregate weights remain visible. This representation loses details such as named benchmarks and individual study protocols. Results can therefore differ from experiments that used the full knowledge base.

[Retrieval](src/effectiveness_eva/core/vector_memory.py) combines direct English query cues with similarity to the facet vectors and a mixture of domain-specific and general claim weights. A configured model selects applicable facets from the ranked candidates and uses the domain profile and contribution patterns when planning. The JSON trace records selected facet identifiers. These identifiers refer to validation criteria.
