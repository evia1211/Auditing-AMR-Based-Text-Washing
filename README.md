# Auditing Text Washing for Source Anonymity

An NLP research project investigating whether text rewriting can conceal source identity while preserving semantic meaning.

NYU — CSCI-GA 2590: Natural Language Processing

## Research Question

Can text washing reduce an attacker's ability to identify the original source while preserving the factual and semantic content of the input?

## Project Architecture

The project consists of three main components:

- Washer: Transforms input text while attempting to preserve meaning.
- Attacker: Attempts to identify the original source from washed text.
- Evaluation: Measures semantic preservation and source-identification accuracy.

## Washer Implementations

Three washer configurations are currently implemented:

| Configuration | Description |
|---|---|
| Direct paraphrasing | Conventional pretrained paraphrasing baseline |
| Source-assisted facts-only | Reconstructs text using extracted facts and the original input |
| Strict facts-only | Reconstructs text using only extracted facts |

See [Washer Documentation](docs/WASHER_README.md) for architecture details, usage instructions, and development results.

## Repository Structure

```text
src/
    washer/          Core washer implementations
    distillation/    Reserved for future experiments

scripts/
    evaluation/      Experimental evaluation scripts
    analysis/        Metrics and failure analysis

tests/               Washer and integration tests

experiments/
    datasets/        Development datasets
    results/         Experimental outputs and summaries

data/
    evaluation/      Preliminary evaluation data

docs/                Technical documentation
```

## Installation

Create a Python virtual environment and install the dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

Activate the virtual environment before installing dependencies or running experiments.

A CUDA-compatible PyTorch installation is recommended for GPU execution.

Pretrained models are downloaded automatically during initialization.

## Quick Start

```python
from src.washer import create_washer

washer = create_washer("direct")

result = washer.rewrite(
    "The library extended its opening hours until 9 PM."
)

print(result)
```

## Development Results

| Configuration | Lexical Preservation | NLI Equivalence |
|---|---:|---:|
| Direct baseline | 81.94% | 92.86% |
| Facts-only V1 | 91.32% | 94.29% |
| Source-assisted V2 | 96.53% | 91.43% |
| Strict facts-only V2 | 92.71% | 80.00% |
| Source-assisted V3 | 94.79% | 95.71% |
| Strict facts-only V3 | 93.06% | 92.86% |

These results are based on a 70-example development dataset. They do not establish source anonymity or independent held-out performance.

## Running Tests

Run commands from the repository root.

```bash
python -m tests.test_washer_integration
```

## Running Evaluation

```bash
python -m scripts.evaluation.evaluate_semantics
python -m scripts.analysis.analyze_semantic_failures
python -m scripts.analysis.compare_development_results
```

## Project Status

- Direct paraphrasing baseline: Complete
- Facts-only washer development: Complete
- Development dataset: Complete
- Lexical and semantic evaluation: Complete
- Washer integration testing: Complete
- Source-choice game: Pending
- Source-identification attacker: Pending
- Source-session experiments: Pending
- Final privacy-utility analysis: Pending

## Contributors

- Eric Via — Washer architecture, development evaluation, and integration.
- LJ Brown — Source-identification games and attacker evaluation.

## Limitations

Automated lexical and semantic evaluation methods may incorrectly accept or reject rewritten text. Source anonymity must be evaluated separately through controlled source-identification experiments.