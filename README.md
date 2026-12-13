# Auditing Text Washing for Source Anonymity

An NLP research project investigating whether text rewriting can conceal source identity while preserving semantic meaning.

NYU - CSCI-GA 2590: Natural Language Processing

## Research Question

Can text washing reduce an attacker's ability to identify the original source while preserving the factual and semantic content of the input?

We investigate both single-text and repeated-release source-identification settings.

## Main Findings

- Direct paraphrasing provides the strongest observed source anonymity among the evaluated washing methods.
- Extracting facts before rewriting does not necessarily reduce source leakage.
- Source-identification accuracy can increase substantially across repeated releases.
- Different washing architectures exhibit different semantic failure patterns.
- High semantic preservation does not guarantee source anonymity.

## Project Architecture

The project consists of four main components:

- Washer: Rewrites input text while attempting to preserve meaning.
- Source-choice game: Constructs balanced identification trials from semantically equivalent candidate texts.
- Attacker: Attempts to identify the original source from released text.
- Evaluation: Measures semantic preservation, source leakage, and repeated-release performance.

## Washer Implementations

| Configuration | Description |
|---|---|
| No washing | Unmodified input control |
| Direct paraphrasing | Conventional pretrained paraphrasing |
| Source-assisted | Reconstructs text using extracted facts and the original input |
| Strict facts-only | Reconstructs text using only extracted facts |

### Models

- Direct washer: humarin/chatgpt_paraphraser_on_T5_base
- Fact extractor: Qwen/Qwen2.5-1.5B-Instruct
- Facts-only writer: Qwen/Qwen2.5-1.5B-Instruct
- Semantic evaluator: cross-encoder/nli-deberta-v3-base

See [Washer Documentation](docs/WASHER_README.md) for architecture details and development results.

## Source Identification Attackers

Three complementary attackers are evaluated:

1. Similarity attacker: Combines character-level and word-level similarity.
2. Model-based attacker: Uses an instruction-tuned language model to identify the original candidate.
3. Surrogate likelihood attacker: Compares conditional log-likelihood scores under a rewriting model.

The likelihood attacker uses a surrogate model rather than the actual washer's conditional distribution.

## Experimental Datasets

| Dataset | Size | Purpose |
|---|---:|---|
| Development | 70 examples | Washer development and semantic evaluation |
| Pilot | 80 candidate pairs | Preliminary source-identification experiments |
| Final | 76 admitted candidate pairs | Final source-identification evaluation |

The final dataset contains ten semantic categories:

- Basic facts
- Quantities
- Numerical ranges
- Negation
- Temporal relationships
- Entity relationships
- Causal relationships
- Conditional statements
- Uncertainty
- Paragraph-level content

Of 80 constructed final candidate pairs, 76 passed bidirectional semantic admission checks.

## Final Experimental Results

The final source-choice experiment contains 152 balanced trials per configuration.

| Configuration | Similarity | Model-based | Likelihood | NLI Preservation |
|---|---:|---:|---:|---:|
| No washing | 100.00% | 90.79% | 94.08% | 100.00% |
| Direct | 40.79% | 53.95% | 58.55% | 95.39% |
| Source-assisted | 82.89% | 63.82% | 94.74% | 95.39% |
| Strict facts-only | 74.34% | 60.53% | 86.18% | 94.74% |

Random guessing corresponds to 50% accuracy.

Below-chance accuracy can also indicate source leakage because an attacker may invert its predictions.

We therefore measure maximum observed attacker advantage as the largest absolute deviation from 50% accuracy across the evaluated attackers.

| Configuration | Maximum Observed Advantage |
|---|---:|
| No washing | 50.00 pp |
| Direct | 9.21 pp |
| Source-assisted | 44.74 pp |
| Strict facts-only | 36.18 pp |

Direct paraphrasing exhibits the lowest observed maximum attacker advantage while retaining the same measured semantic preservation rate as source-assisted rewriting.

These results do not establish a formal anonymity guarantee.

## Repeated-Release Experiments

Session sizes of 1, 2, 4, 8, and 16 texts are evaluated using 1,000 simulated sessions per configuration, attacker, and session size.

### Surrogate Likelihood Attacker

| Configuration | 1 Text | 2 Texts | 4 Texts | 8 Texts | 16 Texts |
|---|---:|---:|---:|---:|---:|
| No washing | 94.1% | 97.6% | 99.8% | 100.0% | 100.0% |
| Direct | 59.5% | 60.5% | 70.6% | 76.2% | 82.9% |
| Source-assisted | 94.9% | 99.1% | 100.0% | 100.0% | 100.0% |
| Strict facts-only | 86.5% | 95.6% | 99.1% | 99.8% | 100.0% |

Repeated releases expose additional source information even when individual releases appear relatively difficult to identify.

Sessions are simulated from cached releases and are not independent real-world authorship experiments.

## Statistical Analysis

The final analysis includes:

- Pair-level bootstrap confidence intervals using 10,000 repetitions.
- Paired comparisons of absolute attacker advantage.
- Paired comparisons of semantic preservation.
- Category-level source identification and semantic preservation.
- Qualitative review of NLI-flagged semantic failures.

Bootstrap intervals are exploratory and are not adjusted for multiple comparisons.

## Semantic Failure Analysis

The final experiment produced 22 NLI-flagged semantic failures:

| Configuration | Flagged Outputs |
|---|---:|
| Direct | 7 |
| Source-assisted | 7 |
| Strict facts-only | 8 |

Observed failure patterns include:

- Direct: Entity relationships and semantic role distortion.
- Source-assisted: Temporal ordering reversals.
- Strict facts-only: Attribution loss and uncertainty distortion.

An AI-assisted qualitative review classified 17 outputs as genuine failures, 3 as likely false rejections, and 2 as borderline cases.

The original NLI measurements remain the primary quantitative preservation results.

## Repository Structure

```text
src/
    washer/          Washer implementations
    attacker/        Source identification attackers
    game/            Source-choice and session games
    evaluation/      Evaluation metrics
    distillation/    Reserved for future experiments

scripts/
    evaluation/      Experiment runners
    analysis/        Statistical analysis and visualization

tests/               Implementation and integration tests

experiments/
    datasets/        Experimental datasets
    results/         Experimental outputs and summaries
    figures/         Final experimental figures

data/
    evaluation/      Preliminary evaluation data

docs/                Technical documentation
```

## Installation

The experiments were developed using Python 3.12 and a CUDA-enabled PyTorch environment.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The requirements file records the development environment, including CUDA-specific PyTorch versions. Depending on the platform, PyTorch may need to be installed separately using the appropriate package index.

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

## Reproducing Final Experiments

Run all commands from the repository root.

### Dataset Construction and Admission

```bash
python -m scripts.evaluation.create_final_candidate_pairs
python -m scripts.evaluation.run_final_admission
```

### Source-Choice Evaluation

```bash
python -m scripts.evaluation.run_source_choice --dataset experiments/datasets/final/admitted_pairs.json --washer all --seed 42 --output experiments/results/final_source_choice_similarity.json
```

### Additional Attackers

```bash
python -m scripts.evaluation.run_model_attack --input experiments/results/final_source_choice_similarity.json --output experiments/results/final_source_choice_model.json

python -m scripts.evaluation.run_likelihood_attack --input experiments/results/final_source_choice_similarity.json --output experiments/results/final_source_choice_likelihood.json
```

### Repeated-Release Evaluation

```bash
python -m scripts.evaluation.run_source_session --input experiments/results/final_source_choice_similarity.json --output experiments/results/final_session_similarity.json --sizes 1 2 4 8 16 --repetitions 1000

python -m scripts.evaluation.run_source_session --input experiments/results/final_source_choice_model.json --output experiments/results/final_session_model.json --sizes 1 2 4 8 16 --repetitions 1000

python -m scripts.evaluation.run_source_session --input experiments/results/final_source_choice_likelihood.json --output experiments/results/final_session_likelihood.json --sizes 1 2 4 8 16 --repetitions 1000
```

### Analysis and Visualization

```bash
python -m scripts.analysis.compare_source_experiments
python -m scripts.analysis.bootstrap_source_results
python -m scripts.analysis.analyze_source_categories
python -m scripts.analysis.generate_figures
```

## Final Figures

Figures are available in PNG and PDF formats under `experiments/figures/`.

1. Source identification accuracy across attackers.
2. Attacker accuracy with bootstrap confidence intervals.
3. Privacy-preservation trade-off.
4. Source identification across multiple releases.
5. Semantic preservation across multiple releases.
6. Semantic failure rates by category.

## Development Results

| Configuration | Lexical Preservation | NLI Equivalence |
|---|---:|---:|
| Direct baseline | 81.94% | 92.86% |
| Facts-only V1 | 91.32% | 94.29% |
| Source-assisted V2 | 96.53% | 91.43% |
| Strict facts-only V2 | 92.71% | 80.00% |
| Source-assisted V3 | 94.79% | 95.71% |
| Strict facts-only V3 | 93.06% | 92.86% |

These results are based on a separate 70-example development dataset and should not be confused with the final source-choice results.

## Limitations

- The candidate datasets are synthetic and relatively small.
- Automated NLI evaluation can incorrectly accept or reject rewritten text.
- The qualitative review is AI-assisted rather than independent human annotation.
- The evaluated attackers do not establish an upper bound on possible source leakage.
- The likelihood attacker uses a surrogate rewriting model.
- Repeated-release sessions reuse cached experimental outputs.
- Identical observed preservation rates do not establish statistical equivalence.
- The English-text washers use pretrained models and prompting rather than adversarial fine-tuning.
- The current English-text implementation uses textual fact extraction rather than explicit AMR parsing.

## Project Status

- Direct paraphrasing baseline: Complete
- Facts-only washer development: Complete
- Development evaluation: Complete
- Source-choice game: Complete
- Source identification attackers: Complete
- Pilot experiments: Complete
- Final experiments: Complete
- Repeated-release evaluation: Complete
- Statistical analysis: Complete
- Semantic failure analysis: Complete
- Figure generation: Complete

## Contributors

- Eric Via - Washer architecture, development evaluation, and experimental integration.
- LJ Brown - Source-identification games and attacker evaluation.
