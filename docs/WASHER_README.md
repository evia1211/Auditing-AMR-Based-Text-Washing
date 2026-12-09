# Washer Implementation

## Overview

The washer component transforms input text while attempting to preserve its factual and semantic meaning and reduce source-specific linguistic information.

Three washer configurations are available:

- Direct paraphrasing baseline
- Source-assisted facts-only rewriting (V3)
- Strict facts-only rewriting (V3)

## Architecture

### Direct Paraphrasing

Input text -> Paraphrasing model -> Rewritten text

Model: `humarin/chatgpt_paraphraser_on_T5_base`

The direct washer serves as the conventional paraphrasing baseline.

### Source-Assisted Facts-Only Rewriting

Input text -> Fact extraction -> Factual representation -> Source-assisted generation -> Rewritten text

Extractor and writer: `Qwen/Qwen2.5-1.5B-Instruct`

The writer receives both the extracted factual representation and the original text.

### Strict Facts-Only Rewriting

Input text -> Fact extraction -> Factual representation -> Facts-only generation -> Rewritten text

Extractor and writer: `Qwen/Qwen2.5-1.5B-Instruct`

The writer receives only the extracted factual representation. It does not directly receive the original text.

This architecture creates an information bottleneck intended to reduce the retention of source-specific linguistic information.

## Installation

Install the project dependencies using:

```bash
pip install -r requirements.txt
```

A CUDA-compatible PyTorch installation is recommended for GPU execution.

Models are downloaded automatically from Hugging Face during their first initialization.

## Usage

### Direct Washer

```python
from src.washer import create_washer

washer = create_washer("direct")

result = washer.rewrite(
    "The library extended its opening hours until 9 PM."
)

print(result)
```

### Source-Assisted Washer

```python
from src.washer import FactsOnlyConfig, create_washer

config = FactsOnlyConfig(
    strict_facts_only=False
)

washer = create_washer("facts_only", config)

result = washer.rewrite(
    "The library extended its opening hours until 9 PM."
)

print(result)
```

### Strict Facts-Only Washer

```python
from src.washer import FactsOnlyConfig, create_washer

config = FactsOnlyConfig(
    strict_facts_only=True
)

washer = create_washer("facts_only", config)

result = washer.rewrite(
    "The library extended its opening hours until 9 PM."
)

print(result)
```

## Integration Interface

All washers expose the same interface:

```python
washer.rewrite(text: str) -> str
```

Input must be a nonempty string.

The output is a rewritten string.

Initialize the washer once and reuse it across examples to avoid repeatedly loading model weights.

For memory-constrained environments, load one washer configuration at a time.

During source-identification experiments, the washer should receive only the selected input text. Source labels, hidden selection bits, and unselected candidate texts must not be supplied to the washer.

The attacker should receive only the information permitted by the experimental protocol, not the washer's internal factual representation.

## Development Evaluation

The development dataset contains 70 examples covering 10 factual and linguistic categories.

Each implementation was evaluated using 288 lexical fact-preservation checks and bidirectional natural language inference.

| Implementation | Lexical preservation | NLI equivalence | Rewrite rate | NLI equivalent and changed |
|---|---:|---:|---:|---:|
| Direct baseline | 81.94% | 92.86% | 98.57% | 91.43% |
| Facts-only V1 | 91.32% | 94.29% | 97.14% | 91.43% |
| Source-assisted V2 | 96.53% | 91.43% | 74.29% | 65.71% |
| Strict facts-only V2 | 92.71% | 80.00% | 90.00% | 70.00% |
| Source-assisted V3 | 94.79% | 95.71% | 88.57% | 84.29% |
| Strict facts-only V3 | 93.06% | 92.86% | 87.14% | 80.00% |

The semantic evaluator uses `cross-encoder/nli-deberta-v3-base` to estimate bidirectional entailment.

These results describe development-set performance, not independent held-out performance.

## Testing

Run all commands from the repository root.

Run the integration tests:

```bash
python -m tests.test_washer_integration
```

Run an individual washer test:

```bash
python -m tests.test_washer_integration --washer direct
python -m tests.test_washer_integration --washer assisted
python -m tests.test_washer_integration --washer strict
```

Run semantic evaluation on saved development outputs:

```bash
python -m scripts.evaluation.evaluate_semantics
python -m scripts.analysis.analyze_semantic_failures
```

Generate the development comparison:

```bash
python -m scripts.analysis.compare_development_results
```

## Version History

- `washer-baseline-v1`: Initial direct and facts-only development experiments.
- `washer-v2`: Source-assisted and strict facts-only architecture comparison.
- `washer-v3`: Improved factual representation and concise rewriting.

V3 is the proposed final facts-only implementation for source-identification experiments.

## Limitations

- Lexical checks may reject valid paraphrases or accept incorrect factual relationships.
- NLI predictions are estimates of semantic equivalence rather than human-verified ground truth.
- Rewrite rate measures normalized textual differences rather than stylistic anonymity.
- Generated text may omit attribution, alter quantities, or weaken relationships between events.
- Strict facts-only rewriting may retain source-specific wording within the extracted factual representation.
- Direct paraphrasing uses stochastic generation, so outputs may vary between runs.
- Source anonymity must be evaluated separately using the source-identification game.

## Implementation Status

The three final washer configurations have passed integration testing, including model initialization, text generation, output validation, and invalid input handling.

The washer component is ready for integration with the source-identification pipeline.
