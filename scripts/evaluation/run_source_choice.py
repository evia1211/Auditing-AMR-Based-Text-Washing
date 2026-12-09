import argparse
import gc
import json
import random

from pathlib import Path

import torch

from src.attacker.similarity import SimilarityAttacker
from src.game.source_choice import (
    build_trials,
    release_trial,
    attack_trial,
)
from src.evaluation.metrics import summarize_trials
from src.evaluation.semantic import evaluate_preservation
from src.washer import FactsOnlyConfig, create_washer

from scripts.evaluation.evaluate_semantics import (
    SemanticEvaluator,
)


CONFIGURATIONS = [
    "no_wash",
    "direct",
    "assisted",
    "strict",
]


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def initialize_washer(name):
    if name == "no_wash":
        return None

    if name == "direct":
        return create_washer("direct")

    if name in ("assisted", "strict"):
        return create_washer(
            "facts_only",
            FactsOnlyConfig(
                strict_facts_only=(name == "strict")
            ),
        )

    raise ValueError(f"Unknown configuration: {name}")


def clear_memory():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="experiments/datasets/admitted_pairs.json",
    )

    parser.add_argument(
        "--washer",
        choices=CONFIGURATIONS + ["all"],
        default="all",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        raise ValueError("Limit must be positive.")

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    pairs = json.loads(
        Path(args.dataset).read_text(
            encoding="utf-8-sig"
        )
    )

    if args.limit is not None:
        pairs = random.Random(args.seed).sample(
            pairs,
            min(args.limit, len(pairs)),
        )

    trials = build_trials(pairs, seed=args.seed)

    configurations = (
        CONFIGURATIONS
        if args.washer == "all"
        else [args.washer]
    )

    suffix = "_test" if args.limit is not None else ""

    output_path = Path(
        args.output
        or (
            "experiments/results/"
            f"source_choice_{args.washer}{suffix}.json"
        )
    )

    report = {
        "dataset": args.dataset,
        "seed": args.seed,
        "pairs": len(pairs),
        "trials_per_configuration": len(trials),
        "attacker": "similarity",
        "configurations": {},
    }

    for name in configurations:
        print(f"\nConfiguration: {name}")

        torch.manual_seed(args.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        washer = initialize_washer(name)
        attacker = SimilarityAttacker(seed=args.seed)

        results = []

        for index, trial in enumerate(trials, start=1):
            released = release_trial(trial, washer)
            result = attack_trial(released, attacker)

            results.append(result)

            print(
                f"Trial: {index}/{len(trials)} | "
                f"Pair: {trial['pair_id']} | "
                f"Correct: {result['correct']}"
            )

        del washer
        clear_memory()

        report["configurations"][name] = {
            "summary": summarize_trials(results),
            "results": results,
        }

        save_json(output_path, report)

    print("\nSemantic preservation evaluation:")

    evaluator = SemanticEvaluator()

    for name in configurations:
        results = report["configurations"][name]["results"]

        evaluated = evaluate_preservation(
            results,
            evaluator,
            batch_size=args.batch_size,
        )

        report["configurations"][name] = {
            "summary": summarize_trials(evaluated),
            "results": evaluated,
        }

        save_json(output_path, report)

    del evaluator
    clear_memory()

    print("\nFinal summary:")

    for name in configurations:
        summary = report["configurations"][name]["summary"]

        print(f"\nConfiguration: {name}")
        print("Trials:", summary["trials"])
        print("Accuracy:", summary["accuracy_percent"], "%")
        print(
            "Semantic preservation:",
            summary["semantic_equivalence_percent"],
            "%",
        )
        print(
            "Rewrite rate:",
            summary["rewrite_rate_percent"],
            "%",
        )
        print(
            "Accuracy on equivalent outputs:",
            summary["accuracy_on_equivalent_percent"],
            "%",
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()