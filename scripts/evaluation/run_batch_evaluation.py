import argparse
import gc
import json
from pathlib import Path

import torch

from src.washer import FactsOnlyConfig, create_washer
from scripts.evaluation.compare_washers import run_evaluation


def initialize_washer(name):
    if name == "facts_only_strict":
        config = FactsOnlyConfig(
            strict_facts_only=True
        )

        return create_washer(
            "facts_only",
            config,
        )

    return create_washer(name)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
    )

    parser.add_argument(
        "--washer",
        choices=[
            "direct",
            "facts_only",
            "facts_only_strict",
            "both",
            "all",
        ],
        default="both",
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()

    dataset_path = Path(args.dataset)

    examples = json.loads(
        dataset_path.read_text(encoding="utf-8")
    )

    if not examples:
        raise ValueError("Dataset must not be empty.")

    if args.washer == "both":
        washer_names = [
            "direct",
            "facts_only",
        ]

    elif args.washer == "all":
        washer_names = [
            "direct",
            "facts_only",
            "facts_only_strict",
        ]

    else:
        washer_names = [args.washer]

    all_results = {}

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Dataset: {dataset_path}")
    print(f"Examples: {len(examples)}")

    for name in washer_names:
        print(f"\nWasher: {name}")

        washer = initialize_washer(name)

        evaluation_name = (
            "facts_only"
            if name == "facts_only_strict"
            else name
        )

        result = run_evaluation(
            evaluation_name,
            washer,
            examples,
        )

        result["washer"] = name

        all_results[name] = result

        output_path.write_text(
            json.dumps(all_results, indent=2),
            encoding="utf-8",
        )

        del washer

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nFinal summary:")

    for name, result in all_results.items():
        print(f"\nWasher: {name}")

        print(
            f"Examples: {result['examples']}"
        )

        print(
            "Fact preservation: "
            f"{result['fact_checks_passed']}/"
            f"{result['fact_checks_total']} "
            f"({result['fact_preservation_percent']}%)"
        )

        print(
            "Rewrite rate: "
            f"{result['meaningful_rewrite_rate_percent']}%"
        )

        print(
            "Exact fallback rate: "
            f"{result['exact_fallback_rate_percent']}%"
        )

        print(
            "Unsupported-term rate: "
            f"{result['unsupported_term_rate_percent']}%"
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
