import argparse
import gc
import json
from pathlib import Path

import torch

from src.washer import create_washer
from compare_washers import run_evaluation


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True)

    parser.add_argument(
        "--washer",
        choices=["direct", "facts_only", "both"],
        default="both",
    )

    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    dataset_path = Path(args.dataset)

    examples = json.loads(
        dataset_path.read_text(encoding="utf-8")
    )

    if not examples:
        raise ValueError("Dataset must not be empty.")

    washer_names = (
        ["direct", "facts_only"]
        if args.washer == "both"
        else [args.washer]
    )

    all_results = {}

    print(f"Dataset: {dataset_path}")
    print(f"Examples: {len(examples)}")

    for name in washer_names:
        print(f"\n========== {name.upper()} ==========")

        washer = create_washer(name)

        all_results[name] = run_evaluation(
            name,
            washer,
            examples,
        )

        del washer
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(all_results, indent=2),
        encoding="utf-8",
    )

    print("\n========== FINAL SUMMARY ==========")

    for name, result in all_results.items():
        print(f"\n{name.upper()}")
        print(f"Examples: {result['examples']}")

        print(
            f"Fact preservation: "
            f"{result['fact_checks_passed']}/"
            f"{result['fact_checks_total']} "
            f"({result['fact_preservation_percent']}%)"
        )

        print(
            f"Rewrite rate: "
            f"{result['meaningful_rewrite_rate_percent']}%"
        )

        print(
            f"Exact fallback rate: "
            f"{result['exact_fallback_rate_percent']}%"
        )

        print(
            f"Unsupported-term rate: "
            f"{result['unsupported_term_rate_percent']}%"
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()