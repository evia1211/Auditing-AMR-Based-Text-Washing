import json
import random
from pathlib import Path


INPUT = Path(
    "experiments/results/development_semantic_results.json"
)

IMPLEMENTATIONS = [
    "Direct baseline",
    "Source-assisted V3",
    "Strict facts-only V3",
]

SAMPLE_SIZE = 5
SEED = 42


def print_example(row, reason):
    print(f"\nExample: {row['name']}")
    print(f"Review reason: {reason}")
    print(f"Original: {row['original']}")
    print(f"Rewritten: {row['rewritten']}")
    print(f"Forward: {row['forward']['label']}")
    print(f"Backward: {row['backward']['label']}")
    print(
        "Lexical checks passed:",
        row["all_lexical_checks_passed"],
    )
    print(
        "Semantic equivalence:",
        row["semantic_equivalence"],
    )
    print(
        "Confidence:",
        round(row["bidirectional_confidence"], 4),
    )
    print("Changed:", row["changed"])


def main():
    data = json.loads(
        INPUT.read_text(encoding="utf-8")
    )

    rng = random.Random(SEED)
    total_reviewed = 0

    for name in IMPLEMENTATIONS:
        rows = data["implementations"][name]

        failures = [
            row for row in rows
            if not row["semantic_equivalence"]
        ]

        successful = [
            row for row in rows
            if row["semantic_equivalence"]
            and row["changed"]
        ]

        sample = rng.sample(
            successful,
            min(SAMPLE_SIZE, len(successful)),
        )

        print(f"\nImplementation: {name}")
        print(f"Flagged examples: {len(failures)}")
        print(f"Successful sample: {len(sample)}")

        for row in failures:
            print_example(
                row,
                "Semantic evaluator flagged output",
            )

        for row in sample:
            print_example(
                row,
                "Random successful-output sample",
            )

        total_reviewed += len(failures) + len(sample)

    print(f"\nTotal examples for review: {total_reviewed}")


if __name__ == "__main__":
    main()