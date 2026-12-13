import argparse
import json

from collections import Counter
from pathlib import Path

from src.game.admission import admit_pairs

from scripts.evaluation.evaluate_semantics import (
    MODEL_NAME,
    SemanticEvaluator,
)


INPUT = Path(
    "experiments/datasets/final/candidate_pairs.json"
)

ADMITTED = Path(
    "experiments/datasets/final/admitted_pairs.json"
)

REPORT = Path(
    "experiments/results/final_candidate_admission.json"
)


def save_json(path, data):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    pairs = json.loads(
        INPUT.read_text(encoding="utf-8-sig")
    )

    evaluator = SemanticEvaluator()

    results = admit_pairs(
        pairs,
        evaluator,
        batch_size=args.batch_size,
    )

    accepted = [
        {
            key: row[key]
            for key in (
                "id",
                "category",
                "anchor",
                "candidate_a",
                "candidate_b",
            )
        }
        for row in results
        if row["admitted"]
    ]

    rejected = [
        row
        for row in results
        if not row["admitted"]
    ]

    report = {
        "model": MODEL_NAME,
        "rule": "six entailment labels",
        "total": len(results),
        "admitted": len(accepted),
        "rejected": len(rejected),
        "results": results,
    }

    save_json(REPORT, report)
    save_json(ADMITTED, accepted)

    totals = Counter(
        row["category"]
        for row in results
    )

    counts = Counter(
        row["category"]
        for row in accepted
    )

    print("\nFinal admission summary:")

    print(
        f"Admitted: {len(accepted)}/{len(results)}"
    )

    print(f"Rejected: {len(rejected)}")

    for category in sorted(totals):
        print(
            f"{category}: "
            f"{counts[category]}/{totals[category]}"
        )

    print("\nRejected examples:")

    for row in rejected:
        print(f"\nPair: {row['id']}")
        print("Anchor:", row["anchor"])
        print("Candidate A:", row["candidate_a"])
        print("Candidate B:", row["candidate_b"])

        for check in row["checks"]:
            if check["label"] != "entailment":
                print(
                    check["premise"],
                    "->",
                    check["hypothesis"],
                    ":",
                    check["label"],
                )

    print(f"\nAdmitted dataset: {ADMITTED}")
    print(f"Admission report: {REPORT}")


if __name__ == "__main__":
    main()