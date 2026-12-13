import csv
import json
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path("experiments/results")
ATTACKERS = ["similarity", "model", "likelihood"]
CONFIGURATIONS = ["no_wash", "direct", "assisted", "strict"]


def write_csv(filename, rows):
    if not rows:
        print(f"No rows: {filename}")
        return

    path = RESULTS_DIR / filename

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")
    print(f"Rows: {len(rows)}")


def percentage(count, total):
    return round(100 * count / total, 2) if total else None


def main():
    category_rows = []
    failure_rows = []

    for attacker in ATTACKERS:
        path = RESULTS_DIR / f"final_source_choice_{attacker}.json"

        if not path.exists():
            print(f"Pending: {path.name}")
            continue

        try:
            with path.open(encoding="utf-8") as f:
                report = json.load(f)
        except json.JSONDecodeError:
            print(f"Incomplete file: {path.name}")
            continue

        print(f"\nAttacker: {attacker}")

        for config in CONFIGURATIONS:
            current = report["configurations"].get(config)

            if current is None:
                print(f"Pending configuration: {config}")
                continue

            results = current.get("results", [])

            if len(results) != report["trials_per_configuration"]:
                print(f"Incomplete configuration: {config}")
                continue

            categories = defaultdict(list)

            for row in results:
                categories[row["category"]].append(row)

                if (
                    attacker == "similarity"
                    and not row["semantic_equivalence"]
                ):
                    failure_rows.append({
                        "configuration": config,
                        "trial_id": row["trial_id"],
                        "pair_id": row["pair_id"],
                        "category": row["category"],
                        "original": row["selected_text"],
                        "washed": row["released_text"],
                        "semantic_confidence": row["semantic_confidence"],
                        "semantic_forward": json.dumps(
                            row["semantic_forward"],
                            ensure_ascii=False,
                        ),
                        "semantic_backward": json.dumps(
                            row["semantic_backward"],
                            ensure_ascii=False,
                        ),
                        "attacker_correct": row["correct"],
                    })

            for category, rows in sorted(categories.items()):
                total = len(rows)

                correct = sum(
                    int(row["correct"]) for row in rows
                )

                equivalent = sum(
                    int(row["semantic_equivalence"])
                    for row in rows
                )

                changed = sum(
                    int(row["changed"]) for row in rows
                )

                equivalent_correct = sum(
                    int(row["correct"])
                    for row in rows
                    if row["semantic_equivalence"]
                )

                category_rows.append({
                    "attacker": attacker,
                    "configuration": config,
                    "category": category,
                    "pairs": len({
                        row["pair_id"] for row in rows
                    }),
                    "trials": total,
                    "correct": correct,
                    "accuracy_percent": percentage(correct, total),
                    "absolute_advantage_pp": round(
                        abs(100 * correct / total - 50), 2
                    ),
                    "semantic_preservation": percentage(
                        equivalent, total
                    ),
                    "semantic_failures": total - equivalent,
                    "rewrite_rate": percentage(changed, total),
                    "accuracy_on_equivalent_percent": percentage(
                        equivalent_correct, equivalent
                    ),
                })

            print(
                f"{config}: "
                f"{len(categories)} categories, "
                f"{len(results)} trials"
            )

    print("\nCategory analysis:")

    write_csv(
        "final_category_analysis.csv",
        category_rows,
    )

    print("\nSemantic failure analysis:")

    write_csv(
        "final_semantic_failures.csv",
        failure_rows,
    )

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
