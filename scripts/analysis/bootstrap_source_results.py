import csv
import json
import random
from pathlib import Path
from statistics import mean

RESULTS_DIR = Path("experiments/results")
ATTACKERS = ["similarity", "model", "likelihood"]
CONFIGURATIONS = ["no_wash", "direct", "assisted", "strict"]
REPETITIONS = 10000
SEED = 42


def percentile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower

    return (
        ordered[lower] * (1 - fraction)
        + ordered[upper] * fraction
    )


def interval(values):
    return (
        round(percentile(values, 0.025), 2),
        round(percentile(values, 0.975), 2),
    )


def group_pairs(results):
    groups = {}

    for row in results:
        groups.setdefault(row["pair_id"], []).append(row)

    for pair_id, rows in groups.items():
        if len(rows) != 2:
            raise ValueError(f"Incomplete pair: {pair_id}")

        if {row["hidden_source"] for row in rows} != {0, 1}:
            raise ValueError(f"Invalid source balance: {pair_id}")

    return groups


def pair_scores(groups, field):
    return {
        pair_id: 100 * mean(
            int(row[field]) for row in rows
        )
        for pair_id, rows in groups.items()
    }


def bootstrap_single(scores):
    values = list(scores.values())
    rng = random.Random(SEED)

    samples = [
        mean(rng.choices(values, k=len(values)))
        for _ in range(REPETITIONS)
    ]

    lower, upper = interval(samples)

    return round(mean(values), 2), lower, upper


def bootstrap_comparison(first, second, leakage=False):
    if first.keys() != second.keys():
        raise ValueError("Candidate pairs do not match.")

    pair_ids = sorted(first)
    rng = random.Random(SEED)

    def difference(ids):
        first_mean = mean(first[p] for p in ids)
        second_mean = mean(second[p] for p in ids)

        if leakage:
            return (
                abs(first_mean - 50)
                - abs(second_mean - 50)
            )

        return first_mean - second_mean

    samples = [
        difference(rng.choices(pair_ids, k=len(pair_ids)))
        for _ in range(REPETITIONS)
    ]

    lower, upper = interval(samples)

    return round(difference(pair_ids), 2), lower, upper


def write_csv(filename, rows):
    if not rows:
        print(f"No available results: {filename}")
        return

    path = RESULTS_DIR / filename

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")
    print(f"Rows: {len(rows)}")


def main():
    accuracy_rows = []
    preservation_rows = []
    comparison_rows = []

    for attacker in ATTACKERS:
        path = RESULTS_DIR / (
            f"final_source_choice_{attacker}.json"
        )

        if not path.exists():
            print(f"Pending: {path.name}")
            continue

        try:
            with path.open(encoding="utf-8") as f:
                report = json.load(f)
        except json.JSONDecodeError:
            print(f"Incomplete file: {path.name}")
            continue

        accuracy_scores = {}
        preservation_scores = {}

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

            groups = group_pairs(results)

            accuracy_scores[config] = pair_scores(
                groups, "correct"
            )

            preservation_scores[config] = pair_scores(
                groups, "semantic_equivalence"
            )

            estimate, lower, upper = bootstrap_single(
                accuracy_scores[config]
            )

            accuracy_rows.append({
                "attacker": attacker,
                "configuration": config,
                "pairs": len(groups),
                "trials": len(results),
                "accuracy_percent": estimate,
                "ci_lower": lower,
                "ci_upper": upper,
                "absolute_advantage_pp": round(
                    abs(estimate - 50), 2
                ),
            })

            print(
                f"{config}: {estimate}% "
                f"[95% CI: {lower}, {upper}]"
            )

            if attacker == "similarity":
                estimate, lower, upper = bootstrap_single(
                    preservation_scores[config]
                )

                preservation_rows.append({
                    "configuration": config,
                    "pairs": len(groups),
                    "trials": len(results),
                    "semantic_preservation": estimate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                })

        for first, second in [
            ("direct", "assisted"),
            ("direct", "strict"),
            ("assisted", "strict"),
        ]:
            if (
                first not in accuracy_scores
                or second not in accuracy_scores
            ):
                continue

            estimate, lower, upper = bootstrap_comparison(
                accuracy_scores[first],
                accuracy_scores[second],
                leakage=True,
            )

            comparison_rows.append({
                "attacker": attacker,
                "metric": "absolute_advantage",
                "first": first,
                "second": second,
                "difference_pp": estimate,
                "ci_lower": lower,
                "ci_upper": upper,
                "excludes_zero": lower > 0 or upper < 0,
            })

            if attacker == "similarity":
                estimate, lower, upper = bootstrap_comparison(
                    preservation_scores[first],
                    preservation_scores[second],
                )

                comparison_rows.append({
                    "attacker": "shared",
                    "metric": "semantic_preservation",
                    "first": first,
                    "second": second,
                    "difference_pp": estimate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "excludes_zero": lower > 0 or upper < 0,
                })

    print("\nBootstrap results:")

    write_csv(
        "final_bootstrap_accuracy.csv",
        accuracy_rows,
    )

    write_csv(
        "final_bootstrap_preservation.csv",
        preservation_rows,
    )

    write_csv(
        "final_bootstrap_comparisons.csv",
        comparison_rows,
    )

    print("\nBootstrap analysis complete.")


if __name__ == "__main__":
    main()
