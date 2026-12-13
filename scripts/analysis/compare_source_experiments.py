import csv
import json
from pathlib import Path

RESULTS_DIR = Path("experiments/results")
DATASETS = ["pilot", "final"]
ATTACKERS = ["similarity", "model", "likelihood"]
CONFIGURATIONS = ["no_wash", "direct", "assisted", "strict"]
SESSION_SIZES = [1, 2, 4, 8, 16]


def load_reports(dataset, experiment):
    reports = {}

    for attacker in ATTACKERS:
        path = RESULTS_DIR / f"{dataset}_{experiment}_{attacker}.json"

        if not path.exists():
            print(f"Pending file: {path.name}")
            continue

        try:
            with path.open(encoding="utf-8") as f:
                reports[attacker] = json.load(f)
        except json.JSONDecodeError:
            print(f"File currently incomplete: {path.name}")

    return reports


def write_csv(filename, rows):
    if not rows:
        return

    path = RESULTS_DIR / filename

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")
    print(f"Rows: {len(rows)}")


def validate_records(reference, comparison, id_field, fields):
    ref = {row[id_field]: row for row in reference}
    comp = {row[id_field]: row for row in comparison}

    if len(ref) != len(reference) or len(comp) != len(comparison):
        raise ValueError("Duplicate record IDs detected.")

    if ref.keys() != comp.keys():
        raise ValueError("Record IDs do not match.")

    for record_id, row in ref.items():
        for field in fields:
            if row[field] != comp[record_id][field]:
                raise ValueError(f"{record_id}: mismatch in {field}")


def collect_source_choice():
    rows = []

    for dataset in DATASETS:
        reports = load_reports(dataset, "source_choice")

        if "similarity" not in reports:
            continue

        for config in CONFIGURATIONS:
            reference = reports["similarity"]["configurations"].get(config)

            if reference is None:
                continue

            summary = reference["summary"]

            row = {
                "dataset": dataset,
                "configuration": config,
                "trials": summary["trials"],
            }

            advantages = []
            available = 0

            for attacker in ATTACKERS:
                accuracy = None
                equivalent_accuracy = None

                current = (
                    reports.get(attacker, {})
                    .get("configurations", {})
                    .get(config)
                )

                if (
                    current is not None
                    and "summary" in current
                    and "results" in current
                    and len(current["results"]) == len(reference["results"])
                ):
                    validate_records(
                        reference["results"],
                        current["results"],
                        "trial_id",
                        [
                            "pair_id",
                            "category",
                            "candidate_a",
                            "candidate_b",
                            "hidden_source",
                            "swap_candidates",
                            "selected_text",
                            "released_text",
                            "changed",
                            "semantic_equivalence",
                        ],
                    )

                    metrics = current["summary"]
                    accuracy = metrics["accuracy_percent"]
                    equivalent_accuracy = metrics[
                        "accuracy_on_equivalent_percent"
                    ]

                    advantages.append(
                        abs(100 * metrics["correct"] / metrics["trials"] - 50)
                    )

                    available += 1

                else:
                    print(f"Pending: {dataset} / {config} / {attacker}")

                row[f"{attacker}_accuracy"] = accuracy
                row[f"{attacker}_equivalent_accuracy"] = equivalent_accuracy

            row["max_advantage_pp"] = (
                round(max(advantages), 2) if advantages else None
            )

            row["semantic_preservation"] = summary[
                "semantic_equivalence_percent"
            ]

            row["rewrite_rate"] = summary["rewrite_rate_percent"]
            row["attackers_available"] = available

            rows.append(row)

    return rows


def collect_source_sessions():
    rows = []

    for dataset in DATASETS:
        reports = load_reports(dataset, "session")

        if "similarity" not in reports:
            continue

        for config in CONFIGURATIONS:
            for size in SESSION_SIZES:
                reference = (
                    reports["similarity"]
                    .get("configurations", {})
                    .get(config, {})
                    .get(str(size))
                )

                if reference is None:
                    continue

                summary = reference["summary"]

                row = {
                    "dataset": dataset,
                    "configuration": config,
                    "session_size": size,
                    "sessions": summary["sessions"],
                }

                advantages = []
                available = 0

                for attacker in ATTACKERS:
                    accuracy = None
                    equivalent_accuracy = None

                    current = (
                        reports.get(attacker, {})
                        .get("configurations", {})
                        .get(config, {})
                        .get(str(size))
                    )

                    if (
                        current is not None
                        and "summary" in current
                        and "sessions" in current
                        and len(current["sessions"]) == len(reference["sessions"])
                    ):
                        validate_records(
                            reference["sessions"],
                            current["sessions"],
                            "session_id",
                            [
                                "session_size",
                                "pair_ids",
                                "hidden_source",
                                "all_equivalent",
                            ],
                        )

                        metrics = current["summary"]
                        accuracy = metrics["accuracy_percent"]

                        equivalent_accuracy = metrics[
                            "accuracy_on_equivalent_sessions_percent"
                        ]

                        advantages.append(
                            abs(
                                100 * metrics["correct"]
                                / metrics["sessions"] - 50
                            )
                        )

                        available += 1

                    row[f"{attacker}_accuracy"] = accuracy
                    row[f"{attacker}_equivalent_accuracy"] = equivalent_accuracy

                row["max_advantage_pp"] = (
                    round(max(advantages), 2) if advantages else None
                )

                row["all_equivalent_percent"] = summary[
                    "all_equivalent_percent"
                ]

                row["attackers_available"] = available

                rows.append(row)

    return rows


def main():
    print("Source-choice comparison:")

    write_csv(
        "combined_source_choice.csv",
        collect_source_choice(),
    )

    print("\nSource-session comparison:")

    write_csv(
        "combined_source_session.csv",
        collect_source_sessions(),
    )

    print("\nResults consolidation complete.")


if __name__ == "__main__":
    main()
