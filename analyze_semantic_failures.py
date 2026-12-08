import json
from collections import defaultdict
from pathlib import Path


RESULTS_DIR = Path("experiments/results")

INPUT = (
    RESULTS_DIR
    / "development_semantic_results.json"
)

OUTPUT = (
    RESULTS_DIR
    / "development_semantic_failure_analysis.json"
)


def percentage(count, total):
    return round(
        count / total * 100,
        2,
    ) if total else 0.0


def main():
    data = json.loads(
        INPUT.read_text(encoding="utf-8")
    )

    all_analysis = {}

    for name, results in data[
        "implementations"
    ].items():

        categories = defaultdict(list)

        contradictions = []
        lexical_only_passes = []
        semantic_only_passes = []

        for row in results:
            category = row["name"].rsplit(
                "-",
                1,
            )[0]

            categories[category].append(row)

            if row["contradiction"]:
                contradictions.append(row)

            if (
                row["all_lexical_checks_passed"]
                and not row["semantic_equivalence"]
            ):
                lexical_only_passes.append(row)

            if (
                row["semantic_equivalence"]
                and not row["all_lexical_checks_passed"]
            ):
                semantic_only_passes.append(row)

        category_summary = {}

        print(f"\nImplementation: {name}")

        print(
            f"{'Category':16s}"
            f"{'Equivalent':>12s}"
            f"{'Contradict':>12s}"
            f"{'Changed+Eq':>12s}"
        )

        for category, rows in sorted(
            categories.items()
        ):
            total = len(rows)

            equivalent = sum(
                row["semantic_equivalence"]
                for row in rows
            )

            contradiction = sum(
                row["contradiction"]
                for row in rows
            )

            changed_equivalent = sum(
                row["equivalent_and_changed"]
                for row in rows
            )

            category_summary[category] = {
                "examples": total,
                "equivalent": equivalent,
                "equivalence_percent": percentage(
                    equivalent,
                    total,
                ),
                "contradictions": contradiction,
                "equivalent_and_changed": (
                    changed_equivalent
                ),
            }

            print(
                f"{category:16s}"
                f"{equivalent:>9d}/{total:<2d}"
                f"{contradiction:>9d}/{total:<2d}"
                f"{changed_equivalent:>9d}/{total:<2d}"
            )

        print(
            "\nLexical pass but semantic failure: "
            f"{len(lexical_only_passes)}"
        )

        print(
            "Semantic pass but lexical failure: "
            f"{len(semantic_only_passes)}"
        )

        print(
            f"Contradictions: {len(contradictions)}"
        )

        for row in contradictions:
            print(f"\nExample: {row['name']}")
            print("Original:", row["original"])
            print("Rewritten:", row["rewritten"])
            print(
                "Forward:",
                row["forward"]["label"],
            )
            print(
                "Backward:",
                row["backward"]["label"],
            )

        all_analysis[name] = {
            "categories": category_summary,
            "contradictions": contradictions,
            "lexical_only_passes": (
                lexical_only_passes
            ),
            "semantic_only_passes": (
                semantic_only_passes
            ),
        }

    OUTPUT.write_text(
        json.dumps(
            all_analysis,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"\nAnalysis saved to: {OUTPUT}")


if __name__ == "__main__":
    main()