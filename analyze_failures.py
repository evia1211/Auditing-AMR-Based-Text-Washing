import json
from collections import defaultdict
from pathlib import Path


DATASET_PATH = Path(
    "experiments/datasets/development.json"
)

RESULT_PATHS = {
    "direct": Path(
        "experiments/results/development_direct.json"
    ),
    "facts_only": Path(
        "experiments/results/development_facts_only.json"
    ),
}


def analyze(washer_name, results, categories):
    stats = defaultdict(
        lambda: {
            "examples": 0,
            "passed": 0,
            "total": 0,
            "perfect_examples": 0,
            "fallbacks": 0,
        }
    )

    failures = []

    for result in results["results"]:
        name = result["name"]
        category = categories[name]

        checks = result["fact_checks"]

        passed = sum(
            check["passed"] for check in checks
        )

        failed = [
            check["name"]
            for check in checks
            if not check["passed"]
        ]

        stats[category]["examples"] += 1
        stats[category]["passed"] += passed
        stats[category]["total"] += len(checks)

        stats[category]["perfect_examples"] += int(
            not failed
        )

        stats[category]["fallbacks"] += int(
            result["exact_fallback"]
        )

        if failed:
            failures.append({
                "name": name,
                "category": category,
                "original": result["original"],
                "rewritten": result["rewritten"],
                "failed_checks": failed,
            })

    print(f"\n========== {washer_name.upper()} ==========")

    for category, values in sorted(stats.items()):
        score = (
            values["passed"] / values["total"] * 100
        )

        values["preservation_percent"] = round(
            score, 2
        )

        print(
            f"{category:25s} "
            f"{values['passed']:3d}/"
            f"{values['total']:3d} "
            f"({score:6.2f}%) | "
            f"All checks passed: "
            f"{values['perfect_examples']}/"
            f"{values['examples']}"
        )

    perfect = sum(
        values["perfect_examples"]
        for values in stats.values()
    )

    total = sum(
        values["examples"]
        for values in stats.values()
    )

    print(f"\nExamples with all checks passed: {perfect}/{total}")
    print(f"Examples with failed checks: {len(failures)}")

    print("\n========== FAILED EXAMPLES ==========")

    for failure in failures:
        print(f"\n{failure['name']}")
        print("Original:", failure["original"])
        print("Rewritten:", failure["rewritten"])
        print(
            "Failed checks:",
            ", ".join(failure["failed_checks"]),
        )

    return {
        "washer": washer_name,
        "category_statistics": dict(stats),
        "perfect_examples": perfect,
        "total_examples": total,
        "failed_examples": failures,
    }


def main():
    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    categories = {
        example["name"]: example["category"]
        for example in dataset
    }

    analysis = {}

    for washer_name, path in RESULT_PATHS.items():
        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        analysis[washer_name] = analyze(
            washer_name,
            data[washer_name],
            categories,
        )

    output = Path(
        "experiments/results/development_failure_analysis.json"
    )

    output.write_text(
        json.dumps(analysis, indent=2),
        encoding="utf-8",
    )

    print(f"\nAnalysis saved to: {output}")


if __name__ == "__main__":
    main()