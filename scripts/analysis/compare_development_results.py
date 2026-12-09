import json
from pathlib import Path


EXPERIMENTS = [
    {
        "name": "Direct baseline",
        "path": "development_direct.json",
        "key": "direct",
    },
    {
        "name": "Facts-only V1",
        "path": "development_facts_only.json",
        "key": "facts_only",
    },
    {
        "name": "Source-assisted V2",
        "path": "development_facts_only_v2.json",
        "key": "facts_only",
    },
    {
        "name": "Strict facts-only V2",
        "path": "development_facts_only_strict_v2.json",
        "key": "facts_only_strict",
    },
    {
        "name": "Source-assisted V3",
        "path": "development_facts_only_v3.json",
        "key": "facts_only",
    },
    {
        "name": "Strict facts-only V3",
        "path": "development_facts_only_strict_v3.json",
        "key": "facts_only_strict",
    },
]


RESULTS_DIR = Path("experiments/results")


def main():
    comparison = []

    for experiment in EXPERIMENTS:
        path = RESULTS_DIR / experiment["path"]

        if not path.exists():
            print(f"Missing result: {path}")
            continue

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        result = data[experiment["key"]]

        comparison.append({
            "implementation": experiment["name"],
            "examples": result["examples"],
            "passed": result["fact_checks_passed"],
            "total": result["fact_checks_total"],
            "preservation": result[
                "fact_preservation_percent"
            ],
            "rewrite_rate": result[
                "meaningful_rewrite_rate_percent"
            ],
            "unchanged": result["exact_fallbacks"],
            "unchanged_rate": result[
                "exact_fallback_rate_percent"
            ],
            "unsupported_rate": result[
                "unsupported_term_rate_percent"
            ],
        })

    print("\nDevelopment results:")

    print(
        f"{'Implementation':26s}"
        f"{'Checks':12s}"
        f"{'Preserve':>10s}"
        f"{'Rewrite':>10s}"
        f"{'Unchanged':>12s}"
        f"{'Unsupported':>14s}"
    )

    for row in comparison:
        checks = f"{row['passed']}/{row['total']}"

        print(
            f"{row['implementation']:26s}"
            f"{checks:12s}"
            f"{row['preservation']:9.2f}%"
            f"{row['rewrite_rate']:9.2f}%"
            f"{row['unchanged_rate']:11.2f}%"
            f"{row['unsupported_rate']:13.2f}%"
        )

    output = (
        RESULTS_DIR
        / "development_model_comparison.json"
    )

    output.write_text(
        json.dumps(comparison, indent=2),
        encoding="utf-8",
    )

    print(f"\nComparison saved to: {output}")


if __name__ == "__main__":
    main()