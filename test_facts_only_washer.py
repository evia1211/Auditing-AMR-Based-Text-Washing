
import json
import re
from pathlib import Path

from src.washer.facts_only.config import FactsOnlyConfig
from src.washer.facts_only.washer import FactsOnlyWasher


UNSUPPORTED_TERMS = [
    "positive",
    "negative",
    "excellent",
    "wonderful",
    "successful",
    "unsuccessful",
    "great",
    "exciting",
    "pleased",
    "happy",
    "satisfied",
    "good news",
    "bad news",
    "positive experience",
    "dining experience",
]


def normalize(text):
    text = text.lower()
    text = text.replace(",", "")
    text = re.sub(r"(\d+)\s*%", r"\1 percent", text)
    text = re.sub(r"(\d+)\s+to\s+(\d+)", r"\1 and \2", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_any(text, alternatives):
    normalized = normalize(text)
    return any(normalize(option) in normalized for option in alternatives)


def evaluate(example, rewritten):
    checks = []

    for fact in example["required"]:
        passed = contains_any(rewritten, fact["alternatives"])
        checks.append((fact["name"], passed))

    if "negation_check" in example:
        passed = contains_any(
            rewritten,
            example["negation_check"]["alternatives"],
        )
        checks.append(("Preserves negation", passed))

        forbidden = example["negation_check"]["forbidden"]
        checks.append(
            (
                "Does not reverse negation",
                not contains_any(rewritten, forbidden),
            )
        )

    if "temporal_check" in example:
        passed = contains_any(
            rewritten,
            example["temporal_check"]["alternatives"],
        )
        checks.append(("Preserves temporal order", passed))

    if "relationship_check" in example:
        passed = contains_any(
            rewritten,
            example["relationship_check"]["alternatives"],
        )
        checks.append(("Preserves entity relationships", passed))

    return checks


def find_unsupported_terms(text):
    lowered = text.lower()

    return [
        term
        for term in UNSUPPORTED_TERMS
        if term in lowered
    ]


def main():
    washer = FactsOnlyWasher(FactsOnlyConfig())

    examples = [
        {
            "name": "Restaurant",
            "original": (
                "The restaurant offers fresh seafood, outdoor seating, "
                "and live music every Friday evening."
            ),
            "required": [
                {"name": "Fresh seafood", "alternatives": ["fresh seafood"]},
                {
                    "name": "Outdoor seating",
                    "alternatives": ["outdoor seating", "outdoor dining"],
                },
                {"name": "Live music", "alternatives": ["live music"]},
                {"name": "Friday", "alternatives": ["Friday"]},
                {"name": "Evening", "alternatives": ["evening", "evenings"]},
            ],
        },
        {
            "name": "Company cost reduction",
            "original": (
                "The company reduced its operating costs by 15 percent "
                "after switching to renewable energy and reorganizing "
                "its delivery network."
            ),
            "required": [
                {"name": "Company", "alternatives": ["company"]},
                {
                    "name": "15 percent",
                    "alternatives": ["15 percent", "15%"],
                },
                {
                    "name": "Renewable energy",
                    "alternatives": ["renewable energy"],
                },
                {
                    "name": "Delivery network",
                    "alternatives": ["delivery network"],
                },
            ],
            "temporal_check": {
                "alternatives": [
                    "after switching to renewable energy",
                    "after the company switched to renewable energy",
                    "following the switch to renewable energy",
                ]
            },
        },
        {
            "name": "Train delay",
            "original": (
                "The morning train from Boston to New York was delayed "
                "by approximately 40 minutes because of a mechanical failure."
            ),
            "required": [
                {"name": "Morning", "alternatives": ["morning"]},
                {"name": "Boston", "alternatives": ["Boston"]},
                {"name": "New York", "alternatives": ["New York"]},
                {"name": "40 minutes", "alternatives": ["40 minutes"]},
                {
                    "name": "Mechanical failure",
                    "alternatives": ["mechanical failure"],
                },
            ],
        },
        {
            "name": "Negation",
            "original": (
                "The board did not approve the $2 million expansion "
                "proposal on Monday."
            ),
            "required": [
                {"name": "Board", "alternatives": ["board"]},
                {
                    "name": "Amount",
                    "alternatives": ["$2 million", "2 million dollars"],
                },
                {
                    "name": "Expansion proposal",
                    "alternatives": ["expansion proposal"],
                },
                {"name": "Monday", "alternatives": ["Monday"]},
            ],
            "negation_check": {
                "alternatives": [
                    "did not approve",
                    "declined to approve",
                    "refused to approve",
                    "didn't approve",
                ],
                "forbidden": [
                    "the board approved",
                    "board approved",
                ],
            },
        },
        {
            "name": "Numerical range",
            "original": (
                "Between 12 and 18 employees attended the three-day "
                "training program in Chicago."
            ),
            "required": [
                {"name": "Lower bound", "alternatives": ["12"]},
                {"name": "Upper bound", "alternatives": ["18"]},
                {"name": "Employees", "alternatives": ["employees"]},
                {
                    "name": "Three-day duration",
                    "alternatives": ["three-day", "three days"],
                },
                {"name": "Chicago", "alternatives": ["Chicago"]},
            ],
        },
        {
            "name": "Temporal order",
            "original": (
                "After acquiring Westlake Systems in March, "
                "Orion Technologies launched a new software platform in June."
            ),
            "required": [
                {
                    "name": "Westlake Systems",
                    "alternatives": ["Westlake Systems"],
                },
                {"name": "March", "alternatives": ["March"]},
                {
                    "name": "Orion Technologies",
                    "alternatives": ["Orion Technologies"],
                },
                {
                    "name": "Software platform",
                    "alternatives": ["software platform"],
                },
                {"name": "June", "alternatives": ["June"]},
            ],
            "temporal_check": {
                "alternatives": [
                    "after acquiring Westlake Systems",
                    "after the acquisition of Westlake Systems",
                    "following the acquisition of Westlake Systems",
                    "acquired Westlake Systems in March and launched",
                    "acquired Westlake Systems on March and launched",
                ]
            },
        },
        {
            "name": "Multiple entities",
            "original": (
                "Northstar Logistics increased its fleet by 20 percent, "
                "while Harbor Freight reduced its fleet by 5 percent."
            ),
            "required": [
                {
                    "name": "Northstar Logistics",
                    "alternatives": ["Northstar Logistics"],
                },
                {
                    "name": "20 percent",
                    "alternatives": ["20 percent", "20%"],
                },
                {
                    "name": "Harbor Freight",
                    "alternatives": ["Harbor Freight"],
                },
                {
                    "name": "5 percent",
                    "alternatives": ["5 percent", "5%"],
                },
            ],
            "relationship_check": {
                "alternatives": [
                    "Northstar Logistics increased its fleet by 20",
                    "Northstar Logistics expanded its fleet by 20",
                ]
            },
        },
    ]

    results = []

    total_checks = 0
    passed_checks = 0
    exact_fallbacks = 0
    meaningful_rewrites = 0
    unsupported_outputs = 0

    for example in examples:
        rewritten = washer.rewrite(example["original"])
        checks = evaluate(example, rewritten)

        exact_fallback = (
            normalize(rewritten) == normalize(example["original"])
        )

        meaningful_rewrite = not exact_fallback

        unsupported = find_unsupported_terms(rewritten)

        exact_fallbacks += int(exact_fallback)
        meaningful_rewrites += int(meaningful_rewrite)
        unsupported_outputs += int(bool(unsupported))

        print(f"\n========== {example['name']} ==========")
        print("Original:", example["original"])
        print("Extracted facts:", washer.last_facts)
        print("Rewritten:", rewritten)
        print("\nFact preservation:")

        for name, passed in checks:
            total_checks += 1
            passed_checks += int(passed)

            status = "PASS" if passed else "FAIL"
            print(f"{status}: {name}")

        print("\nAdditional metrics:")
        print("Exact original fallback:", exact_fallback)
        print("Meaningful rewrite:", meaningful_rewrite)
        print("Unsupported terms:", unsupported or "None")

        results.append(
            {
                "name": example["name"],
                "original": example["original"],
                "extracted_facts": washer.last_facts,
                "rewritten": rewritten,
                "fact_checks": [
                    {"name": name, "passed": passed}
                    for name, passed in checks
                ],
                "exact_fallback": exact_fallback,
                "meaningful_rewrite": meaningful_rewrite,
                "unsupported_terms": unsupported,
            }
        )

    count = len(examples)

    preservation_score = passed_checks / total_checks * 100
    rewrite_rate = meaningful_rewrites / count * 100
    fallback_rate = exact_fallbacks / count * 100
    unsupported_rate = unsupported_outputs / count * 100

    summary = {
        "washer": "facts_only",
        "examples": count,
        "fact_checks_passed": passed_checks,
        "fact_checks_total": total_checks,
        "fact_preservation_percent": round(preservation_score, 2),
        "meaningful_rewrites": meaningful_rewrites,
        "meaningful_rewrite_rate_percent": round(rewrite_rate, 2),
        "exact_fallbacks": exact_fallbacks,
        "exact_fallback_rate_percent": round(fallback_rate, 2),
        "outputs_with_unsupported_terms": unsupported_outputs,
        "unsupported_term_rate_percent": round(unsupported_rate, 2),
        "results": results,
    }

    output_path = Path("facts_only_evaluation.json")
    output_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== FINAL EVALUATION ==========")
    print(f"Fact preservation: {passed_checks}/{total_checks} ({preservation_score:.1f}%)")
    print(f"Meaningful rewrite rate: {rewrite_rate:.1f}%")
    print(f"Exact fallback rate: {fallback_rate:.1f}%")
    print(f"Outputs with unsupported terms: {unsupported_rate:.1f}%")
    print(f"Detailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
