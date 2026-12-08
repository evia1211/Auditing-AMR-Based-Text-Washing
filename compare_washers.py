import gc
import json
import re
from pathlib import Path

import torch

from src.washer.direct.washer import DirectWasher
from src.washer.facts_only.config import FactsOnlyConfig
from src.washer.facts_only.washer import FactsOnlyWasher


UNSUPPORTED_TERMS = [
    "positive", "negative", "excellent", "wonderful",
    "successful", "unsuccessful", "great", "exciting",
    "pleased", "happy", "satisfied", "good news",
    "bad news", "positive experience", "dining experience",
]

EXAMPLES = [
    {
        "name": "Restaurant",
        "original": "The restaurant offers fresh seafood, outdoor seating, and live music every Friday evening.",
        "required": [
            ("Fresh seafood", ["fresh seafood"]),
            ("Outdoor seating", ["outdoor seating", "outdoor dining"]),
            ("Live music", ["live music"]),
            ("Friday", ["Friday"]),
            ("Evening", ["evening", "evenings"]),
        ],
    },
    {
        "name": "Company cost reduction",
        "original": "The company reduced its operating costs by 15 percent after switching to renewable energy and reorganizing its delivery network.",
        "required": [
            ("Company", ["company"]),
            ("15 percent", ["15 percent", "15%"]),
            ("Renewable energy", ["renewable energy"]),
            ("Delivery network", ["delivery network"]),
        ],
        "temporal": [
            "after switching to renewable energy",
            "after the company switched to renewable energy",
            "following the switch to renewable energy",
        ],
    },
    {
        "name": "Train delay",
        "original": "The morning train from Boston to New York was delayed by approximately 40 minutes because of a mechanical failure.",
        "required": [
            ("Morning", ["morning"]),
            ("Boston", ["Boston"]),
            ("New York", ["New York"]),
            ("40 minutes", ["40 minutes"]),
            ("Mechanical failure", ["mechanical failure"]),
        ],
    },
    {
        "name": "Negation",
        "original": "The board did not approve the $2 million expansion proposal on Monday.",
        "required": [
            ("Board", ["board"]),
            ("Amount", ["$2 million", "2 million dollars"]),
            ("Expansion proposal", ["expansion proposal"]),
            ("Monday", ["Monday"]),
        ],
        "negation": [
            "did not approve", "declined to approve",
            "refused to approve", "didn't approve",
        ],
        "forbidden": ["the board approved", "board approved"],
    },
    {
        "name": "Numerical range",
        "original": "Between 12 and 18 employees attended the three-day training program in Chicago.",
        "required": [
            ("Lower bound", ["12"]),
            ("Upper bound", ["18"]),
            ("Employees", ["employees"]),
            ("Three-day duration", ["three-day", "three days"]),
            ("Chicago", ["Chicago"]),
        ],
    },
    {
        "name": "Temporal order",
        "original": "After acquiring Westlake Systems in March, Orion Technologies launched a new software platform in June.",
        "required": [
            ("Westlake Systems", ["Westlake Systems"]),
            ("March", ["March"]),
            ("Orion Technologies", ["Orion Technologies"]),
            ("Software platform", ["software platform"]),
            ("June", ["June"]),
        ],
        "temporal": [
            "after acquiring Westlake Systems",
            "after the acquisition of Westlake Systems",
            "following the acquisition of Westlake Systems",
            "acquired Westlake Systems in March and launched",
            "acquired Westlake Systems on March and launched",
        ],
    },
    {
        "name": "Multiple entities",
        "original": "Northstar Logistics increased its fleet by 20 percent, while Harbor Freight reduced its fleet by 5 percent.",
        "required": [
            ("Northstar Logistics", ["Northstar Logistics"]),
            ("20 percent", ["20 percent", "20%"]),
            ("Harbor Freight", ["Harbor Freight"]),
            ("5 percent", ["5 percent", "5%"]),
        ],
        "relationship": [
            "Northstar Logistics increased its fleet by 20",
            "Northstar Logistics expanded its fleet by 20",
        ],
    },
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

    for name, alternatives in example["required"]:
        checks.append((name, contains_any(rewritten, alternatives)))

    if "temporal" in example:
        checks.append((
            "Preserves temporal order",
            contains_any(rewritten, example["temporal"]),
        ))

    if "negation" in example:
        checks.append((
            "Preserves negation",
            contains_any(rewritten, example["negation"]),
        ))
        checks.append((
            "Does not reverse negation",
            not contains_any(rewritten, example["forbidden"]),
        ))

    if "relationship" in example:
        checks.append((
            "Preserves entity relationships",
            contains_any(rewritten, example["relationship"]),
        ))

    return checks


def unsupported_terms(text):
    return [term for term in UNSUPPORTED_TERMS if term in text.lower()]


def run_evaluation(washer_name, washer, examples=None):
    if examples is None:
        examples = EXAMPLES
    if not examples:
        raise ValueError("Dataset must not be empty.")

    results = []
    total_checks = 0
    passed_checks = 0
    exact_fallbacks = 0
    rewrites = 0
    unsupported_outputs = 0

    for example in examples:
        original = example["original"]
        rewritten = washer.rewrite(original)

        checks = evaluate(example, rewritten)
        fallback = normalize(original) == normalize(rewritten)
        unsupported = unsupported_terms(rewritten)

        total_checks += len(checks)
        passed_checks += sum(passed for _, passed in checks)
        exact_fallbacks += int(fallback)
        rewrites += int(not fallback)
        unsupported_outputs += int(bool(unsupported))

        print(f"\n--- {washer_name}: {example['name']} ---")
        print("Original:", original)
        print("Rewritten:", rewritten)

        for name, passed in checks:
            print(f"{'PASS' if passed else 'FAIL'}: {name}")

        print("Exact fallback:", fallback)
        print("Unsupported terms:", unsupported or "None")

        results.append({
            "name": example["name"],
            "original": original,
            "rewritten": rewritten,
            "fact_checks": [
                {"name": name, "passed": passed}
                for name, passed in checks
            ],
            "exact_fallback": fallback,
            "unsupported_terms": unsupported,
        })

    count = len(examples)

    return {
        "washer": washer_name,
        "examples": count,
        "fact_checks_passed": passed_checks,
        "fact_checks_total": total_checks,
        "fact_preservation_percent": round(
            passed_checks / total_checks * 100, 2
        ),
        "meaningful_rewrites": rewrites,
        "meaningful_rewrite_rate_percent": round(
            rewrites / count * 100, 2
        ),
        "exact_fallbacks": exact_fallbacks,
        "exact_fallback_rate_percent": round(
            exact_fallbacks / count * 100, 2
        ),
        "outputs_with_unsupported_terms": unsupported_outputs,
        "unsupported_term_rate_percent": round(
            unsupported_outputs / count * 100, 2
        ),
        "results": results,
    }


def main():
    all_results = {}

    print("\n========== DIRECT WASHER ==========")
    direct = DirectWasher()
    all_results["direct"] = run_evaluation("direct", direct)

    del direct
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n========== FACTS-ONLY WASHER ==========")
    facts_only = FactsOnlyWasher(FactsOnlyConfig())
    all_results["facts_only"] = run_evaluation(
        "facts_only", facts_only
    )

    output_path = Path("washer_comparison.json")
    output_path.write_text(
        json.dumps(all_results, indent=2),
        encoding="utf-8",
    )

    print("\n========== COMPARISON SUMMARY ==========")

    for name, result in all_results.items():
        print(f"\n{name.upper()}")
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

    print(f"\nSaved comparison to: {output_path}")


if __name__ == "__main__":
    main()
