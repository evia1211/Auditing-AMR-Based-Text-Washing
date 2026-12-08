import argparse
import gc

import torch

from src.washer import (
    FactsOnlyConfig,
    create_washer,
)


EXAMPLES = [
    (
        "The library extended its opening hours "
        "until 9 PM on weekdays."
    ),
    (
        "The committee did not approve the proposal "
        "during its meeting on Tuesday."
    ),
    (
        "The researchers estimate that approximately "
        "300 participants will attend the conference."
    ),
]


def initialize_washer(name):
    if name == "direct":
        return create_washer("direct")

    if name == "assisted":
        return create_washer(
            "facts_only",
            FactsOnlyConfig(
                strict_facts_only=False
            ),
        )

    if name == "strict":
        return create_washer(
            "facts_only",
            FactsOnlyConfig(
                strict_facts_only=True
            ),
        )

    raise ValueError(f"Unknown washer: {name}")


def test_washer(name):
    print(f"\nWasher: {name}")

    washer = initialize_washer(name)

    for index, original in enumerate(EXAMPLES, 1):
        rewritten = washer.rewrite(original)

        assert isinstance(rewritten, str)
        assert rewritten.strip()

        print(f"\nExample: {index}")
        print(f"Original: {original}")
        print(f"Rewritten: {rewritten}")
        print("Interface test: PASS")

    for invalid_input in ["", "   ", None]:
        try:
            washer.rewrite(invalid_input)
        except ValueError:
            continue

        raise AssertionError(
            "Washer accepted invalid input."
        )

    print("\nInvalid input tests: PASS")
    print(f"Integration status: {name} PASS")

    del washer
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--washer",
        choices=[
            "direct",
            "assisted",
            "strict",
            "all",
        ],
        default="all",
    )

    args = parser.parse_args()

    names = (
        ["direct", "assisted", "strict"]
        if args.washer == "all"
        else [args.washer]
    )

    for name in names:
        test_washer(name)

    print("\nFinal summary:")
    print("All requested integration tests passed.")


if __name__ == "__main__":
    main()