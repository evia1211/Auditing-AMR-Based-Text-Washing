import argparse

from src.washer import FactsOnlyConfig, create_washer


EXAMPLES = [
    {
        "name": "Temporal order",
        "text": (
            "The technician inspected the engine "
            "before replacing the damaged valve."
        ),
    },
    {
        "name": "Entity attribution",
        "text": (
            "Alice borrowed a laptop from Daniel "
            "and lent a monitor to Sarah."
        ),
    },
    {
        "name": "Necessary condition",
        "text": (
            "Visitors may enter the archive only if "
            "they present a valid identification card."
        ),
    },
    {
        "name": "Future event",
        "text": (
            "The committee approved the project in March. "
            "Construction will begin in October "
            "and will take eight months."
        ),
    },
    {
        "name": "Uncertainty and attribution",
        "text": (
            "The scientists estimate that approximately "
            "200 birds may migrate through the region."
        ),
    },
    {
        "name": "Causal relationship",
        "text": (
            "The power outage interrupted the experiment "
            "because the backup generator failed."
        ),
    },
    {
        "name": "Negation",
        "text": (
            "The inspector did not find any damage "
            "to the northern wall."
        ),
    },
    {
        "name": "Numerical range",
        "text": (
            "The repair is expected to take "
            "between four and six business days."
        ),
    },
]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--strict",
        action="store_true",
    )

    args = parser.parse_args()

    config = FactsOnlyConfig(
        strict_facts_only=args.strict
    )

    washer = create_washer(
        "facts_only",
        config,
    )

    print(
        "\nMode:",
        "Strict facts-only"
        if args.strict
        else "Source-assisted facts-only",
    )

    for index, example in enumerate(EXAMPLES, start=1):
        original = example["text"]

        rewritten = washer.rewrite(original)

        print(f"\nExample {index}: {example['name']}")

        print("\nOriginal:")
        print(original)

        print("\nExtracted facts:")
        print(washer.last_facts)

        print("\nRewritten:")
        print(rewritten)

    print(f"\nCompleted {len(EXAMPLES)} examples.")


if __name__ == "__main__":
    main()