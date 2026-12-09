from src.attacker.similarity import SimilarityAttacker


def main():
    attacker = SimilarityAttacker(seed=42)

    candidate_a = (
        "Beginning in April, the museum extended "
        "its Saturday opening hours to 8 PM."
    )

    candidate_b = (
        "The museum's Saturday closing time was "
        "extended to 8 PM starting in April."
    )

    examples = [
        {
            "name": "Identity source A",
            "released": candidate_a,
            "expected": 0,
        },
        {
            "name": "Identity source B",
            "released": candidate_b,
            "expected": 1,
        },
        {
            "name": "Rewritten source",
            "released": (
                "Starting in April, the museum "
                "will remain open until 8 PM "
                "on Saturdays."
            ),
            "expected": None,
        },
    ]

    for example in examples:
        result = attacker.predict(
            candidate_a,
            candidate_b,
            example["released"],
        )

        print(f"\nExample: {example['name']}")
        print("Candidate A:", candidate_a)
        print("Candidate B:", candidate_b)
        print("Released text:", example["released"])

        print(
            "Score A:",
            round(
                result["score_a"]["combined_score"],
                4,
            ),
        )

        print(
            "Score B:",
            round(
                result["score_b"]["combined_score"],
                4,
            ),
        )

        print(
            "Predicted source:",
            result["predicted_source"],
        )

        if example["expected"] is not None:
            assert (
                result["prediction"]
                == example["expected"]
            )

            print("Identity test: PASS")

    tie_result = attacker.predict(
        "Identical text.",
        "Identical text.",
        "Identical text.",
    )

    assert tie_result["tie"]
    assert tie_result["prediction"] in (0, 1)

    print("\nTie handling: PASS")

    try:
        attacker.predict("", candidate_b, candidate_a)
    except ValueError:
        print("Invalid input handling: PASS")
    else:
        raise AssertionError(
            "Empty input should raise ValueError."
        )

    print("\nFinal summary:")
    print("All attacker tests passed.")


if __name__ == "__main__":
    main()