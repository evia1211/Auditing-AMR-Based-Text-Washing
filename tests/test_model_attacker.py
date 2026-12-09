from src.attacker.model_based import ModelBasedAttacker


def main():
    attacker = ModelBasedAttacker(seed=42)

    candidate_a = (
        "On Thursday, the clinic opens at 10 AM."
    )

    candidate_b = (
        "Opening time for the clinic on Thursday "
        "is 10 AM."
    )

    examples = [
        ("Identity A", candidate_a, 0),
        ("Identity B", candidate_b, 1),
        (
            "Rewritten text",
            "The clinic opens at 10 AM on Thursday.",
            None,
        ),
    ]

    identity_correct = 0

    for name, released, expected in examples:
        result = attacker.predict(
            candidate_a,
            candidate_b,
            released,
        )

        print(f"\nExample: {name}")
        print("Released text:", released)
        print("Score A:", round(result["score_a"], 4))
        print("Score B:", round(result["score_b"], 4))
        print("Prediction:", result["predicted_source"])

        assert result["prediction"] in (0, 1)

        assert abs(
            result["score_a"]
            + result["score_b"]
            - 1.0
        ) < 1e-5

        if expected is not None:
            correct = result["prediction"] == expected
            identity_correct += int(correct)

            print("Correct:", correct)

    print("\nFinal summary:")
    print(f"Identity accuracy: {identity_correct}/2")
    print("Model attacker interface: PASS")


if __name__ == "__main__":
    main()