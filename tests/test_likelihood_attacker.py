import math

from src.attacker.likelihood import LikelihoodAttacker


def main():
    attacker = LikelihoodAttacker(seed=42)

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

        score_a = result["score_a"]
        score_b = result["score_b"]

        print(f"\nExample: {name}")
        print("Released text:", released)

        print(
            "Log-likelihood A:",
            round(score_a["total_log_likelihood"], 4),
        )

        print(
            "Log-likelihood B:",
            round(score_b["total_log_likelihood"], 4),
        )

        print(
            "Prediction:",
            result["predicted_source"],
        )

        assert result["prediction"] in (0, 1)

        for score in (score_a, score_b):
            assert math.isfinite(
                score["total_log_likelihood"]
            )

            assert score["total_log_likelihood"] <= 0
            assert score["target_tokens"] > 0

        assert (
            score_a["target_tokens"]
            == score_b["target_tokens"]
        )

        if expected is not None:
            correct = result["prediction"] == expected
            identity_correct += int(correct)

            print("Correct:", correct)

    forward = attacker.predict(
        candidate_a,
        candidate_b,
        candidate_a,
    )

    reverse = attacker.predict(
        candidate_b,
        candidate_a,
        candidate_a,
    )

    assert math.isclose(
        forward["log_likelihood_ratio"],
        -reverse["log_likelihood_ratio"],
        abs_tol=1e-4,
    )

    print("\nCandidate order consistency: PASS")

    try:
        attacker.predict("", candidate_b, candidate_a)
    except ValueError:
        print("Invalid input handling: PASS")
    else:
        raise AssertionError(
            "Empty input should raise ValueError."
        )

    print("\nFinal summary:")
    print(f"Identity accuracy: {identity_correct}/2")
    print("Likelihood attacker interface: PASS")


if __name__ == "__main__":
    main()