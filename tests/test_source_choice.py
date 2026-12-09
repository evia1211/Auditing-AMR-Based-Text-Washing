from src.attacker.similarity import SimilarityAttacker
from src.game.source_choice import (
    build_trials,
    release_trial,
    attack_trial,
)
from src.evaluation.metrics import summarize_trials
from src.evaluation.semantic import evaluate_preservation


class MockWasher:
    def __init__(self):
        self.received = []

    def rewrite(self, text):
        self.received.append(text)
        return text


class MockEvaluator:
    def predict(self, premises, hypotheses):
        assert len(premises) == len(hypotheses)

        return [
            {
                "label": "entailment",
                "scores": {
                    "entailment": 1.0,
                    "neutral": 0.0,
                    "contradiction": 0.0,
                },
            }
            for _ in premises
        ]


def main():
    pairs = [
        {
            "id": "test-001",
            "category": "basic",
            "anchor": "The museum opens at 8 AM.",
            "candidate_a": "At 8 AM, the museum opens.",
            "candidate_b": "The museum's opening time is 8 AM.",
        }
    ]

    trials = build_trials(pairs, seed=42)

    assert len(trials) == 2
    assert sorted(
        row["hidden_source"] for row in trials
    ) == [0, 1]

    print("Balanced source selection: PASS")

    assert trials == build_trials(pairs, seed=42)

    print("Reproducibility: PASS")

    washer = MockWasher()
    attacker = SimilarityAttacker(seed=42)

    results = []

    for trial in trials:
        for swap in (False, True):
            trial_copy = {
                **trial,
                "swap_candidates": swap,
            }

            released = release_trial(
                trial_copy,
                washer,
            )

            assert (
                washer.received[-1]
                == trial["selected_text"]
            )

            attacked = attack_trial(
                released,
                attacker,
            )

            assert attacked["correct"]

            results.append(attacked)

    print("Washer input isolation: PASS")
    print("Candidate order handling: PASS")
    print("Identity attacker accuracy: PASS")

    results = evaluate_preservation(
        results,
        MockEvaluator(),
    )

    summary = summarize_trials(results)

    assert summary["accuracy_percent"] == 100.0
    assert summary["semantic_equivalence_percent"] == 100.0
    assert summary["rewrite_rate_percent"] == 0.0

    print("Semantic evaluation: PASS")
    print("Metrics calculation: PASS")

    print("\nFinal summary:")
    print("All source-choice game tests passed.")


if __name__ == "__main__":
    main()