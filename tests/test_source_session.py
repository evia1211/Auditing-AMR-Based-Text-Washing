from src.game.source_session import (
    signed_evidence,
    evaluate_sessions,
)


def main():
    results = []

    for pair_id in ("test-001", "test-002", "test-003"):
        for source in (0, 1):
            for_swap = source == 1

            results.append({
                "pair_id": pair_id,
                "hidden_source": source,
                "swap_candidates": for_swap,
                "semantic_equivalence": True,
                "attack": {
                    "score_a": {
                        "combined_score": 1.0,
                    },
                    "score_b": {
                        "combined_score": 0.0,
                    },
                },
            })

    assert signed_evidence(
        results[0],
        "similarity",
    ) == 1.0

    assert signed_evidence(
        results[1],
        "similarity",
    ) == -1.0

    print("Candidate order correction: PASS")

    evaluated = evaluate_sessions(
        results,
        "similarity",
        session_size=2,
        repetitions=100,
        seed=42,
    )

    summary = evaluated["summary"]

    assert summary["accuracy_percent"] == 100.0
    assert summary["all_equivalent_percent"] == 100.0

    print("Session accuracy: PASS")

    sessions = evaluated["sessions"]

    assert sum(
        s["hidden_source"] == 0
        for s in sessions
    ) == 50

    assert sum(
        s["hidden_source"] == 1
        for s in sessions
    ) == 50

    print("Balanced hidden sources: PASS")

    for session in sessions:
        assert len(
            set(session["pair_ids"])
        ) == 2

    print("Distinct pairs within sessions: PASS")

    repeated = evaluate_sessions(
        results,
        "similarity",
        session_size=2,
        repetitions=100,
        seed=42,
    )

    assert evaluated == repeated

    print("Reproducibility: PASS")

    try:
        evaluate_sessions(
            results,
            "similarity",
            session_size=4,
        )
    except ValueError:
        print("Invalid session size: PASS")
    else:
        raise AssertionError(
            "Invalid size should raise ValueError."
        )

    print("\nFinal summary:")
    print("All source-session tests passed.")


if __name__ == "__main__":
    main()