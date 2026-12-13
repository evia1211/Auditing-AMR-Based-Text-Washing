import random
import math


def signed_evidence(row, attacker_type):
    attack = row["attack"]

    if attacker_type == "similarity":
        score_a = attack["score_a"]["combined_score"]
        score_b = attack["score_b"]["combined_score"]

        evidence = score_a - score_b

    elif attacker_type == "model_based":
        score_a = max(attack["score_a"], 1e-8)
        score_b = max(attack["score_b"], 1e-8)

        evidence = math.log(score_a / score_b)

    elif attacker_type == "surrogate_likelihood":
        evidence = attack["log_likelihood_ratio"]

    else:
        raise ValueError(
            f"Unknown attacker: {attacker_type}"
        )

    if row["swap_candidates"]:
        evidence = -evidence

    return evidence


def index_trials(results):
    indexed = {}

    for row in results:
        pair_id = row["pair_id"]
        source = row["hidden_source"]

        if source not in (0, 1):
            raise ValueError("Invalid source label.")

        key = (pair_id, source)

        if key in indexed:
            raise ValueError(
                f"Duplicate trial: {key}"
            )

        indexed[key] = row

    pair_ids = sorted({
        row["pair_id"]
        for row in results
    })

    for pair_id in pair_ids:
        for source in (0, 1):
            if (pair_id, source) not in indexed:
                raise ValueError(
                    f"Missing trial: {pair_id}, {source}"
                )

    return indexed, pair_ids


def evaluate_sessions(
    results,
    attacker_type,
    session_size,
    repetitions=100,
    seed=42,
):
    indexed, pair_ids = index_trials(results)

    if session_size < 1:
        raise ValueError(
            "Session size must be positive."
        )

    if session_size > len(pair_ids):
        raise ValueError(
            "Session size exceeds available pairs."
        )

    if repetitions < 2 or repetitions % 2:
        raise ValueError(
            "Repetitions must be positive and even."
        )

    rng = random.Random(seed)
    tie_rng = random.Random(seed + 1)

    sources = [0, 1] * (repetitions // 2)
    rng.shuffle(sources)

    sessions = []

    for index, source in enumerate(sources):
        selected_pairs = rng.sample(
            pair_ids,
            session_size,
        )

        rows = [
            indexed[(pair_id, source)]
            for pair_id in selected_pairs
        ]

        evidence = [
            signed_evidence(row, attacker_type)
            for row in rows
        ]

        total_evidence = sum(evidence)

        tie = abs(total_evidence) <= 1e-8

        if tie:
            prediction = tie_rng.randint(0, 1)
        elif total_evidence > 0:
            prediction = 0
        else:
            prediction = 1

        sessions.append({
            "session_id": index,
            "session_size": session_size,
            "pair_ids": selected_pairs,
            "hidden_source": source,
            "predicted_source": prediction,
            "correct": prediction == source,
            "evidence": evidence,
            "total_evidence": total_evidence,
            "tie": tie,
            "all_equivalent": all(
                row.get("semantic_equivalence", False)
                for row in rows
            ),
        })

    correct = sum(
        session["correct"]
        for session in sessions
    )

    equivalent = [
        session
        for session in sessions
        if session["all_equivalent"]
    ]

    accuracy = correct / repetitions

    return {
        "summary": {
            "session_size": session_size,
            "sessions": repetitions,
            "correct": correct,
            "accuracy_percent": round(
                accuracy * 100, 2
            ),
            "absolute_advantage_percentage_points": round(
                abs(accuracy - 0.5) * 100, 2
            ),
            "all_equivalent_sessions": len(equivalent),
            "all_equivalent_percent": round(
                len(equivalent) / repetitions * 100, 2
            ),
            "accuracy_on_equivalent_sessions_percent": (
                round(
                    sum(s["correct"] for s in equivalent)
                    / len(equivalent) * 100,
                    2,
                )
                if equivalent else None
            ),
        },
        "sessions": sessions,
    }