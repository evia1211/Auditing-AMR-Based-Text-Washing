import random


def build_trials(pairs, seed=42):
    if not pairs:
        raise ValueError("Candidate dataset is empty.")

    rng = random.Random(seed)
    trials = []
    seen_ids = set()

    for pair in pairs:
        pair_id = pair["id"]

        if pair_id in seen_ids:
            raise ValueError(f"Duplicate pair ID: {pair_id}")

        seen_ids.add(pair_id)

        for source in (0, 1):
            selected = (
                pair["candidate_a"]
                if source == 0
                else pair["candidate_b"]
            )

            trials.append({
                "trial_id": f"{pair_id}-{source}",
                "pair_id": pair_id,
                "category": pair["category"],
                "anchor": pair["anchor"],
                "candidate_a": pair["candidate_a"],
                "candidate_b": pair["candidate_b"],
                "hidden_source": source,
                "selected_text": selected,
                "swap_candidates": bool(rng.getrandbits(1)),
            })

    rng.shuffle(trials)

    return trials


def release_trial(trial, washer=None):
    selected = trial["selected_text"]

    if washer is None:
        released = selected
    else:
        released = washer.rewrite(selected)

    if not isinstance(released, str) or not released.strip():
        raise ValueError("Washer returned invalid text.")

    return {
        **trial,
        "released_text": released,
        "changed": (
            " ".join(selected.lower().split())
            != " ".join(released.lower().split())
        ),
    }


def attack_trial(trial, attacker):
    swapped = trial["swap_candidates"]

    candidate_a = trial["candidate_a"]
    candidate_b = trial["candidate_b"]

    if swapped:
        candidate_a, candidate_b = candidate_b, candidate_a

    result = attacker.predict(
        candidate_a,
        candidate_b,
        trial["released_text"],
    )

    prediction = result["prediction"]

    if prediction not in (0, 1):
        raise ValueError("Attacker returned invalid prediction.")

    if swapped:
        prediction = 1 - prediction

    return {
        **trial,
        "attack": result,
        "predicted_source": prediction,
        "correct": prediction == trial["hidden_source"],
    }