def evaluate_preservation(
    results,
    evaluator,
    batch_size=8,
):
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    evaluated = []

    for start in range(0, len(results), batch_size):
        batch = results[start:start + batch_size]

        originals = [
            row["selected_text"]
            for row in batch
        ]

        releases = [
            row["released_text"]
            for row in batch
        ]

        forward = evaluator.predict(
            originals,
            releases,
        )

        backward = evaluator.predict(
            releases,
            originals,
        )

        for row, fwd, bwd in zip(
            batch, forward, backward
        ):
            equivalent = (
                fwd["label"] == "entailment"
                and bwd["label"] == "entailment"
            )

            evaluated.append({
                **row,
                "semantic_equivalence": equivalent,
                "semantic_forward": fwd,
                "semantic_backward": bwd,
                "semantic_confidence": min(
                    fwd["scores"]["entailment"],
                    bwd["scores"]["entailment"],
                ),
            })

    return evaluated