def summarize_trials(results):
    total = len(results)

    if total == 0:
        raise ValueError("No trials to summarize.")

    correct = sum(row["correct"] for row in results)
    changed = sum(row["changed"] for row in results)

    ties = sum(
        row["attack"].get("tie", False)
        for row in results
    )

    accuracy = correct / total

    summary = {
        "trials": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": accuracy,
        "accuracy_percent": round(accuracy * 100, 2),
        "chance_level_percent": 50.0,
        "advantage_percentage_points": round(
            (accuracy - 0.5) * 100, 2
        ),
        "absolute_advantage_percentage_points": round(
            abs(accuracy - 0.5) * 100, 2
        ),
        "changed_count": changed,
        "rewrite_rate_percent": round(
            changed / total * 100, 2
        ),
        "ties": ties,
        "tie_rate_percent": round(
            ties / total * 100, 2
        ),
    }

    if all("semantic_equivalence" in row for row in results):
        equivalent = sum(
            row["semantic_equivalence"]
            for row in results
        )

        correct_equivalent = sum(
            row["correct"] and row["semantic_equivalence"]
            for row in results
        )

        summary.update({
            "semantically_equivalent": equivalent,
            "semantic_equivalence_percent": round(
                equivalent / total * 100, 2
            ),
            "accuracy_on_equivalent_percent": (
                round(correct_equivalent / equivalent * 100, 2)
                if equivalent else None
            ),
        })

    return summary