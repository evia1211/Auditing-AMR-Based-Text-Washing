import argparse
import json

from pathlib import Path

from src.attacker.likelihood import LikelihoodAttacker
from src.game.source_choice import attack_trial
from src.evaluation.metrics import summarize_trials


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if input_path.resolve() == output_path.resolve():
        raise ValueError(
            "Input and output must be different files."
        )

    original = json.loads(
        input_path.read_text(encoding="utf-8-sig")
    )

    attacker = LikelihoodAttacker(
        seed=args.seed
    )

    report = {
        **original,
        "attacker": "surrogate_likelihood",
        "attacker_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "attacker_seed": args.seed,
        "likelihood_type": (
            "conditional target-token log-likelihood"
        ),
        "configurations": {},
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, configuration in (
        original["configurations"].items()
    ):
        print(f"\nConfiguration: {name}")

        results = []
        trials = configuration["results"]

        for index, trial in enumerate(
            trials,
            start=1,
        ):
            attacked = attack_trial(
                trial,
                attacker,
            )

            results.append(attacked)

            print(
                f"Trial: {index}/{len(trials)} | "
                f"Correct: {attacked['correct']}"
            )

        report["configurations"][name] = {
            "summary": summarize_trials(results),
            "results": results,
        }

        output_path.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    print("\nFinal summary:")

    for name, configuration in (
        report["configurations"].items()
    ):
        summary = configuration["summary"]

        print(f"\nConfiguration: {name}")
        print("Trials:", summary["trials"])
        print("Accuracy:", summary["accuracy_percent"], "%")

        print(
            "Semantic preservation:",
            summary.get("semantic_equivalence_percent"),
            "%",
        )

        print(
            "Accuracy on equivalent outputs:",
            summary.get("accuracy_on_equivalent_percent"),
            "%",
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()