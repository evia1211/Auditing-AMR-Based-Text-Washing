import argparse
import json

from pathlib import Path

from src.game.source_session import evaluate_sessions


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
        "--sizes",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8, 16],
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=100,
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
            "Input and output must be different."
        )

    original = json.loads(
        input_path.read_text(
            encoding="utf-8-sig"
        )
    )

    attacker_type = original["attacker"]

    report = {
        "input": str(input_path),
        "attacker": attacker_type,
        "seed": args.seed,
        "repetitions": args.repetitions,
        "session_sizes": args.sizes,
        "configurations": {},
    }

    for name, configuration in (
        original["configurations"].items()
    ):
        print(f"\nConfiguration: {name}")

        results = configuration["results"]

        report["configurations"][name] = {}

        for size in args.sizes:
            evaluated = evaluate_sessions(
                results=results,
                attacker_type=attacker_type,
                session_size=size,
                repetitions=args.repetitions,
                seed=args.seed,
            )

            report["configurations"][name][
                str(size)
            ] = evaluated

            summary = evaluated["summary"]

            print(
                f"Session size: {size} | "
                f"Accuracy: "
                f"{summary['accuracy_percent']}% | "
                f"All equivalent: "
                f"{summary['all_equivalent_percent']}%"
            )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nFinal summary:")
    print(f"Attacker: {attacker_type}")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()