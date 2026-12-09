import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

RESULTS_DIR = Path("experiments/results")

EXPERIMENTS = [
    (
        "Direct baseline",
        "development_direct.json",
        "direct",
    ),
    (
        "Facts-only V1",
        "development_facts_only.json",
        "facts_only",
    ),
    (
        "Source-assisted V2",
        "development_facts_only_v2.json",
        "facts_only",
    ),
    (
        "Strict facts-only V2",
        "development_facts_only_strict_v2.json",
        "facts_only_strict",
    ),
    (
        "Source-assisted V3",
        "development_facts_only_v3.json",
        "facts_only",
    ),
    (
        "Strict facts-only V3",
        "development_facts_only_strict_v3.json",
        "facts_only_strict",
    ),
]


class SemanticEvaluator:
    def __init__(self):
        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Loading NLI model: {MODEL_NAME}")
        print(f"Device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(MODEL_NAME)
        )

        self.model.to(self.device)
        self.model.eval()

        self.labels = {
            int(index): str(label).lower()
            for index, label
            in self.model.config.id2label.items()
        }

        expected = {
            "entailment",
            "neutral",
            "contradiction",
        }

        if set(self.labels.values()) != expected:
            raise ValueError(
                f"Unexpected NLI labels: {self.labels}"
            )

        print(f"Model labels: {self.labels}")

    def predict(self, premises, hypotheses):
        inputs = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )

        if inputs["input_ids"].shape[1] > 512:
            raise ValueError(
                "NLI input exceeds 512 tokens."
            )

        inputs = inputs.to(self.device)

        with torch.inference_mode():
            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits.float(),
                dim=-1,
            ).cpu()

        predictions = []

        for row in probabilities:
            scores = {
                self.labels[index]: float(score)
                for index, score in enumerate(row)
            }

            label = max(scores, key=scores.get)

            predictions.append({
                "label": label,
                "scores": scores,
            })

        return predictions

    def evaluate_batch(self, examples):
        originals = [
            example["original"]
            for example in examples
        ]

        rewrites = [
            example["rewritten"]
            for example in examples
        ]

        forward = self.predict(
            originals,
            rewrites,
        )

        backward = self.predict(
            rewrites,
            originals,
        )

        results = []

        for example, fwd, bwd in zip(
            examples,
            forward,
            backward,
        ):
            equivalent = (
                fwd["label"] == "entailment"
                and bwd["label"] == "entailment"
            )

            contradiction = (
                fwd["label"] == "contradiction"
                or bwd["label"] == "contradiction"
            )

            possible_addition = (
                fwd["label"] == "neutral"
            )

            possible_omission = (
                bwd["label"] == "neutral"
            )

            confidence = min(
                fwd["scores"]["entailment"],
                bwd["scores"]["entailment"],
            )

            changed = not example["exact_fallback"]

            lexical_pass = all(
                check["passed"]
                for check in example["fact_checks"]
            )

            results.append({
                "name": example["name"],
                "original": example["original"],
                "rewritten": example["rewritten"],
                "forward": fwd,
                "backward": bwd,
                "semantic_equivalence": equivalent,
                "contradiction": contradiction,
                "possible_addition": possible_addition,
                "possible_omission": possible_omission,
                "bidirectional_confidence": confidence,
                "changed": changed,
                "equivalent_and_changed": (
                    equivalent and changed
                ),
                "all_lexical_checks_passed": lexical_pass,
                "unsupported_terms": example[
                    "unsupported_terms"
                ],
            })

        return results


def percentage(count, total):
    return round(count / total * 100, 2)


def summarize(name, results):
    total = len(results)

    if not total:
        raise ValueError("No examples to summarize.")

    equivalent = sum(
        row["semantic_equivalence"]
        for row in results
    )

    contradictions = sum(
        row["contradiction"]
        for row in results
    )

    additions = sum(
        row["possible_addition"]
        for row in results
    )

    omissions = sum(
        row["possible_omission"]
        for row in results
    )

    equivalent_and_changed = sum(
        row["equivalent_and_changed"]
        for row in results
    )

    lexical_semantic_disagreements = sum(
        row["all_lexical_checks_passed"]
        != row["semantic_equivalence"]
        for row in results
    )

    mean_confidence = sum(
        row["bidirectional_confidence"]
        for row in results
    ) / total

    return {
        "implementation": name,
        "examples": total,
        "equivalent_count": equivalent,
        "semantic_equivalence_percent": percentage(
            equivalent,
            total,
        ),
        "contradiction_count": contradictions,
        "contradiction_percent": percentage(
            contradictions,
            total,
        ),
        "possible_addition_percent": percentage(
            additions,
            total,
        ),
        "possible_omission_percent": percentage(
            omissions,
            total,
        ),
        "mean_bidirectional_confidence": round(
            mean_confidence,
            4,
        ),
        "equivalent_and_changed_count": (
            equivalent_and_changed
        ),
        "equivalent_and_changed_percent": percentage(
            equivalent_and_changed,
            total,
        ),
        "lexical_semantic_disagreements": (
            lexical_semantic_disagreements
        ),
    }


def save_json(path, data):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def save_review_csv(path, all_results):
    fieldnames = [
        "implementation",
        "name",
        "original",
        "rewritten",
        "forward_label",
        "backward_label",
        "semantic_equivalence",
        "contradiction",
        "all_lexical_checks_passed",
        "changed",
        "confidence",
        "human_equivalent",
        "human_error_type",
        "human_notes",
    ]

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for name, results in all_results.items():
            for row in results:
                writer.writerow({
                    "implementation": name,
                    "name": row["name"],
                    "original": row["original"],
                    "rewritten": row["rewritten"],
                    "forward_label": row[
                        "forward"
                    ]["label"],
                    "backward_label": row[
                        "backward"
                    ]["label"],
                    "semantic_equivalence": row[
                        "semantic_equivalence"
                    ],
                    "contradiction": row[
                        "contradiction"
                    ],
                    "all_lexical_checks_passed": row[
                        "all_lexical_checks_passed"
                    ],
                    "changed": row["changed"],
                    "confidence": round(
                        row["bidirectional_confidence"],
                        4,
                    ),
                    "human_equivalent": "",
                    "human_error_type": "",
                    "human_notes": "",
                })


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError(
            "Batch size must be positive."
        )

    if args.limit is not None and args.limit < 1:
        raise ValueError(
            "Limit must be positive."
        )

    evaluator = SemanticEvaluator()

    summaries = []
    all_results = {}

    suffix = (
        "_test"
        if args.limit is not None
        else ""
    )

    output_path = RESULTS_DIR / (
        f"development_semantic_results{suffix}.json"
    )

    summary_path = RESULTS_DIR / (
        f"development_semantic_summary{suffix}.json"
    )

    review_path = RESULTS_DIR / (
        f"development_semantic_review{suffix}.csv"
    )

    for name, filename, key in EXPERIMENTS:
        path = RESULTS_DIR / filename

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        examples = data[key]["results"]

        if args.limit is not None:
            examples = examples[:args.limit]

        print(f"\nImplementation: {name}")
        print(f"Examples: {len(examples)}")

        results = []

        for start in range(
            0,
            len(examples),
            args.batch_size,
        ):
            batch = examples[
                start:start + args.batch_size
            ]

            results.extend(
                evaluator.evaluate_batch(batch)
            )

            print(
                f"Processed: "
                f"{len(results)}/{len(examples)}"
            )

        summary = summarize(name, results)

        summaries.append(summary)
        all_results[name] = results

        save_json(
            output_path,
            {
                "model": MODEL_NAME,
                "label_mapping": evaluator.labels,
                "implementations": all_results,
            },
        )

        save_json(
            summary_path,
            summaries,
        )

        print(
            "Semantic equivalence: "
            f"{summary['semantic_equivalence_percent']}%"
        )

        print(
            "Contradictions: "
            f"{summary['contradiction_percent']}%"
        )

        print(
            "Equivalent and changed: "
            f"{summary['equivalent_and_changed_percent']}%"
        )

    save_review_csv(
        review_path,
        all_results,
    )

    print("\nFinal semantic comparison:")

    print(
        f"{'Implementation':26s}"
        f"{'Equivalent':>12s}"
        f"{'Contradict':>12s}"
        f"{'Changed+Eq':>12s}"
        f"{'Confidence':>12s}"
    )

    for row in summaries:
        print(
            f"{row['implementation']:26s}"
            f"{row['semantic_equivalence_percent']:11.2f}%"
            f"{row['contradiction_percent']:11.2f}%"
            f"{row['equivalent_and_changed_percent']:11.2f}%"
            f"{row['mean_bidirectional_confidence']:12.4f}"
        )

    print(f"\nDetailed results: {output_path}")
    print(f"Summary: {summary_path}")
    print(f"Manual review: {review_path}")


if __name__ == "__main__":
    main()