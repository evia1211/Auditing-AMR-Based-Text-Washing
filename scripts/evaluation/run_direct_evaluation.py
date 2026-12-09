
import json
import random
from pathlib import Path
from dataclasses import asdict

import torch

from src.washer.direct.washer import DirectWasher


def main():
    seed = 42

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    input_path = Path("data/evaluation/direct_test.json")
    output_path = Path("experiments/results/direct_baseline.json")

    with input_path.open("r", encoding="utf-8") as file:
        examples = json.load(file)

    washer = DirectWasher()

    results = []

    for example in examples:
        original = example["text"]
        rewritten = washer.rewrite(original)

        results.append({
            "id": example["id"],
            "original": original,
            "rewritten": rewritten,
        })

        print(f"\n[{example['id']}]")
        print("Original: ", original)
        print("Rewritten:", rewritten)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "model": washer.config.model_name,
        "seed": seed,
        "settings": asdict(washer.config),
        "results": results,
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(results)} results to: {output_path}")


if __name__ == "__main__":
    main()
