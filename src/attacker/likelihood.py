import random

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


class LikelihoodAttacker:
    def __init__(
        self,
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        seed=42,
    ):
        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.random = random.Random(seed)

        dtype = (
            torch.float16
            if self.device == "cuda"
            else torch.float32
        )

        print(f"Loading likelihood attacker: {model_name}")
        print(f"Device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
        )

        self.model.to(self.device)
        self.model.eval()

    def score(self, candidate, released_text):
        messages = [
            {
                "role": "system",
                "content": (
                    "Rewrite the supplied text while "
                    "preserving its factual meaning. "
                    "Return only the rewritten text."
                ),
            },
            {
                "role": "user",
                "content": candidate,
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        prompt_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=False,
        )

        target_ids = self.tokenizer.encode(
            released_text,
            add_special_tokens=False,
        )

        if not target_ids:
            raise ValueError("Released text has no tokens.")

        input_ids = torch.tensor(
            [prompt_ids + target_ids],
            dtype=torch.long,
            device=self.device,
        )

        prompt_length = len(prompt_ids)
        target_length = len(target_ids)

        with torch.inference_mode():
            logits = self.model(
                input_ids=input_ids,
                use_cache=False,
            ).logits

            target_logits = logits[
                0,
                prompt_length - 1:
                prompt_length + target_length - 1,
                :,
            ].float()

            log_probs = torch.log_softmax(
                target_logits,
                dim=-1,
            )

            targets = torch.tensor(
                target_ids,
                dtype=torch.long,
                device=self.device,
            )

            token_log_probs = log_probs.gather(
                dim=-1,
                index=targets.unsqueeze(-1),
            ).squeeze(-1)

            total = token_log_probs.sum().item()
            mean = token_log_probs.mean().item()

        return {
            "total_log_likelihood": total,
            "mean_log_likelihood": mean,
            "target_tokens": target_length,
        }

    def predict(
        self,
        candidate_a,
        candidate_b,
        released_text,
    ):
        for text in (
            candidate_a,
            candidate_b,
            released_text,
        ):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    "All inputs must be non-empty strings."
                )

        score_a = self.score(
            candidate_a,
            released_text,
        )

        score_b = self.score(
            candidate_b,
            released_text,
        )

        difference = (
            score_a["total_log_likelihood"]
            - score_b["total_log_likelihood"]
        )

        tie = abs(difference) <= 1e-6

        if tie:
            prediction = self.random.randint(0, 1)
        elif difference > 0:
            prediction = 0
        else:
            prediction = 1

        return {
            "prediction": prediction,
            "predicted_source": (
                "A" if prediction == 0 else "B"
            ),
            "score_a": score_a,
            "score_b": score_b,
            "score_margin": abs(difference),
            "log_likelihood_ratio": difference,
            "tie": tie,
        }