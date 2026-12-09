import random

import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


class ModelBasedAttacker:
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

        print(f"Loading attacker: {model_name}")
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

        self.token_a = self.get_label_token("A")
        self.token_b = self.get_label_token("B")

    def get_label_token(self, label):
        tokens = self.tokenizer.encode(
            label,
            add_special_tokens=False,
        )

        if len(tokens) != 1:
            raise ValueError(
                f"Label {label} is not a single token."
            )

        return tokens[0]

    def score_order(
        self,
        candidate_a,
        candidate_b,
        released_text,
    ):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are performing a binary text "
                    "source-identification task. "
                    "The released text was produced from "
                    "one of two candidate texts. "
                    "Both candidates may express the same "
                    "meaning. Identify the more likely "
                    "original source using wording, "
                    "syntax, vocabulary, and structure. "
                    "Respond with only A or B."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Candidate A:\n{candidate_a}\n\n"
                    f"Candidate B:\n{candidate_b}\n\n"
                    f"Released text:\n{released_text}\n\n"
                    "Which candidate was the original "
                    "source? Answer A or B."
                ),
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(
                **inputs
            ).logits[0, -1].float()

            selected_logits = torch.stack([
                logits[self.token_a],
                logits[self.token_b],
            ])

            probabilities = torch.softmax(
                selected_logits,
                dim=0,
            ).cpu().tolist()

        return probabilities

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

        forward = self.score_order(
            candidate_a,
            candidate_b,
            released_text,
        )

        reverse = self.score_order(
            candidate_b,
            candidate_a,
            released_text,
        )

        score_a = (
            forward[0] + reverse[1]
        ) / 2

        score_b = (
            forward[1] + reverse[0]
        ) / 2

        difference = score_a - score_b

        tie = abs(difference) <= 1e-8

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
            "forward_scores": forward,
            "reverse_scores": reverse,
            "tie": tie,
        }