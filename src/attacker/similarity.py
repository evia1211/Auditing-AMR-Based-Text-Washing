import random
import re

from collections import Counter
from difflib import SequenceMatcher


def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize(text):
    return re.findall(r"\w+", normalize(text))


def character_similarity(first, second):
    return SequenceMatcher(
        None,
        normalize(first),
        normalize(second),
        autojunk=False,
    ).ratio()


def word_similarity(first, second):
    first_tokens = Counter(tokenize(first))
    second_tokens = Counter(tokenize(second))

    overlap = sum(
        (first_tokens & second_tokens).values()
    )

    total = (
        sum(first_tokens.values())
        + sum(second_tokens.values())
    )

    if total == 0:
        return 0.0

    return 2 * overlap / total


class SimilarityAttacker:
    def __init__(
        self,
        character_weight=0.5,
        seed=42,
    ):
        if not 0 <= character_weight <= 1:
            raise ValueError(
                "Character weight must be between 0 and 1."
            )

        self.character_weight = character_weight
        self.random = random.Random(seed)

    def score(self, candidate, released_text):
        char_score = character_similarity(
            candidate,
            released_text,
        )

        word_score = word_similarity(
            candidate,
            released_text,
        )

        combined_score = (
            self.character_weight * char_score
            + (1 - self.character_weight) * word_score
        )

        return {
            "character_similarity": char_score,
            "word_similarity": word_score,
            "combined_score": combined_score,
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
            score_a["combined_score"]
            - score_b["combined_score"]
        )

        tie = abs(difference) <= 1e-12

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
            "tie": tie,
        }