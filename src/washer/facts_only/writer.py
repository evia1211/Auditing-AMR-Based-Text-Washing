
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import FactsOnlyConfig


class FactsOnlyWriter:
    def __init__(self, config: FactsOnlyConfig):
        self.config = config

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.writer_model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            config.writer_model_name,
            torch_dtype=torch.float16,
        )

        if config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = config.device

        self.model.to(self.device)
        self.model.eval()

    def _generate(self, messages: list[dict]) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_input_length,
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_output_length,
                do_sample=False,
                num_beams=4,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

        return self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()

    def write(self, facts: str, original_text: str | None = None) -> str:
        if not isinstance(facts, str) or not facts.strip():
            raise ValueError("Facts must be a non-empty string.")

        system_prompt = (
            "You are a precise factual paraphrasing system. "
            "Rewrite the original sentence using different wording "
            "and sentence structure, guided by the structured facts. "
            "The structured facts are the authoritative source of truth. "
            "\n\n"
            "STRICT PRESERVATION RULES:\n"
            "1. Preserve every named entity exactly.\n"
            "2. Preserve which entity performs each action.\n"
            "3. Preserve every entity-action-object relationship.\n"
            "4. Preserve all numbers, percentages, ranges, dates, "
            "times, locations, and durations.\n"
            "5. Preserve the order of events and their chronology.\n"
            "6. Preserve negation and polarity exactly.\n"
            "7. Preserve specific objects. For example, a fleet must "
            "remain a fleet, not become operations or efficiency.\n"
            "8. Do not add motivations, explanations, causes, "
            "opinions, emotions, evaluations, or conclusions.\n"
            "9. Do not add people, organizations, events, or details "
            "that are not explicitly supported by the facts.\n"
            "10. Do not change the meaning to make the sentence sound "
            "more positive or more natural.\n\n"
            "REWRITING RULES:\n"
            "- Change the sentence structure where possible.\n"
            "- Use synonyms only when their meanings are equivalent.\n"
            "- Do not merely repeat the original sentence.\n"
            "- Do not sacrifice factual accuracy for variety.\n"
            "- Return one complete sentence only.\n"
            "- Do not explain your answer."
        )

        user_content = (
            "STRUCTURED FACTS:\n"
            + facts.strip()
        )

        if original_text and original_text.strip():
            user_content += (
                "\n\nORIGINAL SENTENCE (for context only):\n"
                + original_text.strip()
            )

        user_content += (
            "\n\nWrite a factually equivalent paraphrase. "
            "Do not introduce any information beyond the facts."
        )

        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_content,
            },
        ]

        rewritten = self._generate(messages)

        if not rewritten or "\n" in rewritten:
            if original_text and original_text.strip():
                return original_text.strip()
            return facts.strip()

        prefixes = [
            "Rewritten sentence:",
            "Rewritten text:",
            "Here is the rewritten sentence:",
            "Here is the sentence:",
        ]

        for prefix in prefixes:
            if rewritten.lower().startswith(prefix.lower()):
                rewritten = rewritten[len(prefix):].strip()

        if not rewritten:
            if original_text and original_text.strip():
                return original_text.strip()
            return facts.strip()

        return rewritten
