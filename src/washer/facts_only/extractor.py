
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import FactsOnlyConfig


class FactExtractor:
    def __init__(self, config: FactsOnlyConfig):
        self.config = config

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.extractor_model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            config.extractor_model_name,
            torch_dtype=torch.float16,
        )

        if config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = config.device

        self.model.to(self.device)
        self.model.eval()

    def extract(self, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise factual extraction system. "
                    "Extract every fact explicitly stated in the input. "
                    "Preserve all entities, actors, actions, dates, times, durations, "
                    "locations, quantities, percentages, causes, and negations. "
                    "Preserve exact time expressions, including parts of the day "
                    "such as morning, afternoon, and evening. "
                    "Never omit a time expression just because it is not a clock time. "

                    "For every action, identify its actor and object. "
                    "The object must preserve the specific thing, activity, "
                    "program, event, proposal, product, or entity involved. "
                    "Do not replace a specific object with a generic category. "
                    "For example, preserve 'training program' rather than "
                    "replacing it with 'event' or inventing 'conference'. "
                    "If an action has a specific object, include it explicitly. "
                    "Never omit an object merely because other details are present. "
                    "Never assign an action to the wrong actor. "

                    "For every sentence containing multiple events, use this format:\n"
                    "EVENT 1:\n"
                    "ACTOR: [explicit actor]\n"
                    "ACTION: [action]\n"
                    "OBJECT: [affected entity or object]\n"
                    "DATE/TIME: [date or time, if stated]\n"
                    "POLARITY: [POSITIVE or NEGATIVE]\n"
                    "EVENT 2:\n"
                    "ACTOR: [explicit actor]\n"
                    "ACTION: [action]\n"
                    "OBJECT: [affected entity or object]\n"
                    "DATE/TIME: [date or time, if stated]\n"
                    "POLARITY: [POSITIVE or NEGATIVE]\n"
                    "TEMPORAL RELATION: EVENT 1 happened before EVENT 2.\n"

                    "List events in their actual chronological order, "
                    "not merely their order of mention. "
                    "Explicitly identify which event happened first and which happened later. "
                    "For words such as after, before, during, and while, "
                    "preserve the exact temporal relationship. "
                    "Do not describe sequential events as simultaneous. "
                    "Do not convert temporal relationships into causal relationships. "
                    "If one event happened after multiple actions, identify all "
                    "of those preceding actions explicitly. "

                    "Negation preservation is mandatory. "
                    "Only mark an action POLARITY: NEGATIVE when the sentence "
                    "grammatically negates that specific action. "
                    "Negative sentiment, financial loss, reduction, failure as a noun, "
                    "or unfavorable outcomes do not automatically mean an action is negated. "
                    "For example, 'reduced operating costs' is POLARITY: POSITIVE "
                    "because the reduction occurred. "
                    "For a negated action, write the action in its base positive form "
                    "and explicitly add POLARITY: NEGATIVE. "
                    "For an affirmed action, explicitly add POLARITY: POSITIVE. "
                    "Never represent a negated action as an affirmed action. "
                    "Do not omit negation. "

                    "Never omit an explicitly named actor, object, date, time, "
                    "duration, number, or location. "
                    "Do not invent missing actors, objects, dates, or relationships. "
                    "Preserve specific durations such as three-day. "
                    "Never infer, generalize, or invent information. "
                    "Do not replace specific values with generic labels. "
                    "Omit only information that is not explicitly stated."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Extract the facts from this sentence:\n"
                    "The morning train from Boston to New York was delayed "
                    "by approximately 40 minutes because of a mechanical failure."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "ENTITY: train\n"
                    "EVENT:\n"
                    "ACTOR: train\n"
                    "ACTION: delayed\n"
                    "OBJECT: train\n"
                    "TIME: morning\n"
                    "ORIGIN: Boston\n"
                    "DESTINATION: New York\n"
                    "DURATION: approximately 40 minutes\n"
                    "POLARITY: POSITIVE\n"
                    "CAUSE: mechanical failure\n"
                    "RELATION: mechanical failure caused the delay"
                ),
            },
            {
                "role": "user",
                "content": (
                    "Extract the facts from this sentence:\n"
                    "The company reduced its operating costs by 15 percent "
                    "after switching to renewable energy and reorganizing "
                    "its delivery network."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "EVENT 1:\n"
                    "ACTOR: company\n"
                    "ACTION: switched\n"
                    "OBJECT: renewable energy\n"
                    "POLARITY: POSITIVE\n"
                    "EVENT 2:\n"
                    "ACTOR: company\n"
                    "ACTION: reorganized\n"
                    "OBJECT: delivery network\n"
                    "POLARITY: POSITIVE\n"
                    "EVENT 3:\n"
                    "ACTOR: company\n"
                    "ACTION: reduced operating costs\n"
                    "OBJECT: operating costs\n"
                    "AMOUNT: 15 percent\n"
                    "POLARITY: POSITIVE\n"
                    "TEMPORAL RELATION: EVENT 1 and EVENT 2 happened "
                    "before EVENT 3."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Extract the facts from this sentence:\n"
                    "The board did not approve the $2 million expansion "
                    "proposal on Monday."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "ENTITY: board\n"
                    "ACTION: approve\n"
                    "OBJECT: $2 million expansion proposal\n"
                    "POLARITY: NEGATIVE\n"
                    "DATE: Monday"
                ),
            },
            {
                "role": "user",
                "content": (
                    "Extract the facts from this sentence:\n"
                    "After acquiring Westlake Systems in March, "
                    "Orion Technologies launched a new software platform in June."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "EVENT 1:\n"
                    "ACTOR: Orion Technologies\n"
                    "ACTION: acquired\n"
                    "OBJECT: Westlake Systems\n"
                    "DATE: March\n"
                    "POLARITY: POSITIVE\n"
                    "EVENT 2:\n"
                    "ACTOR: Orion Technologies\n"
                    "ACTION: launched\n"
                    "OBJECT: new software platform\n"
                    "DATE: June\n"
                    "POLARITY: POSITIVE\n"
                    "TEMPORAL RELATION: EVENT 1 happened before EVENT 2."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Extract the facts from this sentence:\n"
                    "Between 12 and 18 employees attended the three-day "
                    "training program in Chicago."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "EVENT:\n"
                    "ACTOR: employees\n"
                    "ACTION: attended\n"
                    "OBJECT: training program\n"
                    "NUMBER: between 12 and 18 employees\n"
                    "DURATION: three days\n"
                    "LOCATION: Chicago\n"
                    "POLARITY: POSITIVE"
                ),
            },
            {
                "role": "user",
                "content": (
                    "Extract the facts from this sentence:\n"
                    + text.strip()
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
            truncation=True,
            max_length=self.config.max_input_length,
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_output_length,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

        facts = self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()

        if not facts:
            raise ValueError("The fact extractor returned an empty result.")

        return facts
