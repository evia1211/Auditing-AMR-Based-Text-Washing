import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .config import DirectWasherConfig


class DirectWasher:
    def __init__(self, config: DirectWasherConfig | None = None):
        self.config = config or DirectWasherConfig()

        if self.config.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.config.device

        print(f"Loading model: {self.config.model_name}")
        print(f"Using device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name
        )

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.config.model_name
        )

        self.model.to(self.device)
        self.model.eval()

    def rewrite(self, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        prompt = (
	    f"paraphrase: {text.strip()}"
	)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=self.config.max_input_length,
            truncation=True,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_output_length,
                num_beams=self.config.num_beams,
		do_sample=self.config.do_sample,
		temperature=self.config.temperature if self.config.do_sample else None,
		top_p=self.config.top_p if self.config.do_sample else None,
            )

        return self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )
