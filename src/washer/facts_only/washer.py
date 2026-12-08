from .config import FactsOnlyConfig
from .extractor import FactExtractor
from .writer import FactsOnlyWriter


class FactsOnlyWasher:
    def __init__(
        self,
        config: FactsOnlyConfig | None = None,
    ):
        self.config = config or FactsOnlyConfig()

        mode = (
            "strict facts-only"
            if self.config.strict_facts_only
            else "source-assisted facts-only"
        )

        print(f"Initializing washer: {mode}")

        self.extractor = FactExtractor(self.config)
        self.writer = FactsOnlyWriter(self.config)

        self.last_facts = None

    def extract_facts(self, text: str) -> str:
        return self.extractor.extract(text)

    def rewrite(self, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Input text must be a non-empty string."
            )

        self.last_facts = None

        facts = self.extract_facts(text)
        self.last_facts = facts

        if self.config.strict_facts_only:
            return self.writer.write(facts)

        return self.writer.write(
            facts,
            original_text=text,
        )