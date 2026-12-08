from dataclasses import dataclass


@dataclass
class FactsOnlyConfig:
    extractor_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    writer_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"

    max_input_length: int = 2048
    max_output_length: int = 512

    extractor_num_beams: int = 1
    num_beams: int = 4
    do_sample: bool = False

    strict_facts_only: bool = False

    device: str = "auto"