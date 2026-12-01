from dataclasses import dataclass


@dataclass
class FactsOnlyConfig:
    extractor_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    writer_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"

    max_input_length: int = 2048
    max_output_length: int = 256

    num_beams: int = 4
    do_sample: bool = False

    device: str = "auto"