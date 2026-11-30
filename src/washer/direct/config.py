from dataclasses import dataclass


@dataclass
class DirectWasherConfig:
    model_name: str = "humarin/chatgpt_paraphraser_on_T5_base"
    max_input_length: int = 512
    max_output_length: int = 256
    num_beams: int = 5
    do_sample: bool = True
    temperature: float = 0.9
    top_p: float = 0.9
    device: str = "auto"