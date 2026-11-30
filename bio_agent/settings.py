import os
from dataclasses import dataclass


@dataclass(frozen=True)
class BioSettings:
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:14b"
    ollama_judge_model: str = "llama3.1:8b"
    ollama_num_ctx: int = 8192

    mongo_uri: str = "mongodb://localhost:27017/?directConnection=true"



bio_settings: BioSettings = BioSettings()
