import os
from dataclasses import dataclass


@dataclass(frozen=True)
class BioSettings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


bio_settings: BioSettings = BioSettings()
