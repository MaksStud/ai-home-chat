import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Fill os.environ from .env before the Settings defaults below read it; real environment variables win.
load_dotenv()


@dataclass(frozen=True)
class Settings:
    mongo_uri: str = os.getenv("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    mongo_timeout_ms: int = int(os.getenv("MONGO_TIMEOUT_MS", "3000"))
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
    ollama_judge_model: str = os.getenv("OLLAMA_JUDGE_MODEL", "llama3.1:8b")
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    judge_provider: str = os.getenv("JUDGE_PROVIDER", "ollama").strip().lower()
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    gemini_judge_model: str = os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.5-flash-lite")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
    anthropic_judge_model: str = os.getenv("ANTHROPIC_JUDGE_MODEL", "claude-sonnet-5-5")
    graph_min_score: int = int(os.getenv("GRAPH_MIN_SCORE", "75"))
    graph_max_iterations: int = int(os.getenv("GRAPH_MAX_ITERATIONS", "3"))
    hallucination_max_retries: int = int(os.getenv("HALLUCINATION_MAX_RETRIES", "1"))


settings: Settings = Settings()
