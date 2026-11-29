from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from core.constants import GEMINI_MAX_RETRIES, GENERATOR_TEMPERATURE, JUDGE_TEMPERATURE
from core.settings import settings


def make_llm(provider: str, ollama_model: str, gemini_model: str, temperature: float) -> BaseChatModel:
    """Створює чат-модель для вказаного провайдера.

    :param provider: ``"gemini"`` для Google Gemini, будь-що інше — локальна модель Ollama.
    :param ollama_model: Назва моделі для Ollama.
    :param gemini_model: Назва моделі для Gemini.
    :param temperature: Температура генерації.
    :returns: Чат-модель.
    """
    if provider == "gemini":
        return ChatGoogleGenerativeAI(model=gemini_model, temperature=temperature, max_retries=GEMINI_MAX_RETRIES)

    return ChatOllama(
        model=ollama_model, base_url=settings.ollama_base_url, temperature=temperature, num_ctx=settings.ollama_num_ctx,
    )


def make_generator_llm() -> BaseChatModel:
    """Створює основну модель, яка декомпозує запит, відповідає й оцінює.

    :returns: Чат-модель, обрана через ``LLM_PROVIDER``.
    """
    return make_llm(settings.llm_provider, settings.ollama_model, settings.gemini_model, GENERATOR_TEMPERATURE)


def make_judge_llm() -> BaseChatModel:
    """Створює окрему модель, яка перевіряє відповіді на галюцинації.

    :returns: Чат-модель, обрана через ``JUDGE_PROVIDER``.
    """
    return make_llm(
        settings.judge_provider, settings.ollama_judge_model, settings.gemini_judge_model, JUDGE_TEMPERATURE,
    )
