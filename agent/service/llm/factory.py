from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from core.constants import ANTHROPIC_MAX_TOKENS, GENERATOR_TEMPERATURE, JUDGE_TEMPERATURE, LLM_MAX_RETRIES
from core.settings import settings


def make_llm(
    provider: str, ollama_model: str, gemini_model: str, anthropic_model: str, temperature: float,
) -> BaseChatModel:
    """Створює чат-модель для вказаного провайдера.

    :param provider: ``"anthropic"`` для Claude, ``"gemini"`` для Google Gemini, будь-що інше — локальна модель Ollama.
    :param ollama_model: Назва моделі для Ollama.
    :param gemini_model: Назва моделі для Gemini.
    :param anthropic_model: Назва моделі Claude.
    :param temperature: Температура генерації; для Claude не передається.
    :returns: Чат-модель.
    """
    if provider == "anthropic":
        # Current Claude models reject a non-default temperature, so depth is left to the model's own defaults.
        return ChatAnthropic(model=anthropic_model, max_tokens=ANTHROPIC_MAX_TOKENS, max_retries=LLM_MAX_RETRIES)

    if provider == "gemini":
        return ChatGoogleGenerativeAI(model=gemini_model, temperature=temperature, max_retries=LLM_MAX_RETRIES)

    return ChatOllama(
        model=ollama_model, base_url=settings.ollama_base_url, temperature=temperature, num_ctx=settings.ollama_num_ctx,
    )


def make_generator_llm() -> BaseChatModel:
    """Створює основну модель, яка декомпозує запит, відповідає й оцінює.

    :returns: Чат-модель, обрана через ``LLM_PROVIDER``.
    """
    return make_llm(
        settings.llm_provider, settings.ollama_model, settings.gemini_model, settings.anthropic_model,
        GENERATOR_TEMPERATURE,
    )


def make_judge_llm() -> BaseChatModel:
    """Створює окрему модель, яка перевіряє відповіді на галюцинації.

    :returns: Чат-модель, обрана через ``JUDGE_PROVIDER``.
    """
    return make_llm(
        settings.judge_provider, settings.ollama_judge_model, settings.gemini_judge_model,
        settings.anthropic_judge_model, JUDGE_TEMPERATURE,
    )
