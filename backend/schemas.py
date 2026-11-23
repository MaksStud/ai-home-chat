"""Pydantic-моделі запитів і відповідей REST API AI-агента з нерухомості.

Містить схеми для ендпоінтів ``/ask``, ``/vector-search``, ``/reset`` та ``/graph/ask``.
"""
from typing import Any
from pydantic import BaseModel


class AskRequest(BaseModel):
    """Запит до агента в режимі чату (``POST /ask``).

    :ivar query: Текст запиту користувача.
    """

    query: str


class AskResponse(BaseModel):
    """Відповідь агента в режимі чату.

    :ivar answer: Текстова відповідь моделі (Markdown).
    """

    answer: str


class StatusResponse(BaseModel):
    """Відповідь зі статусом виконання службової операції.

    :ivar status: Статус операції (наприклад, ``ok``).
    """

    status: str


class VectorSearchRequest(BaseModel):
    """Запит векторного пошуку серед збережених оголошень (``POST /vector-search``).

    :ivar query: Текстовий опис бажаної квартири для семантичного пошуку.
    :ivar top_k: Кількість найближчих фрагментів, які потрібно повернути.
    """

    query: str
    top_k: int = 5


class VectorSearchResponse(BaseModel):
    """Результати векторного пошуку в MongoDB.

    :ivar results: Список знайдених фрагментів оголошень із метаданими та оцінкою схожості.
    """

    results: list[dict[str, Any]]


class GraphAskRequest(BaseModel):
    """Запит до LangGraph-графа агента (``POST /graph/ask``).

    :ivar query: Текст запиту користувача.
    :ivar fetch_fresh: Чи парсити свіжі оголошення з сайтів перед пошуком у базі.
    :ivar min_score: Мінімальна оцінка якості відповіді для завершення циклу уточнень; None — значення за замовчуванням.
    :ivar max_iterations: Максимальна кількість ітерацій циклу уточнень; None — значення за замовчуванням.
    """

    query: str
    fetch_fresh: bool = True
    min_score: int | None = None
    max_iterations: int | None = None


class GraphAskResponse(BaseModel):
    """Відповідь LangGraph-графа з фінальним текстом і проміжними даними обробки.

    :ivar answer: Фінальна відповідь агента.
    :ivar sub_queries: Підзапити, на які було декомпоновано запит користувача.
    :ivar iterations: Кількість виконаних ітерацій циклу уточнень.
    :ivar score: Підсумкова оцінка якості відповіді.
    :ivar score_reasoning: Пояснення підсумкової оцінки.
    :ivar score_history: Історія оцінок по ітераціях.
    :ivar sub_results: Результати RAG-пошуку для кожного підзапиту.
    :ivar fetch_report: Звіт про парсинг свіжих оголошень.
    :ivar hallucination_check: Результат перевірки відповіді на галюцинації.
    :ivar answer_versions: Версії відповіді, згенеровані на різних ітераціях.
    :ivar run_id: ID запуску графа в колекції ``graph_runs`` MongoDB (порожній, якщо зберегти не вдалося).
    """

    answer: str
    sub_queries: list[str]
    iterations: int
    score: int
    score_reasoning: str
    score_history: list[dict[str, Any]]
    sub_results: list[dict[str, Any]]
    fetch_report: str = ""
    hallucination_check: dict[str, Any] = {}
    answer_versions: list[dict[str, Any]] = []
    run_id: str = ""
