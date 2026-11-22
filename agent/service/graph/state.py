import operator
from typing import Annotated, Any, TypedDict


class SubResult(TypedDict):
    """Результат одного RAG-ланцюжка (пошук у MongoDB + відповідь LLM) для одного підзапиту."""
    query: str
    iteration: int
    answer: str
    sources: list[dict[str, Any]]


class RagTask(TypedDict):
    """Вхід для паралельного RAG-вузла (передається через Send)."""
    query: str
    iteration: int


class GraphState(TypedDict, total=False):
    """Спільний стан графа та підграфа уточнення."""
    user_query: str
    fetch_fresh: bool
    fetch_report: str
    sub_queries: list[str]
    # Запити, які потрібно опрацювати на поточній ітерації підграфа
    pending_queries: list[str]
    # Паралельні RAG-вузли дописують результати — тому потрібен редуктор
    sub_results: Annotated[list[SubResult], operator.add]
    iteration: int
    max_iterations: int
    min_score: int
    score: int
    score_reasoning: str
    missing_aspects: list[str]
    score_history: Annotated[list[dict[str, Any]], operator.add]
    final_answer: str
    # Завдання 3: перевірка на галюцинації
    hallucination_check: dict[str, Any]
    hallucination_retries: int
    answer_versions: Annotated[list[dict[str, Any]], operator.add]
