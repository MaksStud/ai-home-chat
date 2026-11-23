"""
Типи стану LangGraph-графа агента нерухомості.

Містить :class:`SubResult` (результат одного RAG-ланцюжка), :class:`RagTask` (вхід паралельного RAG-вузла)
та :class:`GraphState` (спільний стан основного графа і підграфа уточнення).
"""
import operator
from typing import Annotated, Any, TypedDict


class SubResult(TypedDict):
    """
    Результат одного RAG-ланцюжка (пошук у MongoDB + відповідь LLM) для одного підзапиту.

    :ivar query: Текст підзапиту, для якого виконувався пошук.
    :ivar iteration: Номер ітерації підграфа уточнення, на якій отримано результат.
    :ivar answer: Відповідь LLM на підзапит за знайденими оголошеннями.
    :ivar sources: Оголошення-джерела (document_id, chunk_id, name, price, url, photo_url, score, text).
    """
    query: str
    iteration: int
    answer: str
    sources: list[dict[str, Any]]


class RagTask(TypedDict):
    """
    Вхід для паралельного RAG-вузла (передається через Send).

    :ivar query: Текст підзапиту для векторного пошуку.
    :ivar iteration: Номер поточної ітерації підграфа уточнення.
    """
    query: str
    iteration: int


class GraphState(TypedDict, total=False):
    """
    Спільний стан графа та підграфа уточнення.

    Поля з редуктором ``operator.add`` накопичуються: паралельні та повторні вузли дописують у них нові елементи.

    :ivar user_query: Початковий запит користувача.
    :ivar fetch_fresh: Чи потрібно перед пошуком довантажити свіжі оголошення з OLX.
    :ivar fetch_report: Текстовий звіт кроку оновлення даних (fetch_data).
    :ivar sub_queries: Підзапити, отримані на кроці декомпозиції.
    :ivar pending_queries: Запити, які потрібно опрацювати на поточній ітерації підграфа.
    :ivar sub_results: Результати RAG-ланцюжків; паралельні RAG-вузли дописують результати, тому потрібен редуктор.
    :ivar iteration: Номер поточної ітерації підграфа уточнення (починаючи з 1).
    :ivar max_iterations: Максимальна кількість ітерацій підграфа уточнення.
    :ivar min_score: Мінімальна оцінка повноти (0-100), за якої уточнення припиняється.
    :ivar score: Остання оцінка повноти відповідей (0-100).
    :ivar score_reasoning: Обґрунтування останньої оцінки.
    :ivar missing_aspects: Аспекти запиту, які ще не розкрито.
    :ivar score_history: Історія оцінок по ітераціях (iteration, score, reasoning).
    :ivar final_answer: Фінальна відповідь користувачу.
    :ivar hallucination_check: Завдання 3: результат перевірки на галюцинації (consistent, score, issues[, error]).
    :ivar hallucination_retries: Кількість невдалих перевірок на галюцинації (перегенерацій відповіді).
    :ivar answer_versions: Усі версії фінальної відповіді разом з результатами їх перевірки.
    """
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
