"""Роутер FastAPI з ендпоінтами AI-агента з нерухомості.

Містить ендпоінти: головна сторінка фронтенду (``/``), чат з агентом (``/ask``), векторний пошук
серед збережених оголошень (``/vector-search``), скидання історії чату (``/reset``) та запит до
LangGraph-графа (``/graph/ask``).
"""
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from typing import Any
from fastapi import APIRouter
from fastapi.responses import FileResponse

from agent.service.graph import RealEstateGraph
from agent.service.llm.agent import OllamaService
from agent.service.llm.tools import get_vector_store
from backend.schemas import (
    AskRequest, AskResponse, GraphAskRequest, GraphAskResponse, StatusResponse,
    VectorSearchRequest, VectorSearchResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()
agent = OllamaService()
_graph: RealEstateGraph | None = None


def get_graph() -> RealEstateGraph:
    """Лінива ініціалізація LangGraph-графа агента.

    :return: Єдиний (singleton) екземпляр RealEstateGraph.
    """
    global _graph
    if _graph is None:
        _graph = RealEstateGraph()
    return _graph

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@router.get("/")
def index() -> FileResponse:
    """Повертає головну сторінку фронтенду.

    :return: Файл ``frontend/index.html``.
    """
    return FileResponse(FRONTEND_DIR / "index.html")


@router.get("/ask", response_model=AskResponse)
def ask_get(query: str) -> AskResponse:
    """Надсилає запит агенту (GET) з урахуванням історії діалогу.

    :param query: Текст запиту користувача.
    :return: Відповідь агента.
    """
    response = agent.ask(query=query)
    return AskResponse(answer=response)


@router.post("/ask", response_model=AskResponse)
def ask_post(payload: AskRequest) -> AskResponse:
    """Надсилає запит агенту (POST) з урахуванням історії діалогу.

    :param payload: Тіло запиту з текстом запиту користувача.
    :return: Відповідь агента.
    """
    response = agent.ask(query=payload.query)
    return AskResponse(answer=response)


@router.get("/vector-search", response_model=VectorSearchResponse)
def vector_search_get(query: str, top_k: int = 5) -> VectorSearchResponse:
    """Виконує векторний пошук серед збережених у MongoDB оголошень (GET).

    :param query: Текстовий опис бажаної квартири.
    :param top_k: Кількість найближчих фрагментів, які потрібно повернути.
    :return: Знайдені фрагменти оголошень.
    """
    vector_store = get_vector_store()
    matches = vector_store.search_by_text(query_text=query, top_k=top_k)
    return VectorSearchResponse(results=matches)


@router.post("/vector-search", response_model=VectorSearchResponse)
def vector_search_post(payload: VectorSearchRequest) -> VectorSearchResponse:
    """Виконує векторний пошук серед збережених у MongoDB оголошень (POST).

    :param payload: Тіло запиту з текстом пошуку та кількістю результатів ``top_k``.
    :return: Знайдені фрагменти оголошень.
    """
    vector_store = get_vector_store()
    matches = vector_store.search_by_text(query_text=payload.query, top_k=payload.top_k)
    return VectorSearchResponse(results=matches)


@router.post("/reset", response_model=StatusResponse)
def reset_chat() -> StatusResponse:
    """Скидає історію діалогу агента, залишаючи лише системний промпт.

    :return: Статус ``ok``.
    """
    agent.reset_history()
    return StatusResponse(status="ok")


def _save_graph_run(payload: GraphAskRequest, state: dict[str, Any], duration: float) -> str:
    """Зберігає хід роботи графа в MongoDB (колекція ``graph_runs``).

    Повні тексти оголошень не дублюються — для джерел зберігаються лише ``document_id``/``chunk_id``,
    назва, ціна, посилання та схожість. Помилка запису лише логується і не ламає відповідь користувачу.

    :param payload: Початковий запит користувача з параметрами графа.
    :param state: Фінальний стан графа після виконання.
    :param duration: Тривалість обробки запиту в секундах.
    :return: ID збереженого запуску або порожній рядок, якщо зберегти не вдалося.
    """
    source_keys = ("document_id", "chunk_id", "name", "price", "url", "score")
    run = {
        "created_at": datetime.now(timezone.utc),
        "duration_sec": round(duration, 1),
        "user_query": payload.query,
        "params": {
            "fetch_fresh": payload.fetch_fresh,
            "min_score": state.get("min_score"),
            "max_iterations": state.get("max_iterations"),
        },
        "fetch_report": state.get("fetch_report", ""),
        "sub_queries": state.get("sub_queries", []),
        "sub_results": [
            {
                "query": r["query"],
                "iteration": r["iteration"],
                "answer": r["answer"],
                "sources": [{k: s.get(k) for k in source_keys} for s in r.get("sources", [])],
            }
            for r in state.get("sub_results", [])
        ],
        "iterations": state.get("iteration", 1),
        "score": state.get("score", 0),
        "score_history": state.get("score_history", []),
        "final_answer": state.get("final_answer", ""),
        "hallucination_check": state.get("hallucination_check", {}),
        "answer_versions": state.get("answer_versions", []),
    }
    try:
        return get_vector_store().save_graph_run(run)
    except Exception as exc:
        logger.warning("[/graph/ask] Не вдалося зберегти запуск графа в MongoDB: %s", exc)
        return ""


@router.post("/graph/ask", response_model=GraphAskResponse)
def graph_ask(payload: GraphAskRequest) -> GraphAskResponse:
    """Обробляє запит через LangGraph-граф агента.

    Конвеєр: декомпозиція -> паралельний RAG з циклом уточнень -> фінальна відповідь.

    :param payload: Тіло запиту з текстом запиту та параметрами графа (``fetch_fresh``, ``min_score``, ``max_iterations``).
    :return: Фінальна відповідь графа разом із підзапитами, оцінками, результатами RAG та перевіркою на галюцинації.
    """
    logger.info("[/graph/ask] Новий запит: '%s' (fetch_fresh=%s, min_score=%s, max_iterations=%s)",
                payload.query, payload.fetch_fresh, payload.min_score, payload.max_iterations)
    started = time.time()
    state = get_graph().run(
        query=payload.query, fetch_fresh=payload.fetch_fresh,
        min_score=payload.min_score, max_iterations=payload.max_iterations,
    )
    duration = time.time() - started
    logger.info("[/graph/ask] Готово за %.0f с", duration)
    run_id = _save_graph_run(payload, state, duration)
    return GraphAskResponse(
        run_id=run_id,
        answer=state.get("final_answer", ""),
        sub_queries=state.get("sub_queries", []),
        iterations=state.get("iteration", 1),
        score=state.get("score", 0),
        score_reasoning=state.get("score_reasoning", ""),
        score_history=state.get("score_history", []),
        sub_results=[dict(r) for r in state.get("sub_results", [])],
        fetch_report=state.get("fetch_report", ""),
        hallucination_check=state.get("hallucination_check", {}),
        answer_versions=state.get("answer_versions", []),
    )
