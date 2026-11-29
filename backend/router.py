import logging
import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from fastapi import APIRouter
from fastapi.responses import FileResponse

from agent.service.graph import RealEstateGraph
from agent.service.llm.agent import ChatAgent
from agent.service.graph.state import GraphState
from agent.service.storage.mongo_vector_service import get_vector_store
from backend.schemas import (
    AskRequest, AskResponse, GraphAskRequest, GraphAskResponse, StatusResponse, VectorSearchRequest,
    VectorSearchResponse,
)
from core.constants import FRONTEND_DIR

logger: logging.Logger = logging.getLogger(__name__)
router: APIRouter = APIRouter()

SAVED_SOURCE_KEYS = ("document_id", "chunk_id", "name", "price", "url", "score")


@lru_cache
def get_graph() -> RealEstateGraph:
    """Повертає спільний граф, створюючи його при першому виклику.

    :returns: Єдиний екземпляр :class:`RealEstateGraph`.
    """
    return RealEstateGraph()


@lru_cache
def get_chat_agent() -> ChatAgent:
    """Повертає спільного чат-агента, створюючи його при першому виклику.

    :returns: Єдиний екземпляр :class:`ChatAgent`.
    """
    return ChatAgent()


@router.get("/")
def index() -> FileResponse:
    """Віддає сторінку фронтенду.

    :returns: Файл ``frontend/index.html``.
    """
    return FileResponse(FRONTEND_DIR / "index.html")


@router.post("/ask")
def ask(payload: AskRequest) -> AskResponse:
    """Чат з агентом, що користується інструментами.

    :param payload: Повідомлення користувача.
    :returns: Відповідь агента.
    """
    return AskResponse(answer=get_chat_agent().ask(payload.query))


@router.post("/reset")
def reset() -> StatusResponse:
    """Очищує історію діалогу чат-агента.

    :returns: Статус ``ok``.
    """
    get_chat_agent().reset()
    return StatusResponse(status="ok")


@router.post("/vector-search")
def vector_search(payload: VectorSearchRequest) -> VectorSearchResponse:
    """Шукає серед збережених оголошень за змістом.

    :param payload: Текст запиту та кількість результатів.
    :returns: Найближчі фрагменти оголошень.
    """
    return VectorSearchResponse(results=get_vector_store().search(payload.query, payload.top_k))


@router.post("/graph/ask")
def graph_ask(payload: GraphAskRequest) -> GraphAskResponse:
    """Відповідає на запит через конвеєр LangGraph і записує запуск у MongoDB.

    :param payload: Запит і параметри графа.
    :returns: Фінальна відповідь з підзапитами, оцінками, результатами по підзапитах і перевіркою на галюцинації.
    """
    started = time.time()
    state = get_graph().run(payload.query, payload.fetch_fresh, payload.min_score, payload.max_iterations)
    run_id = _save_run(payload.query, state, time.time() - started)

    return GraphAskResponse(
        run_id=run_id,
        answer=state["final_answer"],
        sub_queries=state["sub_queries"],
        iterations=state["iteration"],
        score=state["score"],
        score_reasoning=state["score_reasoning"],
        score_history=state["score_history"],
        sub_results=state["sub_results"],
        fetch_report=state["fetch_report"],
        hallucination_check=state["hallucination_check"],
        answer_versions=state["answer_versions"],
    )


def _save_run(query: str, state: GraphState, duration: float) -> str:
    sub_results = [
        {**result, "sources": [{key: source[key] for key in SAVED_SOURCE_KEYS} for source in result["sources"]]}
        for result in state["sub_results"]
    ]
    run: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc),
        "duration_sec": round(duration, 1),
        "user_query": query,
        "sub_results": sub_results,
        **{key: state[key] for key in (
            "fetch_report", "sub_queries", "iteration", "score", "score_history",
            "final_answer", "hallucination_check", "answer_versions",
        )},
    }
    try:
        return get_vector_store().save_graph_run(run)
    except Exception as exc:
        logger.warning("Could not save graph run: %s", exc)
        return ""
