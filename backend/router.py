import logging
from pathlib import Path
import time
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
    global _graph
    if _graph is None:
        _graph = RealEstateGraph()
    return _graph

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@router.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@router.get("/ask", response_model=AskResponse)
def ask_get(query: str) -> AskResponse:
    response = agent.ask(query=query)
    return AskResponse(answer=response)


@router.post("/ask", response_model=AskResponse)
def ask_post(payload: AskRequest) -> AskResponse:
    response = agent.ask(query=payload.query)
    return AskResponse(answer=response)


@router.get("/vector-search", response_model=VectorSearchResponse)
def vector_search_get(query: str, top_k: int = 5) -> VectorSearchResponse:
    vector_store = get_vector_store()
    matches = vector_store.search_by_text(query_text=query, top_k=top_k)
    return VectorSearchResponse(results=matches)


@router.post("/vector-search", response_model=VectorSearchResponse)
def vector_search_post(payload: VectorSearchRequest) -> VectorSearchResponse:
    vector_store = get_vector_store()
    matches = vector_store.search_by_text(query_text=payload.query, top_k=payload.top_k)
    return VectorSearchResponse(results=matches)


@router.post("/reset", response_model=StatusResponse)
def reset_chat() -> StatusResponse:
    agent.reset_history()
    return StatusResponse(status="ok")


@router.post("/graph/ask", response_model=GraphAskResponse)
def graph_ask(payload: GraphAskRequest) -> GraphAskResponse:
    """LangGraph: декомпозиція -> паралельний RAG з циклом уточнень -> фінальна відповідь."""
    logger.info("[/graph/ask] Новий запит: '%s' (fetch_fresh=%s, min_score=%s, max_iterations=%s)",
                payload.query, payload.fetch_fresh, payload.min_score, payload.max_iterations)
    started = time.time()
    state = get_graph().run(
        query=payload.query, fetch_fresh=payload.fetch_fresh,
        min_score=payload.min_score, max_iterations=payload.max_iterations,
    )
    logger.info("[/graph/ask] Готово за %.0f с", time.time() - started)
    return GraphAskResponse(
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
