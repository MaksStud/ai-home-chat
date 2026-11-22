from pathlib import Path
from fastapi import APIRouter
from fastapi.responses import FileResponse

from agent.service.llm.agent import OllamaService
from agent.service.llm.tools import get_vector_store
from backend.schemas import (
    AskRequest, AskResponse, StatusResponse,
    VectorSearchRequest, VectorSearchResponse,
)

router = APIRouter()
agent = OllamaService()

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
