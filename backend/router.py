from pathlib import Path
from fastapi import APIRouter
from fastapi.responses import FileResponse

from agent.service.llm.agent import OllamaService
from backend.schemas import AskRequest, AskResponse, StatusResponse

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


@router.post("/reset", response_model=StatusResponse)
def reset_chat() -> StatusResponse:
    agent.reset_history()
    return StatusResponse(status="ok")
