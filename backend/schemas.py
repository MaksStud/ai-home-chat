from typing import Any

from pydantic import BaseModel

from core.constants import TOP_K


class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    answer: str


class StatusResponse(BaseModel):
    status: str


class VectorSearchRequest(BaseModel):
    query: str
    top_k: int = TOP_K


class VectorSearchResponse(BaseModel):
    results: list[dict[str, Any]]


class GraphAskRequest(BaseModel):
    query: str
    fetch_fresh: bool = True
    min_score: int | None = None
    max_iterations: int | None = None


class GraphAskResponse(BaseModel):
    answer: str
    sub_queries: list[str]
    iterations: int
    score: int
    score_reasoning: str
    score_history: list[dict[str, Any]]
    sub_results: list[dict[str, Any]]
    fetch_report: str
    hallucination_check: dict[str, Any]
    answer_versions: list[dict[str, Any]]
    run_id: str
