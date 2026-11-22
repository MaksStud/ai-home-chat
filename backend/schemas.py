from typing import Any
from pydantic import BaseModel


class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    answer: str


class StatusResponse(BaseModel):
    status: str


class VectorSearchRequest(BaseModel):
    query: str
    top_k: int = 5


class VectorSearchResponse(BaseModel):
    results: list[dict[str, Any]]
