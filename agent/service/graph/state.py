import operator
from typing import Annotated, Any, TypedDict


class RagTask(TypedDict):
    query: str
    iteration: int


class GraphState(TypedDict, total=False):
    user_query: str
    fetch_fresh: bool
    fetch_report: str
    sub_queries: list[str]
    pending_queries: list[str]
    iteration: int
    max_iterations: int
    min_score: int
    score: int
    score_reasoning: str
    missing_aspects: list[str]
    final_answer: str
    hallucination_check: dict[str, Any]
    hallucination_retries: int
    # Parallel and repeated nodes append to these, so they need the ``operator.add`` reducer.
    sub_results: Annotated[list[dict[str, Any]], operator.add]
    score_history: Annotated[list[dict[str, Any]], operator.add]
    answer_versions: Annotated[list[dict[str, Any]], operator.add]
