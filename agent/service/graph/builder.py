import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send
from pydantic import BaseModel

from agent.service.graph.schemas import Clarification, Decomposition, Evaluation, HallucinationCheck, SearchParams
from agent.service.graph.state import GraphState, RagTask
from agent.service.llm.factory import make_generator_llm, make_judge_llm
from agent.service.search import search_and_store
from agent.service.storage.mongo_vector_service import get_vector_store
from core.constants import (
    CLARIFY_PROMPT, DECOMPOSE_PROMPT, EVALUATE_PROMPT, EVALUATION_FAILED_TEXT, EXTRACT_PARAMS_PROMPT, FETCH_DONE_TEXT,
    FETCH_FAILED_TEXT, FETCH_NO_CITY_TEXT, FETCH_SKIPPED_TEXT, FINAL_ANSWER_PROMPT, FIX_ANSWER_FOOTER, FIX_ANSWER_HEADER,
    HALLUCINATION_CHECK_PROMPT, JUDGE_FAILED_TEXT, MAX_CLARIFY_QUERIES, MAX_DOC_CHARS, MAX_SUB_QUERIES, NO_ANSWERS_TEXT,
    NO_DOCS_TEXT, RAG_ANSWER_PROMPT, RECURSION_LIMIT, TOP_K,
)
from core.settings import settings

logger: logging.Logger = logging.getLogger(__name__)


class RealEstateGraph:
    """Конвеєр LangGraph:

    decompose -> fetch_data -> refine (паралельні RAG-ланцюжки -> evaluate -> clarify, у циклі)
    -> final_answer -> hallucination_check (назад до final_answer, якщо відповідь відхилено).
    """

    def __init__(self) -> None:
        """Створює моделі-генератор і суддю та компілює граф."""
        self.llm = make_generator_llm()
        self.judge_llm = make_judge_llm()
        self.graph = self._build()

    def run(
        self, query: str, fetch_fresh: bool = True, min_score: int | None = None, max_iterations: int | None = None,
    ) -> GraphState:
        """Запускає граф для одного запиту користувача.

        :param query: Запит користувача.
        :param fetch_fresh: Чи парсити свіжі оголошення з OLX перед пошуком у базі.
        :param min_score: Оцінка повноти (0-100), за якої уточнення завершується; ``None`` — значення за замовчуванням.
        :param max_iterations: Максимум ітерацій уточнення; ``None`` — значення за замовчуванням.
        :returns: Фінальний стан, зокрема ``final_answer``, ``sub_results`` і ``hallucination_check``.
        """
        initial: GraphState = {
            "user_query": query,
            "fetch_fresh": fetch_fresh,
            "min_score": settings.graph_min_score if min_score is None else min_score,
            "max_iterations": settings.graph_max_iterations if max_iterations is None else max_iterations,
            "sub_results": [],
            "score_history": [],
            "answer_versions": [],
            "hallucination_retries": 0,
        }
        return self.graph.invoke(initial, {"recursion_limit": RECURSION_LIMIT})

    def decompose(self, state: GraphState) -> dict[str, Any]:
        """Розбиває запит користувача на простіші підзапити; якщо не вдалося — лишає сам запит.

        :param state: Поточний стан графа.
        :returns: ``sub_queries``, ``pending_queries`` і початкова ``iteration``.
        """
        user_query = state["user_query"]
        result = self._ask(self.llm, Decomposition, DECOMPOSE_PROMPT, user_query)

        raw_queries = result.sub_queries if result else []
        cleaned_queries = self._clean(raw_queries)
        queries = cleaned_queries[:MAX_SUB_QUERIES] or [user_query]
        logger.info("Sub-queries: %s", queries)

        return {"sub_queries": queries, "pending_queries": queries, "iteration": 1}

    def fetch_data(self, state: GraphState) -> dict[str, Any]:
        """Парсить свіжі оголошення для міста з запиту, якщо воно вказане.

        :param state: Поточний стан графа.
        :returns: ``fetch_report`` з описом того, що сталося.
        """
        if not state["fetch_fresh"]:
            return {"fetch_report": FETCH_SKIPPED_TEXT}

        params = self._ask(self.llm, SearchParams, EXTRACT_PARAMS_PROMPT, state["user_query"])
        if not params or not params.city:
            return {"fetch_report": FETCH_NO_CITY_TEXT}

        try:
            filters = params.model_dump(exclude={"city", "price_from", "price_to"})
            homes = search_and_store(params.city, params.price_from, params.price_to, filters)
        except Exception as exc:
            logger.warning("Fetching listings failed: %s", exc)
            return {"fetch_report": FETCH_FAILED_TEXT}

        return {"fetch_report": f"{FETCH_DONE_TEXT}: {len(homes)}"}

    def rag_chain(self, task: RagTask) -> dict[str, Any]:
        """Шукає в базі за одним підзапитом і відповідає на нього за знайденим.

        :param task: Підзапит та ітерація уточнення, до якої він належить.
        :returns: ``sub_results`` з одним результатом: запит, ітерація, відповідь і оголошення-джерела.
        """
        sources = self._search(task["query"])
        context = self._format_sources(sources)
        answer = self.llm.invoke(self._messages(RAG_ANSWER_PROMPT, f"Контекст:\n{context}\n\nПідзапит: {task['query']}"))
        logger.info("Sub-query '%s' matched %d listings", task["query"], len(sources))

        result = {"query": task["query"], "iteration": task["iteration"], "answer": answer.text, "sources": sources}
        return {"sub_results": [result]}

    def evaluate(self, state: GraphState) -> dict[str, Any]:
        """Оцінює, наскільки повно відповіді покривають запит користувача.

        :param state: Поточний стан графа.
        :returns: ``score``, ``score_reasoning``, ``missing_aspects`` і запис у ``score_history``.
        """
        user_msg = (
            f"Початковий запит:\n{state['user_query']}\n\n"
            f"Підзапити та відповіді:\n{self._format_results(state['sub_results'])}"
        )
        result = self._ask(self.llm, Evaluation, EVALUATE_PROMPT, user_msg)
        score, reasoning, missing = (
            (result.score, result.reasoning, result.missing_aspects) if result else (0, EVALUATION_FAILED_TEXT, [])
        )
        logger.info("Iteration %s: score %d/100 (threshold %s)", state["iteration"], score, state["min_score"])

        return {
            "score": score,
            "score_reasoning": reasoning,
            "missing_aspects": missing,
            "score_history": [{"iteration": state["iteration"], "score": score, "reasoning": reasoning}],
        }

    def clarify(self, state: GraphState) -> dict[str, Any]:
        """Формулює нові запити для того, чого ще бракує.

        :param state: Поточний стан графа.
        :returns: ``pending_queries`` і збільшена на 1 ``iteration``.
        """
        asked = self._bullets([result["query"] for result in state["sub_results"]])
        user_msg = (
            f"Початковий запит:\n{state['user_query']}\n\n"
            f"Вже виконані підзапити:\n{asked}\n\n"
            f"Нерозкриті аспекти:\n{self._bullets(state['missing_aspects'])}\n\n"
            f"Обґрунтування оцінки: {state['score_reasoning']}"
        )
        result = self._ask(self.llm, Clarification, CLARIFY_PROMPT, user_msg)
        queries = (
            self._clean(result.queries if result else [])[:MAX_CLARIFY_QUERIES]
            or state["missing_aspects"][:MAX_CLARIFY_QUERIES]
            or [state["user_query"]]
        )
        logger.info("Clarifying queries: %s", queries)

        return {"pending_queries": queries, "iteration": state["iteration"] + 1}

    def final_answer(self, state: GraphState) -> dict[str, Any]:
        """Формує фінальну відповідь; після відхиленої перевірки повідомляє моделі, що було не так.

        :param state: Поточний стан графа.
        :returns: ``final_answer`` у Markdown.
        """
        system = FINAL_ANSWER_PROMPT
        check = state.get("hallucination_check")
        if check and not check["consistent"]:
            system += f"{FIX_ANSWER_HEADER}\n{self._bullets(check['issues'])}\n{FIX_ANSWER_FOOTER}"

        response = self.llm.invoke(self._messages(system, self._full_context(state)))
        return {"final_answer": response.text}

    def hallucination_check(self, state: GraphState) -> dict[str, Any]:
        """Модель-суддя перевіряє фінальну відповідь за всім контекстом.

        Збій судді вважається успішною перевіркою, з ``score`` -1 і повідомленням ``error``.

        :param state: Поточний стан графа.
        :returns: ``hallucination_check``, ``hallucination_retries`` і запис в ``answer_versions``.
        """
        sources = self._collect_sources(state["sub_results"])
        user_msg = (
            f"Запит користувача:\n{state['user_query']}\n\n"
            f"КОНТЕКСТ — оголошення з бази:\n{self._format_sources(sources)}\n\n"
            f"КОНТЕКСТ — відповіді на підзапити:\n{self._format_results(state['sub_results'])}\n\n"
            f"ФІНАЛЬНА ВІДПОВІДЬ ДЛЯ ПЕРЕВІРКИ:\n{state['final_answer']}"
        )
        result = self._ask(self.judge_llm, HallucinationCheck, HALLUCINATION_CHECK_PROMPT, user_msg)
        check = result.model_dump() if result else {
            "consistent": True, "score": -1, "issues": [], "error": JUDGE_FAILED_TEXT,
        }
        logger.info("Hallucination check: consistent=%s, issues=%s", check["consistent"], check["issues"])

        return {
            "hallucination_check": check,
            "hallucination_retries": state["hallucination_retries"] + (0 if check["consistent"] else 1),
            "answer_versions": [{"answer": state["final_answer"], "check": check}],
        }

    @staticmethod
    def dispatch(state: GraphState) -> list[Send]:
        """Запускає по одному паралельному RAG-ланцюжку на кожен запит у черзі.

        :param state: Поточний стан графа.
        :returns: ``Send`` до ``rag_chain`` для кожного запиту.
        """
        return [Send("rag_chain", {"query": query, "iteration": state["iteration"]}) for query in state["pending_queries"]]

    @staticmethod
    def route_after_evaluate(state: GraphState) -> str:
        """Вирішує, чи уточнення завершено.

        :param state: Поточний стан графа.
        :returns: ``"done"``, якщо оцінка досягла порогу або ітерації вичерпано, інакше ``"clarify"``.
        """
        finished = state["score"] >= state["min_score"] or state["iteration"] >= state["max_iterations"]
        return "done" if finished else "clarify"

    @staticmethod
    def route_after_check(state: GraphState) -> str:
        """Вирішує, чи фінальну відповідь прийнято.

        :param state: Поточний стан графа.
        :returns: ``"done"``, якщо перевірку пройдено або перевищено ліміт повторів, інакше ``"regenerate"``.
        """
        accepted = state["hallucination_check"]["consistent"] or (
            state["hallucination_retries"] > settings.hallucination_max_retries
        )
        return "done" if accepted else "regenerate"

    def _build(self) -> CompiledStateGraph:
        graph = StateGraph(GraphState)
        graph.add_node("decompose", self.decompose)
        graph.add_node("fetch_data", self.fetch_data)
        graph.add_node("refine", self._build_refine())
        graph.add_node("final_answer", self.final_answer)
        graph.add_node("hallucination_check", self.hallucination_check)

        graph.add_edge(START, "decompose")
        graph.add_edge("decompose", "fetch_data")
        graph.add_edge("fetch_data", "refine")
        graph.add_edge("refine", "final_answer")
        graph.add_edge("final_answer", "hallucination_check")
        graph.add_conditional_edges(
            "hallucination_check", self.route_after_check, {"regenerate": "final_answer", "done": END},
        )
        return graph.compile()

    def _build_refine(self) -> CompiledStateGraph:
        graph = StateGraph(GraphState)
        graph.add_node("rag_chain", self.rag_chain)
        graph.add_node("evaluate", self.evaluate)
        graph.add_node("clarify", self.clarify)

        graph.add_conditional_edges(START, self.dispatch, ["rag_chain"])
        graph.add_edge("rag_chain", "evaluate")
        graph.add_conditional_edges("evaluate", self.route_after_evaluate, {"clarify": "clarify", "done": END})
        graph.add_conditional_edges("clarify", self.dispatch, ["rag_chain"])
        return graph.compile()

    @staticmethod
    def _ask(llm: BaseChatModel, schema: type[BaseModel], system: str, user: str) -> BaseModel | None:
        try:
            return llm.with_structured_output(schema).invoke([SystemMessage(system), HumanMessage(user)])
        except Exception as exc:
            logger.warning("%s request failed: %s", schema.__name__, exc)
            return None

    @staticmethod
    def _messages(system: str, user: str) -> list[BaseMessage]:
        return [SystemMessage(system), HumanMessage(user)]

    @staticmethod
    def _clean(queries: list[str]) -> list[str]:
        return [query.strip() for query in queries if query.strip()]

    @staticmethod
    def _bullets(items: list[str]) -> str:
        return "\n".join(f"- {item}" for item in items)

    @staticmethod
    def _search(query: str) -> list[dict[str, Any]]:
        try:
            matches = get_vector_store().search(query, TOP_K)
        except Exception as exc:
            logger.warning("Vector search failed: %s", exc)
            return []

        sources: dict[str, dict[str, Any]] = {}
        for match in matches:
            sources.setdefault(match["document_id"], {
                "document_id": match["document_id"],
                "chunk_id": match["chunk_id"],
                "name": match["name"],
                "price": match["price"],
                "url": match["url"],
                "photo_url": match["photo_ulr"],
                "score": match["score"],
                "text": (match["document_full_text"] or match["chunk_text"])[:MAX_DOC_CHARS],
            })

        return list(sources.values())

    @staticmethod
    def _collect_sources(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique = {source["document_id"]: source for result in results for source in result["sources"]}
        return list(unique.values())

    @staticmethod
    def _format_sources(sources: list[dict[str, Any]]) -> str:
        blocks = [
            f"[document_id={s['document_id']}] {s['name']} • {s['price']}\n"
            f"url: {s['url']}\nphoto_url: {s['photo_url']}\n{s['text']}"
            for s in sources
        ]
        return "\n\n---\n".join(blocks) or NO_DOCS_TEXT

    @staticmethod
    def _format_results(results: list[dict[str, Any]]) -> str:
        blocks = [
            f"### Підзапит {index} (ітерація {result['iteration']}): {result['query']}\n{result['answer']}"
            for index, result in enumerate(results, start=1)
        ]
        return "\n\n".join(blocks) or NO_ANSWERS_TEXT

    def _full_context(self, state: GraphState) -> str:
        history = "\n".join(
            f"- ітерація {entry['iteration']}: {entry['score']}/100 — {entry['reasoning']}"
            for entry in state["score_history"]
        )
        return (
            f"Запит користувача:\n{state['user_query']}\n\n"
            f"Підзапити після декомпозиції:\n{self._bullets(state['sub_queries'])}\n\n"
            f"Оновлення даних: {state['fetch_report']}\n\n"
            f"Історія оцінок повноти:\n{history}\n\n"
            f"Відповіді на підзапити (включно з уточнюючими):\n{self._format_results(state['sub_results'])}\n\n"
            f"Повні тексти знайдених оголошень:\n{self._format_sources(self._collect_sources(state['sub_results']))}"
        )
