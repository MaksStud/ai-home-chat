"""
LangGraph-граф агента нерухомості (Завдання 2).

    START -> decompose -> fetch_data -> [підграф refine] -> final_answer -> hallucination_check -> END
                                                            ^                    |
                                                            +--- (не пройшла) ---+

decompose — перший крок: модель розбиває запит на простіші підзапити.
fetch_data — допоміжний крок: за потреби довантажує свіжі оголошення з OLX у MongoDB (Завдання 1).

Завдання 3: hallucination_check — окрема модель (OLLAMA_JUDGE_MODEL) отримує весь контекст і фінальну
відповідь та перевіряє її на несуперечливість. Якщо перевірку не пройдено, відповідь перегенеровується
(не більше HALLUCINATION_MAX_RETRIES разів) з урахуванням знайдених проблем.

Підграф refine (уточнення запиту):

    START --Send x N--> rag_chain (паралельно, по одному на підзапит) -> evaluate
    evaluate --(score >= min_score або iteration >= max_iterations)--> END
    evaluate --(інакше)--> clarify --Send x M--> rag_chain  (цикл)
"""
import json
import functools
import logging
import os
import time
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agent.service.graph import prompts
from agent.service.graph.schemas import Clarification, Decomposition, Evaluation, HallucinationCheck, SearchParams
from agent.service.graph.state import GraphState, RagTask, SubResult

logger = logging.getLogger(__name__)

VectorSearchFn = Callable[[str, int], list[dict[str, Any]]]
FetchFn = Callable[[dict[str, Any]], str]

MAX_DOC_CHARS = 1500


def _default_vector_search(query: str, top_k: int) -> list[dict[str, Any]]:
    """
    Векторний пошук за замовчуванням у MongoDB через спільне векторне сховище агента.

    :param query: Текст запиту для пошуку.
    :param top_k: Максимальна кількість результатів.
    :return: Список знайдених фрагментів оголошень (document_id, chunk_text, url, score тощо).
    """
    from agent.service.llm.tools import get_vector_store
    return get_vector_store().search_by_text(query_text=query, top_k=top_k)


def _default_fetch(params: dict[str, Any]) -> str:
    """
    Довантаження свіжих оголошень з OLX за замовчуванням через інструмент ``search_apartments`` (Завдання 1).

    :param params: Параметри пошуку (місто, ціна, кімнати тощо) у форматі аргументів інструмента.
    :return: Текстовий результат інструмента (JSON зі списком оголошень або повідомлення про помилку).
    """
    from agent.service.llm.tools import search_apartments
    return str(search_apartments.invoke(params))


def _text(message: Any) -> str:
    """
    Текст відповіді моделі.

    Gemini повертає content списком частин, Ollama — рядком; функція зводить обидва варіанти до рядка.

    :param message: Повідомлення моделі (або будь-яке значення без атрибута ``content``).
    :return: Текст відповіді.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in content if isinstance(p, (str, dict)))
    return str(content)


def _short(text: Any, limit: int = 400) -> str:
    """
    Скорочений однорядковий вигляд тексту для логів.

    :param text: Довільне значення, що буде перетворене на рядок.
    :param limit: Максимальна довжина результату (без урахування символу «…»).
    :return: Текст без переносів рядків, обрізаний до ``limit`` символів.
    """
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[:limit] + "…"


def _logged(name: str, fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """
    Обгортка вузла графа: логує старт, тривалість і ключі оновлення стану.

    :param name: Назва вузла для логів.
    :param fn: Функція вузла, що приймає стан і повертає оновлення стану.
    :return: Обгорнута функція вузла з тією ж сигнатурою.
    """
    @functools.wraps(fn)
    def wrapper(state: Any) -> dict[str, Any]:
        """
        Викликає вузол графа з логуванням старту, тривалості та оновлених ключів стану.

        :param state: Стан графа (або вхід RAG-вузла), переданий LangGraph.
        :return: Оновлення стану, повернене обгорнутим вузлом.
        """
        extra = f" '{_short(state.get('query'), 120)}'" if isinstance(state, dict) and "query" in state else ""
        logger.info("[graph] ▶ %s%s — старт", name, extra)
        started = time.time()
        result = fn(state)
        logger.info("[graph] ✔ %s%s — %.1f с, оновлено: %s", name, extra, time.time() - started, list(result))
        return result
    return wrapper


def _messages(system: str, user: str) -> list:
    """
    Формує список повідомлень для виклику моделі.

    :param system: Текст системного промпту.
    :param user: Текст повідомлення користувача.
    :return: Список із системного та користувацького повідомлень.
    """
    return [SystemMessage(content=system), HumanMessage(content=user)]


def _format_results(results: list[SubResult]) -> str:
    """
    Форматує відповіді на підзапити у текстові блоки для промптів.

    :param results: Результати RAG-ланцюжків.
    :return: Текст із блоками «Підзапит N (ітерація K)» або «Відповідей ще немає.», якщо результатів немає.
    """
    blocks = []
    for idx, res in enumerate(results, start=1):
        blocks.append(f"### Підзапит {idx} (ітерація {res['iteration']}): {res['query']}\n{res['answer']}")
    return "\n\n".join(blocks) or "Відповідей ще немає."


def _make_generator_llm() -> BaseChatModel:
    """
    Створює основну модель графа.

    LLM_PROVIDER=gemini — Google Gemini (швидко, потрібен GOOGLE_API_KEY),
    інакше — локальна модель в Ollama (OLLAMA_MODEL).

    :return: Чат-модель генератора.
    :raises RuntimeError: Якщо LLM_PROVIDER=gemini, але не задано GOOGLE_API_KEY.
    """
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "gemini":
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("LLM_PROVIDER=gemini, але не задано GOOGLE_API_KEY (додайте його у файл .env)")
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
        logger.info("[graph] Генератор: Gemini (%s)", model)
        # max_retries — повтори з паузою при 429 (ліміти безкоштовного тарифу)
        return ChatGoogleGenerativeAI(model=model, temperature=0.1, max_retries=6)

    model = os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
    logger.info("[graph] Генератор: Ollama (%s)", model)
    return ChatOllama(
        model=model,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.1,
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
    )


def _make_judge_llm() -> BaseChatModel:
    """
    Створює окрему модель-суддю для перевірки на галюцинації (Завдання 3).

    JUDGE_PROVIDER=gemini — Gemini (GEMINI_JUDGE_MODEL, має відрізнятися від генератора GEMINI_MODEL),
    інакше — локальна модель в Ollama (OLLAMA_JUDGE_MODEL).

    :return: Чат-модель судді.
    :raises RuntimeError: Якщо JUDGE_PROVIDER=gemini, але не задано GOOGLE_API_KEY.
    """
    provider = os.getenv("JUDGE_PROVIDER", "ollama").strip().lower()
    if provider == "gemini":
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("JUDGE_PROVIDER=gemini, але не задано GOOGLE_API_KEY (додайте його у файл .env)")
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.5-flash-lite")
        if model == os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"):
            logger.warning("[graph] Суддя і генератор — одна й та сама модель (%s); краще обрати іншу", model)
        logger.info("[graph] Суддя: Gemini (%s)", model)
        return ChatGoogleGenerativeAI(model=model, temperature=0.0, max_retries=6)

    model = os.getenv("OLLAMA_JUDGE_MODEL", "llama3.1:8b")
    logger.info("[graph] Суддя: Ollama (%s)", model)
    return ChatOllama(
        model=model,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.0,
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
    )


class RealEstateGraph:
    """
    Будує та запускає LangGraph-граф: декомпозиція -> підграф уточнення з паралельним RAG -> фінальна відповідь.

    Після фінальної відповіді окрема модель-суддя перевіряє її на галюцинації; за потреби відповідь перегенеровується.
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        judge_llm: BaseChatModel | None = None,
        vector_search: VectorSearchFn | None = None,
        fetch: FetchFn | None = None,
        top_k: int = 5,
        min_score: int | None = None,
        max_iterations: int | None = None,
        max_hallucination_retries: int | None = None,
    ) -> None:
        """
        Ініціалізує моделі, функції пошуку та параметри циклів і компілює граф.

        :param llm: Основна модель-генератор; якщо None — створюється з env (LLM_PROVIDER).
        :param judge_llm: Модель-суддя для перевірки на галюцинації; якщо None — створюється з env (JUDGE_PROVIDER).
        :param vector_search: Функція векторного пошуку ``(query, top_k) -> list[dict]``; за замовчуванням — MongoDB.
        :param fetch: Функція довантаження оголошень з OLX ``(params) -> str``; за замовчуванням — ``search_apartments``.
        :param top_k: Кількість фрагментів, що повертає векторний пошук для одного підзапиту.
        :param min_score: Поріг оцінки повноти (0-100); якщо None — GRAPH_MIN_SCORE (75).
        :param max_iterations: Максимум ітерацій підграфа уточнення; якщо None — GRAPH_MAX_ITERATIONS (3).
        :param max_hallucination_retries: Максимум перегенерацій після невдалої перевірки;
            якщо None — HALLUCINATION_MAX_RETRIES (1).
        """
        self.llm = llm or _make_generator_llm()
        # Окрема модель-суддя для перевірки на галюцинації (за замовчуванням — інша модель, ніж генератор)
        self.judge_llm = judge_llm or _make_judge_llm()
        self.max_hallucination_retries = (
            max_hallucination_retries if max_hallucination_retries is not None
            else int(os.getenv("HALLUCINATION_MAX_RETRIES", "1"))
        )
        self.vector_search = vector_search or _default_vector_search
        self.fetch = fetch or _default_fetch
        self.top_k = top_k
        self.min_score = min_score if min_score is not None else int(os.getenv("GRAPH_MIN_SCORE", "75"))
        self.max_iterations = max_iterations if max_iterations is not None else int(os.getenv("GRAPH_MAX_ITERATIONS", "3"))
        self.graph = self._build()

    # ------------------------------------------------------------------ вузли основного графа

    def fetch_data(self, state: GraphState) -> dict[str, Any]:
        """
        Крок 2: за потреби оновлює базу свіжими оголошеннями з OLX перед RAG-пошуком (Завдання 1).

        Модель витягує з запиту параметри пошуку (:class:`SearchParams`); якщо місто не вказано, оновлення пропускається.

        :param state: Поточний стан графа.
        :return: Оновлення стану з ключем ``fetch_report`` — текстовим звітом про оновлення даних.
        """
        if not state.get("fetch_fresh", True):
            return {"fetch_report": "Оновлення даних пропущено."}
        try:
            params = self.llm.with_structured_output(SearchParams).invoke(
                _messages(prompts.EXTRACT_PARAMS_PROMPT, state["user_query"])
            )
        except Exception as exc:
            logger.warning("[graph.fetch_data] Не вдалося витягнути параметри: %s", exc)
            return {"fetch_report": f"Не вдалося витягнути параметри пошуку: {exc}"}
        if not params or not params.city:
            return {"fetch_report": "Місто не вказано — пошук лише по збережених оголошеннях."}
        args = {k: v for k, v in params.model_dump().items() if v not in (None, False)}
        logger.info("[graph.fetch_data] Параметри з запиту → парсинг OLX: %s", args)
        try:
            raw = self.fetch(args)
            report = raw.split("\n\nВАЖЛИВА ІНСТРУКЦІЯ")[0]
            try:
                count = len(json.loads(report))
                report = f"Завантажено та проіндексовано {count} оголошень ({args})."
            except ValueError:
                pass
        except Exception as exc:
            logger.warning("[graph.fetch_data] Помилка парсингу: %s", exc)
            report = f"Помилка оновлення даних: {exc}"
        logger.info("[graph.fetch_data] %s", report)
        return {"fetch_report": report}

    def decompose(self, state: GraphState) -> dict[str, Any]:
        """
        Крок 1: декомпозиція запиту користувача на кілька простіших підзапитів.

        Залишає не більше 5 підзапитів; якщо декомпозиція не вдалася — використовується сам запит.

        :param state: Поточний стан графа.
        :return: Оновлення стану: ``sub_queries``, ``pending_queries``, ``iteration``, ``min_score``, ``max_iterations``.
        """
        try:
            result = self.llm.with_structured_output(Decomposition).invoke(
                _messages(prompts.DECOMPOSE_PROMPT, state["user_query"])
            )
            sub_queries = [q.strip() for q in (result.sub_queries if result else []) if q and q.strip()]
        except Exception as exc:
            logger.warning("[graph.decompose] Помилка декомпозиції: %s", exc)
            sub_queries = []
        sub_queries = sub_queries[:5] or [state["user_query"]]
        logger.info("[graph.decompose] Підзапити: %s", sub_queries)
        return {
            "sub_queries": sub_queries,
            "pending_queries": sub_queries,
            "iteration": 1,
            "min_score": self.min_score if state.get("min_score") is None else state["min_score"],
            "max_iterations": self.max_iterations if state.get("max_iterations") is None else state["max_iterations"],
        }

    def final_answer(self, state: GraphState) -> dict[str, Any]:
        """
        Фінальний вузол: окремий виклик моделі з усім контекстом формує відповідь з відповідей на підзапити.

        Якщо попередня перевірка на галюцинації не пройдена, до системного промпту додається список знайдених проблем.

        :param state: Поточний стан графа.
        :return: Оновлення стану з ключем ``final_answer``.
        """
        user_msg = self._full_context(state)
        system = prompts.FINAL_ANSWER_PROMPT
        previous_check = state.get("hallucination_check") or {}
        if previous_check and not previous_check.get("consistent", True):
            issues = "\n".join(f"- {i}" for i in previous_check.get("issues", [])) or "- (без деталей)"
            system += prompts.FINAL_ANSWER_FIX_SUFFIX.format(issues=issues)
        logger.info("[graph.final_answer] Контекст для фінальної відповіді: %d символів", len(user_msg))
        response = self.llm.invoke(_messages(system, user_msg))
        logger.info("[graph.final_answer] Відповідь: %s", _short(_text(response), 600))
        return {"final_answer": _text(response)}

    def hallucination_check(self, state: GraphState) -> dict[str, Any]:
        """
        Завдання 3: окрема модель перевіряє фінальну відповідь на галюцинації та несуперечливість контексту.

        Судді передається запит, усі оголошення-джерела, відповіді на підзапити та фінальна відповідь.
        У разі помилки виклику відповідь вважається несуперечливою (score=-1, з полем ``error``).

        :param state: Поточний стан графа.
        :return: Оновлення стану: ``hallucination_check``, ``hallucination_retries``, ``answer_versions``.
        """
        context_docs: dict[str, str] = {}
        for res in state.get("sub_results", []):
            for s in res.get("sources", []):
                key = s.get("document_id") or s.get("url")
                if key and key not in context_docs:
                    context_docs[key] = (
                        f"[document_id={s.get('document_id')}] url: {s.get('url')} photo_url: {s.get('photo_url')}\n"
                        f"{s.get('text', '')}"
                    )
        docs_text = "\n\n---\n".join(context_docs.values()) or "(порожньо)"
        user_msg = (
            f"Запит користувача:\n{state['user_query']}\n\n"
            f"КОНТЕКСТ — оголошення з бази:\n{docs_text}\n\n"
            f"КОНТЕКСТ — відповіді на підзапити:\n{_format_results(state.get('sub_results', []))}\n\n"
            f"ФІНАЛЬНА ВІДПОВІДЬ ДЛЯ ПЕРЕВІРКИ:\n{state.get('final_answer', '')}"
        )
        try:
            check = self.judge_llm.with_structured_output(HallucinationCheck).invoke(
                _messages(prompts.HALLUCINATION_CHECK_PROMPT, user_msg)
            )
            result = check.model_dump()
        except Exception as exc:
            logger.warning("[graph.hallucination_check] Помилка перевірки: %s", exc)
            result = {"consistent": True, "score": -1, "issues": [], "error": str(exc)}
        retries = state.get("hallucination_retries", 0)
        logger.info(
            "[graph.hallucination_check] consistent=%s, обґрунтованість=%s, проблеми: %s",
            result.get("consistent"), result.get("score"), result.get("issues"),
        )
        return {
            "hallucination_check": result,
            "hallucination_retries": retries + (0 if result.get("consistent") else 1),
            "answer_versions": [{"answer": state.get("final_answer", ""), "check": result}],
        }

    # ------------------------------------------------------------------ вузли підграфа уточнення

    def rag_chain(self, task: RagTask) -> dict[str, Any]:
        """
        RAG-ланцюжок для одного підзапиту: векторний пошук у MongoDB + запит до LLM.

        :param task: Вхід паралельного RAG-вузла (підзапит і номер ітерації).
        :return: Оновлення стану з ключем ``sub_results`` — список з одним :class:`SubResult`.
        """
        query = task["query"]
        try:
            matches = self.vector_search(query, self.top_k)
        except Exception as exc:
            logger.warning("[graph.rag_chain] Помилка векторного пошуку: %s", exc)
            matches = []

        docs: dict[str, dict[str, Any]] = {}
        for m in matches:
            doc_id = m.get("document_id", "")
            if doc_id not in docs:
                docs[doc_id] = m
        context = "\n\n---\n".join(
            f"[document_id={d}, score={m.get('score')}]\nurl: {m.get('url', '')}\nphoto_url: {m.get('photo_ulr', '')}\n"
            f"{(m.get('document_full_text') or m.get('chunk_text', ''))[:MAX_DOC_CHARS]}"
            for d, m in docs.items()
        ) or "У базі не знайдено релевантних оголошень."

        response = self.llm.invoke(_messages(prompts.RAG_ANSWER_PROMPT, f"Контекст:\n{context}\n\nПідзапит: {query}"))
        sources = [
            {
                "document_id": d, "chunk_id": m.get("chunk_id"), "name": m.get("name"), "price": m.get("price"),
                "url": m.get("url"), "photo_url": m.get("photo_ulr"), "score": m.get("score"),
                "text": (m.get("document_full_text") or m.get("chunk_text", ""))[:MAX_DOC_CHARS],
            }
            for d, m in docs.items()
        ]
        logger.info(
            "[graph.rag_chain] '%s' → знайдено %d оголошень: %s", _short(query, 120), len(sources),
            [f"{s.get('name')} ({s.get('price')} грн, score={s.get('score')})" for s in sources],
        )
        logger.info("[graph.rag_chain] Відповідь LLM на '%s': %s", _short(query, 120), _short(_text(response)))
        result: SubResult = {"query": query, "iteration": task["iteration"], "answer": _text(response), "sources": sources}
        return {"sub_results": [result]}

    def evaluate(self, state: GraphState) -> dict[str, Any]:
        """
        Збирає всі результати підзапитів і оцінює відповідь у шкалі 0-100.

        :param state: Поточний стан графа.
        :return: Оновлення стану: ``score``, ``score_reasoning``, ``missing_aspects``, ``score_history``.
        """
        user_msg = (
            f"Початковий запит:\n{state['user_query']}\n\n"
            f"Підзапити та відповіді:\n{_format_results(state.get('sub_results', []))}"
        )
        try:
            ev = self.llm.with_structured_output(Evaluation).invoke(_messages(prompts.EVALUATE_PROMPT, user_msg))
            score, reasoning, missing = int(ev.score), ev.reasoning, list(ev.missing_aspects)
        except Exception as exc:
            logger.warning("[graph.evaluate] Помилка оцінювання: %s", exc)
            score, reasoning, missing = 0, f"Помилка оцінювання: {exc}", []
        logger.info(
            "[graph.evaluate] Ітерація %s: оцінка %d/100 (поріг %s). Обґрунтування: %s. Не розкрито: %s",
            state.get("iteration"), score, state.get("min_score"), _short(reasoning), missing,
        )
        return {
            "score": score,
            "score_reasoning": reasoning,
            "missing_aspects": missing,
            "score_history": [{"iteration": state.get("iteration", 1), "score": score, "reasoning": reasoning}],
        }

    def clarify(self, state: GraphState) -> dict[str, Any]:
        """
        Генерує уточнюючі запити, які циклічно повертаються на вхід паралельних RAG-ланцюжків.

        Залишає не більше 3 запитів; якщо генерація не вдалася — використовує нерозкриті аспекти або сам запит.

        :param state: Поточний стан графа.
        :return: Оновлення стану: ``pending_queries`` та збільшений на 1 ``iteration``.
        """
        asked = [r["query"] for r in state.get("sub_results", [])]
        user_msg = (
            f"Початковий запит:\n{state['user_query']}\n\n"
            f"Вже виконані підзапити:\n" + "\n".join(f"- {q}" for q in asked) + "\n\n"
            f"Нерозкриті аспекти:\n" + "\n".join(f"- {a}" for a in state.get("missing_aspects", [])) + "\n\n"
            f"Обґрунтування оцінки: {state.get('score_reasoning', '')}"
        )
        try:
            result = self.llm.with_structured_output(Clarification).invoke(_messages(prompts.CLARIFY_PROMPT, user_msg))
            queries = [q.strip() for q in (result.queries if result else []) if q and q.strip()]
        except Exception as exc:
            logger.warning("[graph.clarify] Помилка генерації уточнень: %s", exc)
            queries = []
        queries = queries[:3] or list(state.get("missing_aspects", []))[:3] or [state["user_query"]]
        logger.info("[graph.clarify] Уточнюючі запити: %s", queries)
        return {"pending_queries": queries, "iteration": state.get("iteration", 1) + 1}

    # ------------------------------------------------------------------ маршрутизація

    @staticmethod
    def dispatch(state: GraphState) -> list[Send]:
        """
        Паралельний запуск RAG-ланцюжка для кожного запиту з pending_queries.

        :param state: Поточний стан графа.
        :return: Список команд ``Send`` до вузла ``rag_chain`` — по одній на запит.
        """
        return [
            Send("rag_chain", {"query": q, "iteration": state.get("iteration", 1)})
            for q in state.get("pending_queries", [])
        ]

    @staticmethod
    def route_after_evaluate(state: GraphState) -> str:
        """
        Маршрутизація після оцінювання: вихід з підграфа або ще одна ітерація уточнення.

        :param state: Поточний стан графа.
        :return: ``"done"``, якщо оцінка не нижча за поріг або досягнуто max_iterations, інакше ``"clarify"``.
        """
        if state.get("score", 0) >= state.get("min_score", 75):
            logger.info("[graph.route] Оцінка прийнятна → вихід з підграфа")
            return "done"
        if state.get("iteration", 1) >= state.get("max_iterations", 3):
            logger.info("[graph.route] Досягнуто max_iterations=%s → вихід з підграфа", state.get("max_iterations"))
            return "done"
        logger.info("[graph.route] Оцінка нижча за поріг → генерація уточнюючих запитів")
        return "clarify"

    def route_after_check(self, state: GraphState) -> str:
        """
        Маршрутизація після перевірки на галюцинації: завершення або перегенерація фінальної відповіді.

        :param state: Поточний стан графа.
        :return: ``"done"``, якщо перевірку пройдено або вичерпано ліміт перегенерацій, інакше ``"regenerate"``.
        """
        check = state.get("hallucination_check") or {}
        if check.get("consistent", True):
            return "done"
        if state.get("hallucination_retries", 0) > self.max_hallucination_retries:
            return "done"
        return "regenerate"

    # ------------------------------------------------------------------ побудова

    @staticmethod
    def _collect_sources(results: list[SubResult]) -> list[dict[str, Any]]:
        """
        Унікальні оголошення-джерела з усіх RAG-ланцюжків (разом з повним текстом).

        :param results: Результати RAG-ланцюжків.
        :return: Список унікальних (за document_id або url) джерел з полями document_id, name, price, url, photo_url, text.
        """
        seen: dict[str, dict[str, Any]] = {}
        for res in results:
            for s in res.get("sources", []):
                key = s.get("document_id") or s.get("url")
                if key and key not in seen:
                    seen[key] = {k: s.get(k) for k in ("document_id", "name", "price", "url", "photo_url", "text")}
        return list(seen.values())

    def _full_context(self, state: GraphState) -> str:
        """
        Увесь контекст (стан) графа у текстовому вигляді для фінального вузла.

        :param state: Поточний стан графа.
        :return: Текст із запитом, підзапитами, звітом оновлення даних, історією оцінок, відповідями та оголошеннями.
        """
        sources = self._collect_sources(state.get("sub_results", []))
        docs = "\n\n---\n".join(
            f"[document_id={s['document_id']}] {s.get('name')} • {s.get('price')} грн\n"
            f"url: {s.get('url')}\nphoto_url: {s.get('photo_url')}\n{s.get('text', '')}"
            for s in sources
        ) or "(у базі не знайдено оголошень)"
        history = "\n".join(
            f"- ітерація {h['iteration']}: {h['score']}/100 — {h.get('reasoning', '')}"
            for h in state.get("score_history", [])
        )
        return (
            f"Запит користувача:\n{state['user_query']}\n\n"
            f"Підзапити після декомпозиції:\n" + "\n".join(f"- {q}" for q in state.get("sub_queries", [])) + "\n\n"
            f"Оновлення даних: {state.get('fetch_report', '')}\n\n"
            f"Історія оцінок повноти:\n{history}\n\n"
            f"Відповіді на підзапити (включно з уточнюючими):\n{_format_results(state.get('sub_results', []))}\n\n"
            f"Повні тексти знайдених оголошень:\n{docs}"
        )

    def _build_refine_subgraph(self):
        """
        Будує підграф уточнення: паралельні rag_chain -> evaluate -> (clarify -> rag_chain)* -> END.

        :return: Скомпільований підграф уточнення.
        """
        sub = StateGraph(GraphState)
        sub.add_node("rag_chain", _logged("rag_chain", self.rag_chain))
        sub.add_node("evaluate", _logged("evaluate", self.evaluate))
        sub.add_node("clarify", _logged("clarify", self.clarify))
        sub.add_conditional_edges(START, self.dispatch, ["rag_chain"])
        sub.add_edge("rag_chain", "evaluate")
        sub.add_conditional_edges("evaluate", self.route_after_evaluate, {"clarify": "clarify", "done": END})
        sub.add_conditional_edges("clarify", self.dispatch, ["rag_chain"])
        return sub.compile()

    def _build(self):
        """
        Будує основний граф: decompose -> fetch_data -> refine -> final_answer -> hallucination_check.

        :return: Скомпільований основний граф.
        """
        graph = StateGraph(GraphState)
        graph.add_node("fetch_data", _logged("fetch_data", self.fetch_data))
        graph.add_node("decompose", _logged("decompose", self.decompose))
        graph.add_node("refine", self._build_refine_subgraph())
        graph.add_node("final_answer", _logged("final_answer", self.final_answer))
        graph.add_node("hallucination_check", _logged("hallucination_check", self.hallucination_check))
        graph.add_edge(START, "decompose")
        graph.add_edge("decompose", "fetch_data")
        graph.add_edge("fetch_data", "refine")
        graph.add_edge("refine", "final_answer")
        graph.add_edge("final_answer", "hallucination_check")
        graph.add_conditional_edges(
            "hallucination_check", self.route_after_check, {"regenerate": "final_answer", "done": END},
        )
        return graph.compile()

    def run(
        self, query: str, fetch_fresh: bool = True,
        min_score: int | None = None, max_iterations: int | None = None,
    ) -> GraphState:
        """
        Запускає граф для запиту користувача.

        :param query: Запит користувача.
        :param fetch_fresh: Чи довантажувати свіжі оголошення з OLX перед пошуком.
        :param min_score: Поріг оцінки повноти для цього запуску; якщо None — значення з конструктора.
        :param max_iterations: Максимум ітерацій уточнення для цього запуску; якщо None — значення з конструктора.
        :return: Фінальний стан графа (зокрема ``final_answer``, ``sub_results``, ``hallucination_check``).
        """
        initial: GraphState = {"user_query": query, "fetch_fresh": fetch_fresh, "sub_results": [], "score_history": [],
            "hallucination_retries": 0, "answer_versions": [],
        }
        if min_score is not None:
            initial["min_score"] = min_score
        if max_iterations is not None:
            initial["max_iterations"] = max_iterations
        return self.graph.invoke(initial, {"recursion_limit": 100})
