"""Сервіс AI-агента з нерухомості на базі локальної моделі Ollama.

Містить клас :class:`OllamaService`, який обгортає ``ChatOllama`` з LangChain, прив'язує до моделі
інструменти (Tools) пошуку квартир, веде історію діалогу та виконує цикл викликів інструментів
до отримання фінальної відповіді.
"""
import json
import logging
import os
from typing import Any
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

from agent.service.llm.prompts import REAL_ESTATE_AGENT_SYSTEM_PROMPT
from agent.service.llm.tools import AVAILABLE_TOOLS

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


class OllamaService:
    """Сервіс для взаємодії з локальною моделлю Ollama через LangChain з підтримкою інструментів (Tools).

    Зберігає історію діалогу (починається із системного промпту), автоматично виконує запитані моделлю
    інструменти та гарантує наявність фото й посилань на оголошення у фінальній відповіді.
    """

    def __init__(
        self, model: str | None = None, base_url: str | None = None,
        temperature: float = 0.2, system_prompt: str = REAL_ESTATE_AGENT_SYSTEM_PROMPT,
        tools: list[Any] | None = None,
    ) -> None:
        """Ініціалізує параметри моделі, реєструє інструменти та створює LLM з порожньою історією.

        :param model: Назва моделі Ollama; якщо None — береться зі змінної ``OLLAMA_MODEL`` (за замовчуванням
            ``qwen2.5:14b``).
        :param base_url: URL сервера Ollama; якщо None — береться зі змінної ``OLLAMA_BASE_URL``
            (за замовчуванням ``http://localhost:11434``).
        :param temperature: Температура генерації моделі.
        :param system_prompt: Системний промпт, з якого починається історія діалогу.
        :param tools: Список інструментів LangChain; якщо None — використовуються ``AVAILABLE_TOOLS``.
        """
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:14b")
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        logger.info("[OllamaService.__init__ | Крок 1] Ініціалізація параметрів моделі (%s, url=%s)", self.model, self.base_url)
        self.temperature = temperature
        self.system_prompt = system_prompt

        self.tools = tools if tools is not None else AVAILABLE_TOOLS
        self.tools_map = {t.name: t for t in self.tools}
        logger.info("[OllamaService.__init__ | Крок 2] Зареєстровано інструменти: %s", list(self.tools_map.keys()))

        self.llm = self._init_llm()
        self.history: list[BaseMessage] = [SystemMessage(content=self.system_prompt)]

    def _init_llm(self) -> Any:
        """Створює екземпляр ChatOllama та прив'язує до нього інструменти за наявності.

        :return: Модель ChatOllama з прив'язаними інструментами (або без них, якщо список інструментів порожній).
        """
        logger.info("[OllamaService._init_llm | Крок 1] Створення ChatOllama та прив'язка тулзів")
        base_llm = ChatOllama(model=self.model, base_url=self.base_url, temperature=self.temperature)
        return base_llm.bind_tools(self.tools) if self.tools else base_llm

    def reset_history(self) -> None:
        """Очищує історію діалогу, залишаючи лише системний промпт."""
        logger.info("[OllamaService.reset_history | Крок 1] Скидання історії повідомлень чату")
        self.history = [SystemMessage(content=self.system_prompt)]

    @staticmethod
    def _format_context(context: str | list[Any] | dict[str, Any]) -> str:
        """Перетворює контекст (рядок, список об'єктів Home або словник) у текстовий вигляд.

        :param context: Контекст запиту: рядок, список об'єктів (наприклад, Home) або словник.
        :return: Текстове представлення контексту; елементи списку розділяються порожнім рядком.
        """
        logger.info("[OllamaService._format_context | Крок 1] Форматування контексту (тип=%s)", type(context).__name__)
        if isinstance(context, str):
            return context
        if isinstance(context, list):
            return "\n\n".join(str(item) for item in context)
        return str(context)

    def _prepare_messages(
        self, query: str, context: str | list[Any] | dict[str, Any] = "",
        system_prompt: str | None = None, use_history: bool = True,
    ) -> list[BaseMessage]:
        """Формує повідомлення користувача та повертає актуальний список повідомлень (з історією або без).

        Якщо використовується історія і не передано окремий системний промпт, повідомлення додається
        до ``self.history``; інакше створюється ізольований список із системного та користувацького повідомлень.

        :param query: Текст запиту користувача.
        :param context: Додатковий контекст (рядок, список об'єктів або словник), що додається перед запитом.
        :param system_prompt: Альтернативний системний промпт для ізольованого виклику без історії.
        :param use_history: Чи додавати повідомлення до історії діалогу.
        :return: Список повідомлень для передачі в модель.
        """
        logger.info("[OllamaService._prepare_messages | Крок 1] Підготовка повідомлення та контексту")
        formatted_context = self._format_context(context)
        user_content = f"Контекст:\n{formatted_context}\n\nЗапит:\n{query}" if formatted_context else query
        human_msg = HumanMessage(content=user_content)

        if use_history and system_prompt is None:
            logger.info("[OllamaService._prepare_messages | Крок 2] Додавання HumanMessage до історії діалогу")
            if self.history and isinstance(self.history[0], SystemMessage):
                self.history[0] = SystemMessage(content=self.system_prompt)
            self.history.append(human_msg)
            return self.history

        active_system_prompt = system_prompt or self.system_prompt
        logger.info("[OllamaService._prepare_messages | Крок 2] Створення ізольованого списку повідомлень")
        return [SystemMessage(content=active_system_prompt), human_msg]

    def _invoke_single_tool(self, tool_call: dict[str, Any], iteration: int, idx: int) -> ToolMessage:
        """Виконує один конкретний виклик інструменту та повертає результат у вигляді ToolMessage.

        Якщо інструмент не знайдено або він завершився з помилкою, текст помилки повертається
        у ToolMessage замість винятку.

        :param tool_call: Опис виклику від моделі (ключі ``name``, ``args``, ``id``).
        :param iteration: Номер ітерації циклу викликів інструментів (для логування).
        :param idx: Порядковий номер виклику в межах ітерації (для логування).
        :return: ToolMessage з результатом або повідомленням про помилку.
        """
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        selected_tool = self.tools_map.get(tool_name)

        if not selected_tool:
            logger.warning("[OllamaService._invoke_single_tool] Інструмент '%s' не знайдено!", tool_name)
            return ToolMessage(content=f"Помилка: інструмент '{tool_name}' не знайдено.", tool_call_id=tool_call["id"])

        logger.info(
            "[OllamaService._invoke_single_tool | Ітерація %d, Тул #%d] Запуск '%s' з аргументами: %s",
            iteration, idx, tool_name, tool_args,
        )
        try:
            tool_output = selected_tool.invoke(tool_args)
        except Exception as exc:
            logger.error("[OllamaService._invoke_single_tool | Помилка] '%s': %s", tool_name, exc)
            return ToolMessage(
                content=f"Помилка виконання інструменту '{tool_name}': {exc}",
                tool_call_id=tool_call["id"],
            )

        logger.info(
            "[OllamaService._invoke_single_tool | Ітерація %d, Тул #%d] '%s' повернув %d символів даних",
            iteration, idx, tool_name, len(str(tool_output)),
        )
        return ToolMessage(content=str(tool_output), tool_call_id=tool_call["id"])

    def _execute_tool_calls(self, response: AIMessage, messages: list[BaseMessage]) -> AIMessage:
        """Циклічно обробляє всі запити моделі на виклик інструментів до отримання фінальної відповіді.

        :param response: Відповідь моделі, яка може містити ``tool_calls``.
        :param messages: Список повідомлень діалогу; доповнюється результатами інструментів і відповідями моделі.
        :return: Фінальна відповідь моделі без запитів на виклик інструментів.
        """
        if not getattr(response, "tool_calls", None):
            logger.info("[OllamaService._execute_tool_calls | Крок 1] Модель не запитувала виклик інструментів")
            return response

        iteration = 1
        while getattr(response, "tool_calls", None):
            logger.info(
                "[OllamaService._execute_tool_calls | Ітерація %d, Крок 1] Отримано %d tool_calls від моделі",
                iteration, len(response.tool_calls),
            )
            for idx, tool_call in enumerate(response.tool_calls, start=1):
                tool_message = self._invoke_single_tool(tool_call, iteration, idx)
                messages.append(tool_message)

            logger.info(
                "[OllamaService._execute_tool_calls | Ітерація %d, Крок 2] Відправка результатів тулзів назад у модель...",
                iteration,
            )
            response = self.llm.invoke(messages)
            messages.append(response)
            iteration += 1

        logger.info("[OllamaService._execute_tool_calls | Завершено] Фінальну відповідь після тулзів отримано")
        return response

    @staticmethod
    def _ensure_media_links(answer: str, messages: list[BaseMessage], start_idx: int) -> str:
        """Якщо модель опустила фото або посилання на OLX у тексті, додає блок із фото та посиланнями з ToolMessage.

        :param answer: Текст відповіді моделі.
        :param messages: Повний список повідомлень діалогу.
        :param start_idx: Індекс, з якого шукати нові ToolMessage, створені під час поточного запиту.
        :return: Відповідь без змін або доповнена блоком карток із фото та посиланнями на оголошення.
        """
        has_photo = "![" in answer or "olxcdn.com" in answer
        has_link = "olx.ua/d/" in answer or "obyavlenie" in answer
        if has_photo and has_link:
            return answer

        new_tool_messages = [m for m in messages[start_idx:] if isinstance(m, ToolMessage)]
        if not new_tool_messages:
            return answer

        cards: list[str] = []
        for tm in new_tool_messages:
            raw = str(tm.content).split("\n\nВАЖЛИВА ІНСТРУКЦІЯ")[0].strip()
            try:
                items = json.loads(raw)
                if not isinstance(items, list):
                    continue
                for item in items:
                    name = item.get("name", "Квартира")
                    price = item.get("price", "")
                    currency = item.get("currency", "UAH")
                    url = item.get("url", "")
                    photo = item.get("photo_ulr", "")
                    if not url and not photo:
                        continue
                    card_lines = [f"### 🏠 {name} ({price} {currency})"]
                    if photo and photo not in answer:
                        card_lines.append(f"![Фото квартири]({photo})")
                    if url and url not in answer:
                        card_lines.append(f"🔗 [Переглянути оголошення на OLX]({url})")
                    cards.append("\n\n".join(card_lines))
            except Exception:
                continue

        if not cards:
            return answer

        logger.info("[OllamaService._ensure_media_links] Додано блок із фото та прямими посиланнями на OLX (%d шт.)", len(cards))
        return answer + "\n\n---\n### 📸 Фото та посилання на знайдені оголошення:\n\n" + "\n\n".join(cards)

    def ask(
        self, query: str, context: str | list[Any] | dict[str, Any] = "",
        system_prompt: str | None = None, use_history: bool = True,
    ) -> str:
        """Відправляє запит до моделі, автоматично викликає інструменти парсингу за потреби та повертає відповідь.

        :param query: Текст запиту користувача.
        :param context: Додатковий контекст (рядок, список об'єктів або словник).
        :param system_prompt: Альтернативний системний промпт для ізольованого виклику без історії.
        :param use_history: Чи використовувати та доповнювати історію діалогу.
        :return: Фінальна текстова відповідь моделі (з фото та посиланнями на оголошення).
        """
        logger.info("[OllamaService.ask | Крок 1] Початок обробки запиту: '%s'", query)
        messages = self._prepare_messages(query=query, context=context, system_prompt=system_prompt, use_history=use_history)
        start_idx = len(messages)

        logger.info("[OllamaService.ask | Крок 2] Первинний виклик self.llm.invoke(messages)...")
        response = self.llm.invoke(messages)
        messages.append(response)

        logger.info("[OllamaService.ask | Крок 3] Перевірка та виконання tool_calls")
        response = self._execute_tool_calls(response, messages)

        final_answer = self._ensure_media_links(str(response.content), messages, start_idx)
        logger.info("[OllamaService.ask | Крок 4] Готово! Повернення відповіді (%d символів)", len(final_answer))
        return final_answer
