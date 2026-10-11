import logging
from typing import Any
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

from agent.service.llm.prompts import REAL_ESTATE_AGENT_SYSTEM_PROMPT
from agent.service.llm.tools import AVAILABLE_TOOLS

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


class OllamaService:
    """Сервіс для взаємодії з локальною моделлю Ollama через LangChain з підтримкою інструментів (Tools)."""

    def __init__(
        self, model: str = "qwen2.5:14b", base_url: str = "http://localhost:11434",
        temperature: float = 0.2, system_prompt: str = REAL_ESTATE_AGENT_SYSTEM_PROMPT,
        tools: list[Any] | None = None,
    ) -> None:
        logger.info("[OllamaService.__init__ | Крок 1] Ініціалізація параметрів моделі (%s, url=%s)", model, base_url)
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.system_prompt = system_prompt

        self.tools = tools if tools is not None else AVAILABLE_TOOLS
        self.tools_map = {t.name: t for t in self.tools}
        logger.info("[OllamaService.__init__ | Крок 2] Зареєстровано інструменти: %s", list(self.tools_map.keys()))

        self.llm = self._init_llm()
        self.history: list[BaseMessage] = [SystemMessage(content=self.system_prompt)]

    def _init_llm(self) -> Any:
        """Створює екземпляр ChatOllama та прив'язує до нього інструменти за наявності."""
        logger.info("[OllamaService._init_llm | Крок 1] Створення ChatOllama та прив'язка тулзів")
        base_llm = ChatOllama(model=self.model, base_url=self.base_url, temperature=self.temperature)
        return base_llm.bind_tools(self.tools) if self.tools else base_llm

    def reset_history(self) -> None:
        """Очищує історію діалогу, залишаючи лише системний промпт."""
        logger.info("[OllamaService.reset_history | Крок 1] Скидання історії повідомлень чату")
        self.history = [SystemMessage(content=self.system_prompt)]

    @staticmethod
    def _format_context(context: str | list[Any] | dict[str, Any]) -> str:
        """Перетворює контекст (рядок, список об'єктів Home або словник) у текстовий вигляд."""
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
        """Формує повідомлення користувача та повертає актуальний список повідомлень (з історією або без)."""
        logger.info("[OllamaService._prepare_messages | Крок 1] Підготовка повідомлення та контексту")
        formatted_context = self._format_context(context)
        user_content = f"Контекст:\n{formatted_context}\n\nЗапит:\n{query}" if formatted_context else query
        human_msg = HumanMessage(content=user_content)

        if use_history and system_prompt is None:
            logger.info("[OllamaService._prepare_messages | Крок 2] Додавання HumanMessage до історії діалогу")
            self.history.append(human_msg)
            return self.history

        active_system_prompt = system_prompt or self.system_prompt
        logger.info("[OllamaService._prepare_messages | Крок 2] Створення ізольованого списку повідомлень")
        return [SystemMessage(content=active_system_prompt), human_msg]

    def _invoke_single_tool(self, tool_call: dict[str, Any], iteration: int, idx: int) -> ToolMessage:
        """Виконує один конкретний виклик інструменту та повертає результат у вигляді ToolMessage."""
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
        """Циклічно обробляє всі запити моделі на виклик інструментів до отримання фінальної відповіді."""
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

    def ask(
        self, query: str, context: str | list[Any] | dict[str, Any] = "",
        system_prompt: str | None = None, use_history: bool = True,
    ) -> str:
        """Відправляє запит до моделі, автоматично викликає інструменти парсингу за потреби та повертає відповідь."""
        logger.info("[OllamaService.ask | Крок 1] Початок обробки запиту: '%s'", query)
        messages = self._prepare_messages(query=query, context=context, system_prompt=system_prompt, use_history=use_history)

        logger.info("[OllamaService.ask | Крок 2] Первинний виклик self.llm.invoke(messages)...")
        response = self.llm.invoke(messages)
        messages.append(response)

        logger.info("[OllamaService.ask | Крок 3] Перевірка та виконання tool_calls")
        response = self._execute_tool_calls(response, messages)

        logger.info("[OllamaService.ask | Крок 4] Готово! Повернення відповіді (%d символів)", len(str(response.content)))
        return str(response.content)
