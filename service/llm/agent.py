import logging
from typing import Any
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

from service.llm.prompts import REAL_ESTATE_AGENT_SYSTEM_PROMPT
from service.llm.tools import AVAILABLE_TOOLS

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

        base_llm = ChatOllama(model=self.model, base_url=self.base_url, temperature=self.temperature)
        self.llm = base_llm.bind_tools(self.tools) if self.tools else base_llm
        logger.info("[OllamaService.__init__ | Крок 3] Модель ChatOllama успішно створена та прив'язана до тулзів")

    @staticmethod
    def _format_context(context: str | list[Any] | dict[str, Any]) -> str:
        """Перетворює контекст (рядок, список об'єктів Home або словник) у текстовий вигляд."""
        logger.info("[OllamaService._format_context | Крок 1] Форматування вхідного контексту (тип=%s)", type(context).__name__)
        if isinstance(context, str):
            return context
        if isinstance(context, list):
            return "\n\n".join(str(item) for item in context)
        return str(context)

    def _execute_tool_calls(self, response: AIMessage, messages: list[BaseMessage]) -> AIMessage:
        """Виконує всі виклики інструментів (tool_calls) від моделі та повертає фінальну відповідь."""
        tool_calls = getattr(response, "tool_calls", None)
        if not tool_calls:
            logger.info("[OllamaService._execute_tool_calls | Крок 1] Модель не запитувала виклик інструментів")
            return response

        iteration = 1
        while getattr(response, "tool_calls", None):
            logger.info(
                "[OllamaService._execute_tool_calls | Ітерація %d, Крок 1] Отримано %d tool_calls від моделі",
                iteration, len(response.tool_calls),
            )
            for idx, tool_call in enumerate(response.tool_calls, start=1):
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                selected_tool = self.tools_map.get(tool_name)

                if selected_tool:
                    logger.info(
                        "[OllamaService._execute_tool_calls | Ітерація %d, Крок 2.%d] Запуск '%s' з аргументами: %s",
                        iteration, idx, tool_name, tool_args,
                    )
                    tool_output = selected_tool.invoke(tool_args)
                    logger.info(
                        "[OllamaService._execute_tool_calls | Ітерація %d, Крок 3.%d] Інструмент '%s' повернув %d символів даних",
                        iteration, idx, tool_name, len(str(tool_output)),
                    )
                else:
                    logger.warning("[OllamaService._execute_tool_calls] Інструмент '%s' не знайдено!", tool_name)
                    tool_output = f"Помилка: інструмент '{tool_name}' не знайдено."

                messages.append(ToolMessage(content=str(tool_output), tool_call_id=tool_call["id"]))

            logger.info(
                "[OllamaService._execute_tool_calls | Ітерація %d, Крок 4] Відправка результатів тулзів назад у модель...",
                iteration,
            )
            response = self.llm.invoke(messages)
            messages.append(response)
            iteration += 1

        logger.info("[OllamaService._execute_tool_calls | Завершено] Фінальну відповідь після виклику тулзів отримано")
        return response

    def ask(self, query: str, context: str | list[Any] | dict[str, Any] = "", system_prompt: str | None = None) -> str:
        """Відправляє запит до моделі, автоматично викликає інструменти парсингу за потреби та повертає відповідь."""
        logger.info("[OllamaService.ask | Крок 1] Початок обробки запиту: '%s'", query)
        active_system_prompt = system_prompt or self.system_prompt
        formatted_context = self._format_context(context)
        user_content = f"Контекст:\n{formatted_context}\n\nЗапит:\n{query}" if formatted_context else query

        logger.info("[OllamaService.ask | Крок 2] Формування SystemMessage та HumanMessage")
        messages: list[BaseMessage] = [
            SystemMessage(content=active_system_prompt),
            HumanMessage(content=user_content),
        ]

        logger.info("[OllamaService.ask | Крок 3] Первинний виклик self.llm.invoke(messages)...")
        response = self.llm.invoke(messages)
        messages.append(response)

        logger.info("[OllamaService.ask | Крок 4] Перевірка та виконання tool_calls")
        response = self._execute_tool_calls(response, messages)

        logger.info("[OllamaService.ask | Крок 5] Готово! Повернення текстової відповіді (%d символів)", len(str(response.content)))
        return str(response.content)
