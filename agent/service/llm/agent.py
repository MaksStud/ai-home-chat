from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

from agent.service.llm.factory import make_generator_llm
from agent.service.llm.tools import TOOLS
from core.constants import CHAT_AGENT_PROMPT, TOOL_ERROR_TEXT


class ChatAgent:
    """Чат із моделлю, яка може викликати інструменти пошуку; зберігає історію діалогу."""

    def __init__(self) -> None:
        """Прив'язує інструменти пошуку до моделі й починає діалог лише із системного промпту."""
        self.llm = make_generator_llm().bind_tools(TOOLS)
        self.tools = {tool.name: tool for tool in TOOLS}
        self.history: list[BaseMessage] = [SystemMessage(CHAT_AGENT_PROMPT)]

    def ask(self, query: str) -> str:
        """Відповідає на повідомлення користувача, виконуючи запитані моделлю інструменти до фінальної відповіді.

        :param query: Повідомлення користувача.
        :returns: Фінальна відповідь моделі в Markdown.
        """
        self.history.append(HumanMessage(query))
        response = self.llm.invoke(self.history)
        self.history.append(response)

        while response.tool_calls:
            self.history.extend(self._run_tool(call) for call in response.tool_calls)
            response = self.llm.invoke(self.history)
            self.history.append(response)

        return response.text

    def reset(self) -> None:
        """Забуває діалог, залишаючи лише системний промпт."""
        self.history = [SystemMessage(CHAT_AGENT_PROMPT)]

    def _run_tool(self, call: dict[str, Any]) -> ToolMessage:
        try:
            return self.tools[call["name"]].invoke(call)
        except Exception as exc:
            return ToolMessage(f"{TOOL_ERROR_TEXT} '{call['name']}': {exc}", tool_call_id=call["id"])
