from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallRequest, ToolErrorMiddleware
from langchain_core.messages import BaseMessage, HumanMessage

from agent.service.llm.factory import make_generator_llm
from agent.service.llm.tools import TOOLS
from core.constants import CHAT_AGENT_PROMPT, TOOL_ERROR_TEXT


def _describe_error(exc: Exception, request: ToolCallRequest) -> str:
    return f"{TOOL_ERROR_TEXT} '{request.tool_call['name']}': {exc}"


class ChatAgent:
    """Чат із моделлю, яка може викликати інструменти пошуку; зберігає історію діалогу."""

    def __init__(self) -> None:
        """Створює агента з інструментами пошуку й порожньою історією."""
        self.agent = create_agent(
            make_generator_llm(), TOOLS, system_prompt=CHAT_AGENT_PROMPT,
            middleware=[ToolErrorMiddleware(_describe_error)],
        )
        self.history: list[BaseMessage] = []

    def ask(self, query: str) -> str:
        """Відповідає на повідомлення користувача, виконуючи запитані моделлю інструменти до фінальної відповіді.

        :param query: Повідомлення користувача.
        :returns: Фінальна відповідь моделі в Markdown.
        """
        self.history = self.agent.invoke({"messages": [*self.history, HumanMessage(query)]})["messages"]
        return self.history[-1].text

    def reset(self) -> None:
        """Забуває діалог."""
        self.history = []
