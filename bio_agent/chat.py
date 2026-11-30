from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from bio_agent.constants import BIO_TEMPERATURE, SYSTEM_PROMPT
from bio_agent.settings import bio_settings
from bio_agent.store import BiographyStore


class BiographyChat:
    """RAG-чат: знаходить у базі фрагменти біографій і просить модель Groq відповісти за ними."""

    def __init__(self, store: BiographyStore) -> None:
        """Збирає ланцюжок «шаблон -> модель Groq -> текст».

        :param store: Сховище, з якого беруться фрагменти біографій.
        """
        self.store = store
        llm = ChatGroq(model=bio_settings.groq_model, api_key=bio_settings.groq_api_key, temperature=BIO_TEMPERATURE)
        prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])
        self.chain = prompt | llm | StrOutputParser()

    def answer(self, question: str) -> str:
        """Відповідає на питання за знайденими фрагментами біографій.

        :param question: Питання користувача.
        :returns: Відповідь моделі.
        """
        chunks = self.store.search(question)

        return self.chain.invoke({"context": self._format_context(chunks), "question": question})

    @staticmethod
    def _format_context(chunks: list[Document]) -> str:
        return "\n\n".join(f"[{chunk.metadata['name']}] {chunk.page_content}" for chunk in chunks)
