from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


from constants import BIO_TEMPERATURE, SYSTEM_PROMPT
from settings import bio_settings
from store import BiographyStore


class BiographyChat:
    """RAG-чат: знаходить у базі фрагменти біографій і просить модель Groq відповісти за ними."""

    def __init__(self, store: BiographyStore) -> None:
        """Збирає ланцюжок «шаблон -> модель Groq -> текст».

        :param store: Сховище, з якого беруться фрагменти біографій.
        """
        self.store = store
        llm = ChatOllama(
            model=bio_settings.ollama_model, 
            base_url=bio_settings.ollama_base_url, 
            temperature=BIO_TEMPERATURE, 
            num_ctx=bio_settings.ollama_num_ctx
        )
        self.history = []
        prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", "{question}")])
        self.chain = prompt | llm | StrOutputParser()

    def get_history(self):
        return ' '.join()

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
