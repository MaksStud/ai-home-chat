import logging
from functools import lru_cache

from langchain_core.documents import Document
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymongo import MongoClient

from constants import BIO_DB_NAME, BIO_TOP_K
from constants import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, VECTOR_DIMENSIONS
from constants import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, VECTOR_DIMENSIONS
from settings import bio_settings

logger: logging.Logger = logging.getLogger(__name__)


class BiographyStore:
    """Зберігає повні тексти біографій у ``biographies`` та їхні векторизовані фрагменти у ``biography_chunks``."""

    def __init__(self) -> None:
        """Підключається до MongoDB та готує векторне сховище."""
        db = MongoClient(bio_settings.mongo_uri, serverSelectionTimeoutMS=3000)[BIO_DB_NAME]
        self.biographies = db["biographies"]
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        self.chunks = MongoDBAtlasVectorSearch(
            db["biography_chunks"],
            OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=bio_settings.ollama_base_url),
            dimensions=VECTOR_DIMENSIONS,
            auto_create_index=True,
        )

    def is_empty(self) -> bool:
        """Перевіряє, чи в базі ще немає біографій.

        :returns: ``True``, якщо жодної біографії не збережено.
        """
        return self.biographies.count_documents({}) == 0

    def save_biographies(self, documents: list[Document]) -> None:
        """Зберігає біографії за url (оновлює, якщо є) і замінює їхні векторизовані фрагменти.

        :param documents: Біографії з повним текстом; ім'я та url — у метаданих.
        """
        for document in documents:
            url = document.metadata["url"]
            self.biographies.update_one(
                {"url": url}, {"$set": {**document.metadata, "full_text": document.page_content}}, upsert=True,
            )

            self.chunks.collection.delete_many({"url": url})
            self.chunks.add_documents(self.splitter.split_documents([document]))
            logger.info("Saved biography: %s", document.metadata["name"])

    def search(self, question: str) -> list[Document]:
        """Знаходить фрагменти біографій, найближчі до питання.

        :param question: Питання користувача.
        :returns: Найрелевантніші фрагменти з іменем письменника в метаданих.
        """
        return self.chunks.similarity_search(question, k=BIO_TOP_K)


@lru_cache
def get_biography_store() -> BiographyStore:
    """Повертає спільне сховище, створюючи його при першому виклику.

    :returns: Єдиний екземпляр :class:`BiographyStore`.
    """
    return BiographyStore()
