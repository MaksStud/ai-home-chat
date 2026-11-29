import logging
from dataclasses import asdict
from functools import lru_cache
from typing import Any

from bson import ObjectId
from langchain_core.documents import Document
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument

from agent.models.home import Home
from core.constants import CHUNK_OVERLAP, CHUNK_SIZE, DB_NAME, EMBEDDING_MODEL, TOP_K, VECTOR_DIMENSIONS
from core.settings import settings

logger: logging.Logger = logging.getLogger(__name__)


class MongoVectorStore:
    """Зберігає оголошення в ``documents``, їхні векторизовані фрагменти в ``document_chunks``
    та історію запусків графа в ``graph_runs``."""

    def __init__(self) -> None:
        """Підключається до MongoDB, готує розбиття тексту та векторне сховище і створює індекси."""
        db = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=3000)[DB_NAME]
        self.documents = db["documents"]
        self.graph_runs = db["graph_runs"]
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.chunks = MongoDBAtlasVectorSearch(
            db["document_chunks"],
            OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=settings.ollama_base_url),
            dimensions=VECTOR_DIMENSIONS,
            auto_create_index=True,
        )

        self.documents.create_index([("url", ASCENDING)], unique=True)
        self.documents.create_index([("city", ASCENDING), ("price", ASCENDING)])
        self.chunks.collection.create_index([("document_id", ASCENDING)])
        self.graph_runs.create_index([("created_at", DESCENDING)])

    def save_homes(self, homes: list[Home]) -> list[str]:
        """Зберігає оголошення, пропускаючи (з логуванням) ті, що не вдалося зберегти.

        :param homes: Оголошення для збереження.
        :returns: ID збережених документів.
        """
        saved: list[str] = []
        for home in homes:
            try:
                saved.append(self.save_home(home))
            except Exception as exc:
                logger.error("Could not save %s: %s", home.url, exc)

        return saved

    def save_home(self, home: Home) -> str:
        """Зберігає оголошення за url (оновлює, якщо є) і замінює його векторизовані фрагменти.

        :param home: Оголошення для збереження.
        :returns: ID збереженого документа.
        """
        full_text = home.to_full_text()
        document = self.documents.find_one_and_update(
            {"url": home.url},
            {"$set": {**asdict(home), "full_text": full_text, "source": "olx"}},
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )

        self.chunks.collection.delete_many({"document_id": document["_id"]})
        texts = self.splitter.split_text(full_text)
        metadatas = [{"document_id": document["_id"], "chunk_index": index} for index in range(len(texts))]
        self.chunks.add_texts(texts, metadatas)

        return str(document["_id"])

    def search(self, query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        """Знаходить фрагменти, найближчі до текстового запиту.

        :param query: Довільний опис бажаної квартири.
        :param top_k: Скільки фрагментів повернути.
        :returns: Поля фрагмента й документа (``chunk_text``, ``document_full_text``, ``url``, ``photo_ulr``,
            ``name``, ``price``, ...) та оцінка схожості ``score``, від найкращого.
        """
        matches = self.chunks.similarity_search_with_score(query, k=top_k)
        ids = [ObjectId(chunk.metadata["document_id"]) for chunk, _ in matches]
        documents = {document["_id"]: document for document in self.documents.find({"_id": {"$in": ids}})}

        return [
            self._to_result(chunk, score, documents.get(ObjectId(chunk.metadata["document_id"]), {}))
            for chunk, score in matches
        ]

    def save_graph_run(self, run: dict[str, Any]) -> str:
        """Зберігає один запуск графа в ``graph_runs``.

        :param run: Запис запуску для збереження.
        :returns: ID збереженого запису.
        """
        return str(self.graph_runs.insert_one(run).inserted_id)

    @staticmethod
    def _to_result(chunk: Document, score: float, document: dict[str, Any]) -> dict[str, Any]:
        return {
            "chunk_id": chunk.metadata["_id"],
            "document_id": chunk.metadata["document_id"],
            "chunk_index": chunk.metadata.get("chunk_index", 0),
            "chunk_text": chunk.page_content,
            "document_full_text": document.get("full_text", ""),
            "url": document.get("url", ""),
            "photo_ulr": document.get("photo_ulr", ""),
            "name": document.get("name", ""),
            "price": document.get("price", 0),
            "score": round(score, 4),
        }


@lru_cache
def get_vector_store() -> MongoVectorStore:
    """Повертає спільне сховище, створюючи його при першому виклику.

    :returns: Єдиний екземпляр :class:`MongoVectorStore`.
    """
    return MongoVectorStore()
