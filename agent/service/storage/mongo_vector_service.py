import logging
from dataclasses import asdict
from functools import lru_cache
from typing import Any

from bson import ObjectId
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument
from pymongo.operations import SearchIndexModel

from agent.models.home import Home
from core.constants import CHUNK_OVERLAP, CHUNK_SIZE, DB_NAME, EMBEDDING_MODEL, TOP_K, VECTOR_DIMENSIONS
from core.settings import settings

logger: logging.Logger = logging.getLogger(__name__)


class MongoVectorStore:
    """Зберігає оголошення в ``documents``, їхні векторизовані фрагменти в ``document_chunks``
    та історію запусків графа в ``graph_runs``."""

    def __init__(self) -> None:
        """Підключається до MongoDB, готує розбиття тексту та embeddings і створює індекси."""
        db = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=3000)[DB_NAME]
        self.documents = db["documents"]
        self.chunks = db["document_chunks"]
        self.graph_runs = db["graph_runs"]
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=settings.ollama_base_url)
        self._ensure_indexes()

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

        self.chunks.delete_many({"document_id": document["_id"]})
        texts = self.splitter.split_text(full_text)
        if texts:
            vectors = self.embeddings.embed_documents(texts)
            self.chunks.insert_many([
                {"document_id": document["_id"], "chunk_index": index, "text": text, "embedding": vector}
                for index, (text, vector) in enumerate(zip(texts, vectors))
            ])

        return str(document["_id"])

    def search(self, query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        """Знаходить фрагменти, найближчі до текстового запиту.

        :param query: Довільний опис бажаної квартири.
        :param top_k: Скільки фрагментів повернути.
        :returns: Поля фрагмента й документа (``chunk_text``, ``document_full_text``, ``url``, ``photo_ulr``,
            ``name``, ``price``, ...) та оцінка схожості ``score``, від найкращого.
        """
        pipeline = [
            {"$vectorSearch": {
                "index": "vector_index",
                "path": "embedding",
                "queryVector": self.embeddings.embed_query(query),
                "numCandidates": max(top_k * 10, 50),
                "limit": top_k,
            }},
            {"$project": {"document_id": 1, "chunk_index": 1, "text": 1, "score": {"$meta": "vectorSearchScore"}}},
        ]
        chunks = list(self.chunks.aggregate(pipeline))
        documents = self._documents_by_id([chunk["document_id"] for chunk in chunks])

        return [self._to_result(chunk, documents.get(chunk["document_id"], {})) for chunk in chunks]

    def save_graph_run(self, run: dict[str, Any]) -> str:
        """Зберігає один запуск графа в ``graph_runs``.

        :param run: Запис запуску для збереження.
        :returns: ID збереженого запису.
        """
        return str(self.graph_runs.insert_one(run).inserted_id)

    def _documents_by_id(self, ids: list[ObjectId]) -> dict[ObjectId, dict[str, Any]]:
        return {document["_id"]: document for document in self.documents.find({"_id": {"$in": ids}})}

    @staticmethod
    def _to_result(chunk: dict[str, Any], document: dict[str, Any]) -> dict[str, Any]:
        return {
            "chunk_id": str(chunk["_id"]),
            "document_id": str(chunk["document_id"]),
            "chunk_index": chunk.get("chunk_index", 0),
            "chunk_text": chunk.get("text", ""),
            "document_full_text": document.get("full_text", ""),
            "url": document.get("url", ""),
            "photo_ulr": document.get("photo_ulr", ""),
            "name": document.get("name", ""),
            "price": document.get("price", 0),
            "score": round(float(chunk.get("score", 0.0)), 4),
        }

    def _ensure_indexes(self) -> None:
        try:
            self.documents.create_index([("url", ASCENDING)], unique=True)
            self.documents.create_index([("city", ASCENDING), ("price", ASCENDING)])
            self.chunks.create_index([("document_id", ASCENDING)])
            self.graph_runs.create_index([("created_at", DESCENDING)])

            if "vector_index" not in [index["name"] for index in self.chunks.list_search_indexes()]:
                self.chunks.create_search_index(SearchIndexModel(
                    name="vector_index",
                    type="vectorSearch",
                    definition={"fields": [{
                        "type": "vector", "path": "embedding", "numDimensions": VECTOR_DIMENSIONS, "similarity": "cosine",
                    }]},
                ))
        except Exception as exc:
            logger.warning("Could not create indexes: %s", exc)


@lru_cache
def get_vector_store() -> MongoVectorStore:
    """Повертає спільне сховище, створюючи його при першому виклику.

    :returns: Єдиний екземпляр :class:`MongoVectorStore`.
    """
    return MongoVectorStore()
