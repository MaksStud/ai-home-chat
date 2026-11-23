"""Сервіс збереження оголошень і векторного пошуку в MongoDB.

Містить клас :class:`MongoVectorStoreService`, який зберігає повні документи оголошень, розбиває їх текст
на фрагменти через LangChain, обчислює embeddings через Ollama та виконує пошук найближчих фрагментів
(нативний ``$vectorSearch`` або резервний косинусний пошук).
"""

from dataclasses import asdict
import logging
import math
import os
from typing import Any
from bson import ObjectId
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.operations import SearchIndexModel

from agent.models.home import Home

logger = logging.getLogger(__name__)


class MongoVectorStoreService:
    """Сервіс для збереження повних документів та їх векторних фрагментів у MongoDB.

    - Колекція ``documents``: повний текстовий вміст і метадані оголошень (з індексами по url, city, price).
    - Колекція ``document_chunks``: розбиті через LangChain фрагменти тексту з векторами-вкладеннями
      та векторним індексом.
    """

    def __init__(
        self,
        mongo_uri: str | None = None,
        db_name: str = "real_estate_db",
        embedding_model: str = "nomic-embed-text",
        ollama_base_url: str | None = None,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        vector_dimensions: int = 768,
    ) -> None:
        """Підключається до MongoDB, ініціалізує спліттер тексту, модель embeddings та створює індекси.

        :param mongo_uri: URI підключення до MongoDB; за замовчуванням змінна оточення ``MONGO_URI`` або localhost.
        :param db_name: Назва бази даних.
        :param embedding_model: Назва моделі Ollama для обчислення embeddings.
        :param ollama_base_url: Базовий URL Ollama; за замовчуванням ``OLLAMA_BASE_URL`` або ``http://localhost:11434``.
        :param chunk_size: Максимальний розмір текстового фрагмента в символах.
        :param chunk_overlap: Перекриття між сусідніми фрагментами в символах.
        :param vector_dimensions: Розмірність векторів для векторного індексу.
        """
        self.mongo_uri = mongo_uri or os.getenv("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
        self.db_name = db_name
        self.vector_dimensions = vector_dimensions
        active_ollama_url = ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        logger.info("[MongoVectorStoreService.__init__ | Крок 1] Підключення до MongoDB (%s, db=%s)", self.mongo_uri, db_name)
        self.client: MongoClient = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=3000)
        self.db = self.client[self.db_name]
        self.documents_col = self.db["documents"]
        self.chunks_col = self.db["document_chunks"]
        # Історія запусків LangGraph-графа: запит, декомпозиція, RAG-відповіді, оцінки, фінальна відповідь, перевірка
        self.graph_runs_col = self.db["graph_runs"]

        logger.info("[MongoVectorStoreService.__init__ | Крок 2] Ініціалізація RecursiveCharacterTextSplitter та OllamaEmbeddings")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.embeddings = OllamaEmbeddings(model=embedding_model, base_url=active_ollama_url)

        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        """Створює індекси для швидкого отримання по ключу та векторний індекс для пошуку за схожістю.

        За потреби створює колекції ``documents`` і ``document_chunks``. Помилки (наприклад, відсутність підтримки
        search-індексів) лише логуються як попередження.
        """
        try:
            existing_cols = self.db.list_collection_names()
            if "documents" not in existing_cols:
                self.db.create_collection("documents")
            if "document_chunks" not in existing_cols:
                self.db.create_collection("document_chunks")

            logger.info("[MongoVectorStoreService._ensure_indexes | Крок 1] Створення індексів у колекції 'documents'")
            self.documents_col.create_index([("url", ASCENDING)], unique=True, name="idx_unique_url")
            self.documents_col.create_index([("city", ASCENDING), ("price", ASCENDING)], name="idx_city_price")

            logger.info("[MongoVectorStoreService._ensure_indexes | Крок 2] Створення індексів у колекції 'document_chunks'")
            self.chunks_col.create_index([("document_id", ASCENDING)], name="idx_document_id")
            self.graph_runs_col.create_index([("created_at", DESCENDING)], name="idx_created_at")

            existing_search_indexes = [idx.get("name") for idx in self.chunks_col.list_search_indexes()]
            if "vector_index" not in existing_search_indexes:
                search_index_model = SearchIndexModel(
                    definition={
                        "fields": [
                            {
                                "type": "vector",
                                "path": "embedding",
                                "numDimensions": self.vector_dimensions,
                                "similarity": "cosine",
                            }
                        ]
                    },
                    name="vector_index",
                    type="vectorSearch",
                )
                self.chunks_col.create_search_index(model=search_index_model)
                logger.info("[MongoVectorStoreService._ensure_indexes | Крок 3] Створено векторний індекс 'vector_index'")
            else:
                logger.info("[MongoVectorStoreService._ensure_indexes | Крок 3] Векторний індекс 'vector_index' вже існує")
        except Exception as exc:
            logger.warning("[MongoVectorStoreService._ensure_indexes] Попередження під час створення індексів: %s", exc)

    def split_text_into_chunks(self, full_text: str) -> list[str]:
        """Розбиває повний текст документа на фрагменти за допомогою LangChain RecursiveCharacterTextSplitter.

        :param full_text: Повний текст документа.
        :return: Список текстових фрагментів.
        """
        chunks = self.text_splitter.split_text(full_text)
        logger.info("[MongoVectorStoreService.split_text_into_chunks | Крок 1] Розбито документ на %d фрагмент(ів)", len(chunks))
        return chunks

    def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Генерує вектори-вкладення (embeddings) для списку текстових фрагментів через модель Ollama.

        :param texts: Список текстових фрагментів.
        :return: Список векторів у тому ж порядку, що й вхідні фрагменти.
        """
        logger.info("[MongoVectorStoreService.generate_embeddings | Крок 1] Генерація векторів для %d фрагмент(ів)", len(texts))
        return self.embeddings.embed_documents(texts)

    def generate_query_embedding(self, query_text: str) -> list[float]:
        """Генерує вектор-вкладення для пошукового запиту.

        :param query_text: Текст пошукового запиту.
        :return: Вектор-вкладення запиту.
        """
        logger.info("[MongoVectorStoreService.generate_query_embedding | Крок 1] Генерація вектора для запиту: '%s'", query_text)
        return self.embeddings.embed_query(query_text)

    def save_home_document(self, home: Home, source: str = "olx") -> str:
        """Зберігає повний документ квартири в MongoDB разом із векторизованими фрагментами.

        Документ записується в колекцію ``documents`` (якщо документ з таким url вже існує — оновлюється,
        а його старі фрагменти видаляються), текст розбивається на фрагменти, для кожного обчислюється
        вектор-вкладення, і фрагменти зберігаються в колекцію ``document_chunks``.

        :param home: Об'єкт оголошення для збереження.
        :param source: Назва джерела оголошення (наприклад, ``olx``).
        :return: Строковий ID збереженого документа.
        """
        full_text = home.to_full_text()
        doc_data = asdict(home)
        doc_data["source"] = source
        doc_data["full_text"] = full_text

        logger.info("[MongoVectorStoreService.save_home_document | Крок 1] Збереження повного документа в 'documents': %s", home.url)
        existing = self.documents_col.find_one({"url": home.url})
        if existing:
            doc_id: ObjectId = existing["_id"]
            self.documents_col.update_one({"_id": doc_id}, {"$set": doc_data})
            self.chunks_col.delete_many({"document_id": doc_id})
        else:
            insert_res = self.documents_col.insert_one(doc_data)
            doc_id = insert_res.inserted_id

        chunks = self.split_text_into_chunks(full_text)
        if not chunks:
            return str(doc_id)

        vectors = self.generate_embeddings(chunks)
        chunk_docs = [
            {
                "document_id": doc_id,
                "chunk_index": idx,
                "text": chunk_text,
                "embedding": vector,
            }
            for idx, (chunk_text, vector) in enumerate(zip(chunks, vectors))
        ]

        logger.info(
            "[MongoVectorStoreService.save_home_document | Крок 2] Збереження %d фрагментів з векторами у 'document_chunks'",
            len(chunk_docs),
        )
        self.chunks_col.insert_many(chunk_docs)
        return str(doc_id)

    def save_homes_batch(self, homes: list[Home], source: str = "olx") -> list[str]:
        """Зберігає список об'єктів Home у MongoDB разом із фрагментами та векторами.

        Помилки збереження окремих оголошень логуються й не переривають обробку решти.

        :param homes: Список оголошень для збереження.
        :param source: Назва джерела оголошень (наприклад, ``olx``).
        :return: Список строкових ID успішно збережених документів.
        """
        saved_ids: list[str] = []
        for home in homes:
            try:
                doc_id = self.save_home_document(home, source=source)
                saved_ids.append(doc_id)
            except Exception as exc:
                logger.error("[MongoVectorStoreService.save_homes_batch | Помилка] Не вдалося зберегти %s: %s", home.url, exc)
        return saved_ids

    @staticmethod
    def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        """Обчислює косинусну схожість між двома векторами.

        :param vec_a: Перший вектор.
        :param vec_b: Другий вектор.
        :return: Косинусна схожість; ``0.0``, якщо норма одного з векторів дорівнює нулю.
        """
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search_nearest_vectors(self, query_vector: list[float], top_k: int = 5) -> list[dict[str, Any]]:
        """Виконує пошук top_k найближчих векторів у MongoDB за заданим вектором.

        Спочатку пробує нативний ``$vectorSearch`` за індексом ``vector_index``; якщо він недоступний або нічого
        не повернув — рахує косинусну схожість по всіх фрагментах колекції ``document_chunks``.
        Потім підтягує повні документи для знайдених фрагментів.

        :param query_vector: Вектор-вкладення запиту.
        :param top_k: Кількість найближчих фрагментів для повернення.
        :return: Список словників з ID і текстом фрагмента, ID і повним текстом документа, url, photo_ulr,
            назвою, ціною та оцінкою схожості (``score``).
        """
        logger.info("[MongoVectorStoreService.search_nearest_vectors | Крок 1] Пошук %d найближчих векторів", top_k)
        matched_chunks: list[dict[str, Any]] = []

        # 1. Спроба виконати нативний $vectorSearch (якщо індекс vector_index активний)
        try:
            pipeline = [
                {
                    "$vectorSearch": {
                        "index": "vector_index",
                        "path": "embedding",
                        "queryVector": query_vector,
                        "numCandidates": max(top_k * 10, 50),
                        "limit": top_k,
                    }
                },
                {
                    "$project": {
                        "_id": 1,
                        "document_id": 1,
                        "chunk_index": 1,
                        "text": 1,
                        "score": {"$meta": "vectorSearchScore"},
                    }
                },
            ]
            matched_chunks = list(self.chunks_col.aggregate(pipeline))
            logger.info(
                "[MongoVectorStoreService.search_nearest_vectors | Крок 2] $vectorSearch повернув %d результатів",
                len(matched_chunks),
            )
        except Exception:
            matched_chunks = []

        # 2. Якщо $vectorSearch недоступний (наприклад, звичайний локальний MongoDB Community), рахуємо cosine similarity
        if not matched_chunks:
            logger.info("[MongoVectorStoreService.search_nearest_vectors | Крок 2] Косинусний пошук по колекції 'document_chunks'")
            all_chunks = list(self.chunks_col.find({}, {"_id": 1, "document_id": 1, "chunk_index": 1, "text": 1, "embedding": 1}))
            scored: list[dict[str, Any]] = []
            for ch in all_chunks:
                emb = ch.get("embedding")
                if not emb:
                    continue
                score = self._cosine_similarity(query_vector, emb)
                scored.append({
                    "_id": ch["_id"],
                    "document_id": ch["document_id"],
                    "chunk_index": ch.get("chunk_index", 0),
                    "text": ch.get("text", ""),
                    "score": score,
                })
            scored.sort(key=lambda item: item["score"], reverse=True)
            matched_chunks = scored[:top_k]

        # 3. Підтягуємо повні документи за їхніми document_id
        doc_ids = list({ch["document_id"] for ch in matched_chunks if ch.get("document_id")})
        full_docs_map: dict[ObjectId, dict[str, Any]] = {}
        if doc_ids:
            for doc in self.documents_col.find({"_id": {"$in": doc_ids}}):
                full_docs_map[doc["_id"]] = doc

        results: list[dict[str, Any]] = []
        for ch in matched_chunks:
            doc_obj_id = ch["document_id"]
            full_doc = full_docs_map.get(doc_obj_id, {})
            results.append({
                "chunk_id": str(ch["_id"]),
                "document_id": str(doc_obj_id),
                "chunk_index": ch.get("chunk_index", 0),
                "chunk_text": ch.get("text", ""),
                "document_full_text": full_doc.get("full_text", ""),
                "url": full_doc.get("url", ""),
                "photo_ulr": full_doc.get("photo_ulr", ""),
                "name": full_doc.get("name", ""),
                "price": full_doc.get("price", 0),
                "score": round(float(ch.get("score", 0.0)), 4),
            })

        logger.info("[MongoVectorStoreService.search_nearest_vectors | Крок 3] Знайдено %d релевантних фрагментів", len(results))
        return results

    def save_graph_run(self, run: dict[str, Any]) -> str:
        """Зберігає один запуск LangGraph-графа у колекцію ``graph_runs``.

        Документ містить запит користувача, підзапити після декомпозиції, відповіді паралельних RAG-ланцюжків
        (з ID знайдених документів і фрагментів), історію оцінок, фінальну відповідь і результат перевірки на галюцинації.

        :param run: Словник з даними запуску графа (див. ``backend.router.graph_ask``).
        :return: Строковий ID збереженого документа в ``graph_runs``.
        """
        logger.info("[MongoVectorStoreService.save_graph_run | Крок 1] Збереження запуску графа у 'graph_runs'")
        return str(self.graph_runs_col.insert_one(dict(run)).inserted_id)

    def search_by_text(self, query_text: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Генерує вектор для текстового запиту та повертає top_k найближчих фрагментів і документів з MongoDB.

        :param query_text: Текст пошукового запиту.
        :param top_k: Кількість найближчих фрагментів для повернення.
        :return: Результати у форматі :meth:`search_nearest_vectors`.
        """
        query_vector = self.generate_query_embedding(query_text)
        return self.search_nearest_vectors(query_vector=query_vector, top_k=top_k)
