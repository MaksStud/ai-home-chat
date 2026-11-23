"""Інструменти (LangChain Tools) AI-агента для пошуку квартир.

Містить реєстр парсерів сайтів оголошень, ліниву ініціалізацію векторного сховища MongoDB,
інструмент ``search_apartments`` (парсинг оголошень зі збереженням у MongoDB) та
інструмент ``vector_search_saved_apartments`` (семантичний пошук серед збережених оголошень).
"""
from dataclasses import asdict
import json
import logging
from typing import Any
from langchain_core.tools import tool

from agent.models.home import Home
from agent.service.scrapers.abstract_parser import AbstractParser
from agent.service.scrapers.olx_parser import OlxParser
from agent.service.storage.mongo_vector_service import MongoVectorStoreService

logger = logging.getLogger(__name__)

# Реєстр доступних парсерів (усі наслідують AbstractParser і мають єдиний інтерфейс .get())
PARSERS_REGISTRY: dict[str, type[AbstractParser]] = {
    "olx": OlxParser,
    # У майбутньому достатньо додати новий парсер сюди:
    # "domria": DomRiaParser,
    # "lun": LunParser,
}

_vector_store: MongoVectorStoreService | None = None


def get_vector_store() -> MongoVectorStoreService:
    """Лінива ініціалізація сервісу MongoDB + Vector Store.

    :return: Єдиний (singleton) екземпляр сервісу векторного сховища MongoDB.
    """
    global _vector_store
    if _vector_store is None:
        _vector_store = MongoVectorStoreService()
    return _vector_store


def _serialize_home_for_llm(home: Home, source_name: str, doc_id: str | None = None) -> dict[str, Any]:
    """Готує словник квартири з готовими Markdown-полями фото та посилання для 100% відображення моделлю.

    :param home: Об'єкт квартири, отриманий з парсера.
    :param source_name: Назва джерела (сайту), з якого отримано оголошення.
    :param doc_id: ID документа в MongoDB; якщо передано — додається як поле ``document_id``.
    :return: Словник полів квартири без ``raw_file_path`` з полями ``source``, ``markdown_photo`` та ``markdown_link``.
    """
    item = asdict(home)
    item.pop("raw_file_path", None)
    item["source"] = source_name
    if doc_id:
        item["document_id"] = doc_id
    item["markdown_photo"] = f"![Фото квартири]({home.photo_ulr})" if home.photo_ulr else ""
    item["markdown_link"] = f"[Переглянути оголошення на OLX]({home.url})" if home.url else ""
    return item


@tool
def search_apartments(
    city: str, price_from: int = 0, price_to: int = 100000,
    district: str | list[str] | None = None, street: str | list[str] | None = None,
    search_query: str | list[str] | None = None, rooms: list[int] | int | None = None,
    area_from: float | None = None, area_to: float | None = None,
    kitchen_area_from: float | None = None, floor_from: int | None = None, floor_to: int | None = None,
    no_commission: bool = False, only_owner: bool = False, pets_allowed: bool = False,
    sources: list[str] | str | None = None, max_items: int = 5,
) -> str:
    """Шукає оголошення оренди квартир з одного або декількох сайтів за розширеними фільтрами.

    Зберігає оригінали на диск, а повні тексти та векторні фрагменти — у MongoDB.

    :param city: Місто пошуку українською (наприклад: 'Львів', 'Київ', 'Одеса').
    :param price_from: Мінімальна ціна оренди в грн (UAH).
    :param price_to: Максимальна ціна оренди в грн (UAH).
    :param district: Район або список районів міста (наприклад: 'Франківський' або ['Сихів', 'Франківський']).
    :param street: Назва вулиці або список вулиць (наприклад: 'Чорновола', 'Наукова').
    :param search_query: Додаткові ключові слова або назва ЖК (наприклад: 'Авалон', 'новобудова').
    :param rooms: Кількість кімнат — число або список (наприклад: 1, 2 або [1, 2]).
    :param area_from: Мінімальна загальна площа квартири в м².
    :param area_to: Максимальна загальна площа квартири в м².
    :param kitchen_area_from: Мінімальна площа кухні в м².
    :param floor_from: Мінімальний поверх (наприклад: 2, якщо просять 'не перший поверх').
    :param floor_to: Максимальний поверх.
    :param no_commission: True, якщо користувач шукає тільки 'без комісії'.
    :param only_owner: True, якщо користувач шукає тільки 'від власника'.
    :param pets_allowed: True, якщо користувач планує проживати з домашніми тваринами (котик/песик).
    :param sources: Список сайтів для парсингу (доступні: ['olx']). Якщо None — бере з усіх доступних.
    :param max_items: Максимальна кількість квартир з кожного сайту (за замовчуванням 5).
    :return: JSON-список знайдених квартир з інструкцією щодо виводу фото та посилань
        або повідомлення, що нічого не знайдено.
    """
    logger.info("[search_apartments | Крок 1] Визначення джерел парсингу (передано sources=%s)", sources)
    if isinstance(sources, str):
        sources = [sources]
    selected_sources = [s.lower() for s in sources] if sources else list(PARSERS_REGISTRY.keys())
    valid_sources = [s for s in selected_sources if s in PARSERS_REGISTRY] or list(PARSERS_REGISTRY.keys())
    logger.info("[search_apartments | Крок 2] Обрано парсери для запуску: %s", valid_sources)

    districts_to_search: list[str | None] = (
        [d for d in district if d] if isinstance(district, list) and district else [district]  # type: ignore[list-item]
    )

    base_filters = {
        "street": street[0] if isinstance(street, list) and street else street,
        "search_query": search_query[0] if isinstance(search_query, list) and search_query else search_query,
        "rooms": rooms, "area_from": area_from, "area_to": area_to,
        "kitchen_area_from": kitchen_area_from, "floor_from": floor_from, "floor_to": floor_to,
        "no_commission": no_commission, "only_owner": only_owner, "pets_allowed": pets_allowed,
    }

    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    vector_store = get_vector_store()

    for source_name in valid_sources:
        parser_cls = PARSERS_REGISTRY[source_name]
        with parser_cls(max_pages=1, max_items=max_items, delay=1.0) as parser:
            for single_district in districts_to_search:
                active_filters = {k: v for k, v in base_filters.items() if v}
                if single_district:
                    active_filters["district"] = single_district

                logger.info(
                    "[search_apartments | Крок 3] Запуск '%s' (%s): м. %s, ціна %d-%d грн, фільтри=%s",
                    source_name, parser_cls.__name__, city, price_from, price_to, active_filters,
                )
                homes = parser.get(city=city, price_from=price_from, price_to=price_to, **active_filters)
                logger.info("[search_apartments | Крок 4] Парсер '%s' зібрав %d квартир(и)", source_name, len(homes))
                for home in homes:
                    if home.url not in seen_urls:
                        seen_urls.add(home.url)
                        doc_id = None
                        try:
                            doc_id = vector_store.save_home_document(home, source=source_name)
                        except Exception as db_exc:
                            logger.warning("[search_apartments | MongoDB] Пропущено запис у БД: %s", db_exc)
                        results.append(_serialize_home_for_llm(home, source_name, doc_id))

            # Поступове послаблення: 1) без району/вулиці/ключових слів; 2) ще й без побажань
            # (комісія, власник, тварини, поверх) — лишаються місто, ціна, кімнати та площа.
            soft_keys = ("street", "search_query")
            wish_keys = ("no_commission", "only_owner", "pets_allowed", "floor_from", "floor_to", "kitchen_area_from")
            fallback_levels = [
                {k: v for k, v in base_filters.items() if v and k not in soft_keys},
                {k: v for k, v in base_filters.items() if v and k not in soft_keys + wish_keys},
            ]
            for level, fallback_filters in enumerate(fallback_levels, start=1):
                if results:
                    break
                if level > 1 and fallback_filters == fallback_levels[level - 2]:
                    continue
                logger.info(
                    "[search_apartments | Крок 4.%d] 0 результатів — ширший пошук по м. %s: %s",
                    level, city, fallback_filters,
                )
                homes = parser.get(city=city, price_from=price_from, price_to=price_to, **fallback_filters)
                for home in homes:
                    if home.url not in seen_urls:
                        seen_urls.add(home.url)
                        doc_id = None
                        try:
                            doc_id = vector_store.save_home_document(home, source=source_name)
                        except Exception as db_exc:
                            logger.warning("[search_apartments | MongoDB] Пропущено запис у БД: %s", db_exc)
                        results.append(_serialize_home_for_llm(home, source_name, doc_id))

    if not results:
        logger.info("[search_apartments | Крок 5] За заданими фільтрами оголошень не знайдено")
        return f"За запитом (місто={city}, ціна={price_from}-{price_to}) оголошень не знайдено."

    logger.info("[search_apartments | Крок 5] Серіалізація %d оголошень у JSON для моделі", len(results))
    json_data = json.dumps(results, ensure_ascii=False, indent=2)
    reminder = (
        "\n\nВАЖЛИВА ІНСТРУКЦІЯ ДЛЯ ВІДПОВІДІ:\n"
        "Для КОЖНОЇ квартири, яку ти описуєш у відповіді, ОБОВ'ЯЗКОВО скопіюй і встав без змін:\n"
        "1) Поле `markdown_photo` — на початку опису квартири: ![Фото квартири](...)\n"
        "2) Поле `markdown_link` — в кінці опису квартири: [Переглянути оголошення на OLX](...)"
    )
    return json_data + reminder


@tool
def vector_search_saved_apartments(query_text: str, top_k: int = 5) -> str:
    """Виконує векторний пошук N (top_k) найближчих фрагментів оголошень у MongoDB за семантичною схожістю.

    Пошук ведеться у базі даних MongoDB. Повертає текстові вмісти та ID повних документів і фрагментів.

    :param query_text: Текстовий опис бажаної квартири для векторного пошуку в MongoDB.
    :param top_k: Кількість найближчих фрагментів (N), які потрібно повернути.
    :return: JSON-список знайдених фрагментів з інструкцією щодо виводу фото та посилань
        або повідомлення, що нічого не знайдено.
    """
    logger.info("[vector_search_saved_apartments | Крок 1] Векторний пошук у MongoDB (query='%s', top_k=%d)", query_text, top_k)
    vector_store = get_vector_store()
    matches = vector_store.search_by_text(query_text=query_text, top_k=top_k)
    if not matches:
        return "У базі даних MongoDB ще немає збережених фрагментів або нічого не знайдено."
    for match in matches:
        if match.get("photo_ulr"):
            match["markdown_photo"] = f"![Фото квартири]({match['photo_ulr']})"
        if match.get("url"):
            match["markdown_link"] = f"[Переглянути оголошення на OLX]({match['url']})"
    json_data = json.dumps(matches, ensure_ascii=False, indent=2)
    reminder = (
        "\n\nВАЖЛИВА ІНСТРУКЦІЯ ДЛЯ ВІДПОВІДІ:\n"
        "Для КОЖНОЇ квартири ОБОВ'ЯЗКОВО виведи поле `markdown_photo` (![Фото квартири](...)) "
        "та поле `markdown_link` ([Переглянути оголошення на OLX](...)) без змін!"
    )
    return json_data + reminder


AVAILABLE_TOOLS = [search_apartments, vector_search_saved_apartments]
