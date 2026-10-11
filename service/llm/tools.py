from dataclasses import asdict
import json
import logging
from langchain_core.tools import tool

from service.scrapers.abstract_parser import AbstractParser
from service.scrapers.olx_parser import OlxParser

logger = logging.getLogger(__name__)

# Реєстр доступних парсерів (усі наслідують AbstractParser і мають єдиний інтерфейс .get())
PARSERS_REGISTRY: dict[str, type[AbstractParser]] = {
    "olx": OlxParser,
    # У майбутньому достатньо додати новий парсер сюди:
    # "domria": DomRiaParser,
    # "lun": LunParser,
}


@tool
def search_apartments(
    city: str, price_from: int = 0, price_to: int = 100000,
    district: str | None = None, street: str | None = None, search_query: str | None = None,
    rooms: list[int] | None = None, area_from: float | None = None, area_to: float | None = None,
    kitchen_area_from: float | None = None, floor_from: int | None = None, floor_to: int | None = None,
    no_commission: bool = False, only_owner: bool = False, pets_allowed: bool = False,
    sources: list[str] | None = None, max_items: int = 5,
) -> str:
    """
    Шукає оголошення оренди квартир з одного або декількох сайтів за розширеними фільтрами.

    :param city: Місто пошуку українською (наприклад: 'Львів', 'Київ', 'Одеса').
    :param price_from: Мінімальна ціна оренди в грн (UAH).
    :param price_to: Максимальна ціна оренди в грн (UAH).
    :param district: Район або мікрорайон міста (наприклад: 'Франківський', 'Сихів', 'Галицький', 'Печерський').
    :param street: Назва вулиці або проспекту (наприклад: 'Чорновола', 'Наукова', 'Шевченка').
    :param search_query: Додаткові ключові слова або назва ЖК (наприклад: 'Авалон', 'новобудова', 'паркінг').
    :param rooms: Список кількості кімнат (наприклад: [1], [2] або [1, 2]).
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
    """
    logger.info("[search_apartments | Крок 1] Визначення джерел парсингу (передано sources=%s)", sources)
    selected_sources = [s.lower() for s in sources] if sources else list(PARSERS_REGISTRY.keys())
    valid_sources = [s for s in selected_sources if s in PARSERS_REGISTRY]

    if not valid_sources:
        valid_sources = list(PARSERS_REGISTRY.keys())
    logger.info("[search_apartments | Крок 2] Обрано парсери для запуску: %s", valid_sources)

    extra_filters = {
        "district": district, "street": street, "search_query": search_query,
        "rooms": rooms, "area_from": area_from, "area_to": area_to,
        "kitchen_area_from": kitchen_area_from, "floor_from": floor_from, "floor_to": floor_to,
        "no_commission": no_commission, "only_owner": only_owner, "pets_allowed": pets_allowed,
    }
    active_filters = {k: v for k, v in extra_filters.items() if v}

    results: list[dict] = []
    for source_name in valid_sources:
        parser_cls = PARSERS_REGISTRY[source_name]
        logger.info(
            "[search_apartments | Крок 3] Запуск '%s' (%s): м. %s, ціна %d-%d грн, фільтри=%s",
            source_name, parser_cls.__name__, city, price_from, price_to, active_filters,
        )
        with parser_cls(max_pages=1, max_items=max_items, delay=1.0) as parser:
            homes = parser.get(city=city, price_from=price_from, price_to=price_to, **active_filters)
            logger.info("[search_apartments | Крок 4] Парсер '%s' зібрав %d квартир(и)", source_name, len(homes))
            for home in homes:
                item = asdict(home)
                item["source"] = source_name
                results.append(item)

    if not results:
        logger.info("[search_apartments | Крок 5] За заданими фільтрами оголошень не знайдено")
        return f"За запитом (місто={city}, ціна={price_from}-{price_to}, фільтри={active_filters}) оголошень не знайдено."

    logger.info("[search_apartments | Крок 5] Серіалізація %d оголошень у JSON для моделі", len(results))
    return json.dumps(results, ensure_ascii=False, indent=2)


AVAILABLE_TOOLS = [search_apartments]
