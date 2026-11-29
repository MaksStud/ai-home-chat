from typing import Any

from agent.models.home import Home
from agent.service.scrapers.olx_parser import OlxParser
from agent.service.storage.mongo_vector_service import get_vector_store
from core.constants import DEFAULT_MAX_ITEMS, SOFT_FILTERS, WISH_FILTERS


def search_and_store(
    city: str, price_from: int, price_to: int, filters: dict[str, Any], max_items: int = DEFAULT_MAX_ITEMS,
) -> list[Home]:
    """Парсить оголошення з OLX і зберігає їх у MongoDB.

    Якщо нічого не знайдено, пошук повторюється з меншою кількістю фільтрів: спочатку без текстових
    (район, вулиця, ключові слова), потім ще й без побажань (комісія, власник, тварини, поверхи, кухня).

    :param city: Назва міста українською або англійською.
    :param price_from: Мінімальна ціна, грн.
    :param price_to: Максимальна ціна, грн.
    :param filters: Додаткові фільтри для :meth:`OlxParser.build_search_url`; порожні значення ігноруються.
    :param max_items: Максимальна кількість оголошень для збору.
    :returns: Знайдені оголошення; порожній список, якщо навіть найм'якший пошук нічого не дав.
    """
    filters = {key: value for key, value in filters.items() if value}
    levels = [
        filters,
        {key: value for key, value in filters.items() if key not in SOFT_FILTERS},
        {key: value for key, value in filters.items() if key not in SOFT_FILTERS + WISH_FILTERS},
    ]

    homes: list[Home] = []
    with OlxParser(max_items=max_items) as parser:
        tried: list[dict[str, Any]] = []
        for level in levels:
            if level in tried:
                continue

            tried.append(level)
            homes = parser.search(city, price_from, price_to, level)
            if homes:
                break

    get_vector_store().save_homes(homes)
    return homes
