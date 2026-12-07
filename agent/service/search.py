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
    levels = _build_filter_levels(filters)
    homes = _search_relaxing_filters(city, price_from, price_to, levels, max_items)

    get_vector_store().save_homes(homes)
    return homes


def _build_filter_levels(filters: dict[str, Any]) -> list[dict[str, Any]]:
    """Готує набори фільтрів від найсуворішого до найм'якшого, без повторів.

    :param filters: Фільтри з запиту; порожні значення відкидаються.
    :returns: Усі фільтри, потім без текстових, потім ще й без побажань.
    """
    all_filters = {key: value for key, value in filters.items() if value}
    without_text = _drop_keys(all_filters, SOFT_FILTERS)
    without_wishes = _drop_keys(without_text, WISH_FILTERS)
    candidates = [all_filters, without_text, without_wishes]

    levels: list[dict[str, Any]] = []
    for level in candidates:
        if level not in levels:
            levels.append(level)

    return levels


def _drop_keys(filters: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """Прибирає з фільтрів вказані ключі.

    :param filters: Фільтри, з яких прибрати ключі.
    :param keys: Назви фільтрів, які треба прибрати.
    :returns: Нові фільтри без цих ключів.
    """
    return {key: value for key, value in filters.items() if key not in keys}


def _search_relaxing_filters(
    city: str, price_from: int, price_to: int, levels: list[dict[str, Any]], max_items: int,
) -> list[Home]:
    """Шукає на OLX з кожним набором фільтрів по черзі, доки щось не знайдеться.

    :param city: Назва міста українською або англійською.
    :param price_from: Мінімальна ціна, грн.
    :param price_to: Максимальна ціна, грн.
    :param levels: Набори фільтрів від найсуворішого до найм'якшого.
    :param max_items: Максимальна кількість оголошень для збору.
    :returns: Оголошення з першого набору, що дав результат; порожній список, якщо жоден не дав.
    """
    with OlxParser(max_items=max_items) as parser:
        for level in levels:
            homes = parser.search(city, price_from, price_to, level)
            if homes:
                return homes

    return []
