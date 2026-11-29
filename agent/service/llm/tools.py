import json
from dataclasses import asdict

from langchain_core.tools import BaseTool, tool

from agent.service.search import search_and_store
from agent.service.storage.mongo_vector_service import get_vector_store
from core.constants import NO_SAVED_HOMES_TEXT, SEARCH_NOT_FOUND_TEXT, TOP_K


@tool
def search_apartments(
    city: str, price_from: int = 0, price_to: int = 100000,
    district: str | None = None, street: str | None = None, search_query: str | None = None,
    rooms: list[int] | None = None, area_from: float | None = None, area_to: float | None = None,
    kitchen_area_from: float | None = None, floor_from: int | None = None, floor_to: int | None = None,
    no_commission: bool = False, only_owner: bool = False, pets_allowed: bool = False,
) -> str:
    """Шукає свіжі оголошення про оренду на OLX і зберігає їх у базу.

    :param city: Місто українською, напр. 'Львів'.
    :param price_from: Мінімальна оренда, грн.
    :param price_to: Максимальна оренда, грн.
    :param district: Район, напр. 'Сихів'.
    :param street: Назва вулиці, напр. 'Чорновола'.
    :param search_query: Назва ЖК або інше ключове слово.
    :param rooms: Бажана кількість кімнат, напр. [1, 2].
    :param area_from: Мінімальна загальна площа, м².
    :param area_to: Максимальна загальна площа, м².
    :param kitchen_area_from: Мінімальна площа кухні, м².
    :param floor_from: Мінімальний поверх; 2 означає «не перший поверх».
    :param floor_to: Максимальний поверх.
    :param no_commission: Тільки оголошення без комісії.
    :param only_owner: Тільки оголошення від власників.
    :param pets_allowed: Тільки оголошення, де можна з тваринами.
    :returns: JSON-список знайдених оголошень або повідомлення, що нічого не знайдено.
    """
    filters = {
        "district": district, "street": street, "search_query": search_query, "rooms": rooms,
        "area_from": area_from, "area_to": area_to, "kitchen_area_from": kitchen_area_from,
        "floor_from": floor_from, "floor_to": floor_to,
        "no_commission": no_commission, "only_owner": only_owner, "pets_allowed": pets_allowed,
    }
    homes = search_and_store(city, price_from, price_to, filters)
    if not homes:
        return SEARCH_NOT_FOUND_TEXT

    return json.dumps([asdict(home) for home in homes], ensure_ascii=False)


@tool
def vector_search_saved_apartments(query_text: str, top_k: int = TOP_K) -> str:
    """Знаходить збережені оголошення, найближчі за змістом до текстового опису.

    :param query_text: Опис бажаної квартири.
    :param top_k: Скільки збігів повернути.
    :returns: JSON-список знайдених фрагментів оголошень або повідомлення, що нічого не знайдено.
    """
    matches = get_vector_store().search(query_text, top_k)
    return json.dumps(matches, ensure_ascii=False) if matches else NO_SAVED_HOMES_TEXT


TOOLS: list[BaseTool] = [search_apartments, vector_search_saved_apartments]
