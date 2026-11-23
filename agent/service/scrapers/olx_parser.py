"""Парсер оголошень довгострокової оренди квартир з OLX.ua.

Містить клас :class:`OlxParser` — реалізацію :class:`AbstractParser`, що формує пошукові URL OLX з фільтрами,
витягує посилання на оголошення зі сторінки пошуку та парсить сторінку оголошення в об'єкт :class:`Home`.
"""

import json
import logging
import re
from typing import Any
from urllib.parse import quote, urlencode, urljoin
from bs4 import BeautifulSoup

from agent.models.home import Home
from agent.service.scrapers.abstract_parser import AbstractParser

logger = logging.getLogger(__name__)


class OlxParser(AbstractParser):
    """Парсер оголошень довгострокової оренди квартир з OLX.ua.

    :cvar base_url: Базовий URL сайту OLX.
    :cvar CITY_SLUGS: Відповідність назв міст (укр./англ., у нижньому регістрі) до slug міста в URL OLX.
    :cvar ROOMS_MAP: Відповідність кількості кімнат (1..5) до значення фільтра ``number_of_rooms_string`` OLX.
    """

    base_url: str = "https://www.olx.ua"

    CITY_SLUGS: dict[str, str] = {
        "львів": "lvov",
        "lviv": "lvov",
        "lvov": "lvov",
        "київ": "kiev",
        "kyiv": "kiev",
        "kiev": "kiev",
        "одеса": "odessa",
        "odesa": "odessa",
        "odessa": "odessa",
        "харків": "kharkov",
        "kharkiv": "kharkov",
        "дніпро": "dnepr",
        "dnipro": "dnepr",
        "вінниця": "vinnitsa",
        "івано-франківськ": "ivano-frankovsk",
        "тернопіль": "ternopol",
        "ужгород": "uzhgorod",
        "луцьк": "lutsk",
        "рівне": "rovno",
        "чернівці": "chernovtsy",
        "хмельницький": "khmelnitskiy",
        "полтава": "poltava",
        "житомир": "zhitomir",
        "черкаси": "cherkassy",
    }

    ROOMS_MAP: dict[int, str] = {
        1: "odnokomnatnye",
        2: "dvuhkomnatnye",
        3: "trehkomnatnye",
        4: "chetyrehkomnatnye",
        5: "pyatikomnatnye",
    }

    def __init__(
        self, category_path: str = "/d/uk/nedvizhimost/kvartiry/dolgosrochnaya-arenda-kvartir",
        currency: str = "UAH", **kwargs: Any,
    ) -> None:
        """Ініціалізує парсер OLX із заданою категорією та валютою пошуку.

        :param category_path: Шлях категорії OLX (без кінцевого ``/``), за замовчуванням — довгострокова оренда квартир.
        :param currency: Валюта, в якій OLX фільтрує та показує ціни (наприклад, ``UAH``).
        :param kwargs: Параметри, що передаються в конструктор :class:`AbstractParser`.
        """
        super().__init__(**kwargs)
        self.category_path = category_path.rstrip("/")
        self.currency = currency

    def _resolve_city_slug(self, city: str) -> str:
        """Перетворює назву міста на slug, який використовується в URL OLX.

        :param city: Назва міста українською або англійською.
        :return: Slug міста з ``CITY_SLUGS`` або нормалізована (lower/strip) назва, якщо відповідності немає.
        """
        clean_city = city.strip().lower()
        return self.CITY_SLUGS.get(clean_city, clean_city)

    def _build_search_url(self, city: str, price_from: int, price_to: int, page: int = 1, **filters: Any) -> str:
        """Формує URL сторінки пошуку OLX з ціною, фільтрами та текстовим запитом.

        Підтримувані фільтри: ``rooms`` (число або список 1..5), ``area_from``, ``area_to``, ``kitchen_area_from``,
        ``floor_from``, ``floor_to``, ``total_floors_from``, ``total_floors_to``, ``no_commission``, ``only_owner``,
        ``pets_allowed``, а також ``district``, ``street``, ``search_query`` — вони об'єднуються в сегмент ``/q-.../``.

        :param city: Назва міста.
        :param price_from: Мінімальна ціна; ігнорується, якщо не більше 0.
        :param price_to: Максимальна ціна; ігнорується, якщо не більше 0.
        :param page: Номер сторінки результатів (параметр ``page`` додається лише для сторінок після першої).
        :param filters: Додаткові фільтри пошуку (див. перелік вище).
        :return: Повний URL сторінки пошуку OLX.
        """
        city_slug = self._resolve_city_slug(city)
        params: dict[str, str | int | float] = {"currency": self.currency}

        if price_from > 0:
            params["search[filter_float_price:from]"] = price_from
        if price_to > 0:
            params["search[filter_float_price:to]"] = price_to

        # Кількість кімнат (1..5, одне число або список)
        rooms = filters.get("rooms")
        if rooms:
            rooms_list = [rooms] if isinstance(rooms, int) else list(rooms)
            for idx, r in enumerate(rooms_list):
                room_slug = self.ROOMS_MAP.get(int(r))
                if room_slug:
                    params[f"search[filter_enum_number_of_rooms_string][{idx}]"] = room_slug

        # Загальна площа та площа кухні (м²)
        if filters.get("area_from"):
            params["search[filter_float_total_area:from]"] = filters["area_from"]
        if filters.get("area_to"):
            params["search[filter_float_total_area:to]"] = filters["area_to"]
        if filters.get("kitchen_area_from"):
            params["search[filter_float_kitchen_area:from]"] = filters["kitchen_area_from"]

        # Поверх та поверховість будинку
        if filters.get("floor_from"):
            params["search[filter_float_floor:from]"] = filters["floor_from"]
        if filters.get("floor_to"):
            params["search[filter_float_floor:to]"] = filters["floor_to"]
        if filters.get("total_floors_from"):
            params["search[filter_float_total_floors:from]"] = filters["total_floors_from"]
        if filters.get("total_floors_to"):
            params["search[filter_float_total_floors:to]"] = filters["total_floors_to"]

        # Без комісії та тільки від власника
        if filters.get("no_commission"):
            params["search[filter_bool_commission]"] = 1
        if filters.get("only_owner"):
            params["search[private_business]"] = "private"

        # Дозволено з тваринами
        if filters.get("pets_allowed"):
            for idx, pet_val in enumerate(["yes_cat", "yes_small_dog", "yes_medium_dog", "yes_other"]):
                params[f"search[filter_enum_pets][{idx}]"] = pet_val

        if page > 1:
            params["page"] = page

        # Формування текстового пошуку в URL (/q-.../) для району, вулиці, ЖК або ключових слів
        query_parts: list[str] = []
        for key in ("district", "street", "search_query"):
            val = filters.get(key)
            if val and str(val).strip():
                query_parts.append(str(val).strip())

        q_segment = ""
        if query_parts:
            clean_q = "-".join(query_parts).replace(" ", "-")
            q_segment = f"q-{quote(clean_q)}/"

        query = urlencode(params)
        final_url = f"{self.base_url}{self.category_path}/{city_slug}/{q_segment}?{query}"
        logger.info("[OlxParser._build_search_url | Крок 1] Сформовано пошуковий URL: %s", final_url)
        return final_url

    def _parse_listing_urls(self, search_html: str) -> list[str]:
        """Витягує посилання на оголошення зі сторінки пошуку OLX.

        Якщо OLX нічого не знайшов за фільтрами, повертається порожній список (рекомендовані оголошення з інших
        категорій ігноруються). Інакше беруться картки лише з першого ``listing-grid``.

        :param search_html: HTML-вміст сторінки пошуку.
        :return: Список унікальних абсолютних URL оголошень (без query-параметрів).
        """
        soup = BeautifulSoup(search_html, "lxml")
        urls: list[str] = []

        # Якщо за фільтрами нічого немає, OLX показує другий блок з рекламними/рекомендованими оголошеннями
        # з інших категорій (одяг, прикраси тощо). Справжні результати — лише в ПЕРШОМУ listing-grid.
        page_text = soup.get_text(" ", strip=True)
        if "Ми нічого не знайшли" in page_text:
            logger.info("[OlxParser._parse_listing_urls] OLX нічого не знайшов за фільтрами — рекомендації пропущено")
            return []
        grids = soup.select('[data-testid="listing-grid"]')
        scope = grids[0] if grids else soup

        for card in scope.select('[data-cy="l-card"]'):
            link_tag = card.find("a", href=True)
            if not link_tag:
                continue
            href = link_tag["href"].split("?")[0]
            if "/obyavlenie/" in href:
                full_url = urljoin(self.base_url, href)
                if full_url not in urls:
                    urls.append(full_url)

        return urls

    @staticmethod
    def _extract_number(text: str) -> int | float:
        """Витягує перше число (ціле або дробове) з рядка, ігноруючи пробіли між розрядами.

        :param text: Рядок, що містить число (кома трактується як десятковий роздільник).
        :return: Знайдене число як ``int`` (якщо ціле) або ``float``; ``0``, якщо числа немає.
        """
        cleaned = text.replace("\xa0", "").replace(" ", "").replace(",", ".")
        match = re.search(r"\d+(?:\.\d+)?", cleaned)
        if not match:
            return 0
        val = float(match.group(0))
        return int(val) if val.is_integer() else val

    def _parse_home_detail(self, detail_html: str, url: str) -> Home:
        """Парсить сторінку оголошення OLX і формує об'єкт :class:`Home`.

        Витягує назву, ціну й валюту, місто та район (з breadcrumbs, із резервом із JSON-LD), головне фото,
        опис та параметри квартири з блоку ``ad-parameters-container``.

        :param detail_html: HTML-вміст сторінки оголошення.
        :param url: URL оголошення.
        :return: Заповнений об'єкт :class:`Home`.
        """
        soup = BeautifulSoup(detail_html, "lxml")

        # 1. Назва оголошення
        title_el = soup.find(attrs={"data-testid": "offer_title"})
        name = title_el.get_text(strip=True) if title_el else ""

        # 2. Ціна та валюта
        price: int | float = 0
        currency = "UAH"
        price_el = soup.find(attrs={"data-testid": "ad-price-container"})
        if price_el:
            price_text = price_el.get_text(" ", strip=True)
            price = self._extract_number(price_text)
            if "$" in price_text:
                currency = "$"
            elif "€" in price_text:
                currency = "€"
            elif "грн" in price_text.lower():
                currency = "UAH"

        # 3. Місто та район із хлібних крихт (breadcrumbs)
        city = ""
        district = ""
        breadcrumbs = soup.select('[data-testid="breadcrumbs"] li')
        for crumb in breadcrumbs:
            text = crumb.get_text(strip=True)
            if " - " in text:
                part = text.split(" - ")[-1].strip()
                if "область" in part.lower():
                    continue
                if not city:
                    city = part
                else:
                    district = part

        # Резервне витягнення з JSON-LD, якщо чогось бракує
        ld_script = soup.find("script", attrs={"type": "application/ld+json"})
        if ld_script and ld_script.string:
            try:
                ld_data = json.loads(ld_script.string)
                if not name:
                    name = ld_data.get("name", "")
                offers = ld_data.get("offers", {})
                if not district:
                    district = offers.get("areaServed", {}).get("name", "")
            except json.JSONDecodeError:
                pass

        # 4. Головне фото
        photo_url = ""
        photo_el = soup.select_one('[data-testid="ad-photo"] img')
        if photo_el and photo_el.get("src"):
            photo_url = photo_el["src"]
        else:
            og_img = soup.find("meta", attrs={"property": "og:image"})
            if og_img and og_img.get("content"):
                photo_url = og_img["content"]

        # 5. Опис
        desc_el = soup.find(attrs={"data-testid": "ad_description"})
        description = None
        if desc_el:
            raw_desc = desc_el.get_text("\n", strip=True)
            description = re.sub(r"^Опис\s*\n?", "", raw_desc).strip()

        # 6. Параметри квартири (data-testid="ad-parameters-container")
        area: int | float = 0
        kitchen_area: int | float | None = None
        rooms: int = 0
        floor: int = 0
        total_floors: int = 0
        building_type: str | None = None
        wall_type: str | None = None
        heating: str | None = None
        layout: str | None = None
        bathroom: str | None = None
        pets_allowed: bool | None = None
        no_commission: bool = False
        is_owner: bool = True

        params_container = soup.find(attrs={"data-testid": "ad-parameters-container"})
        if params_container:
            for p in params_container.find_all("p"):
                param_text = p.get_text(strip=True)
                lower_text = param_text.lower()

                if lower_text == "без комісії":
                    no_commission = True
                    continue
                if lower_text == "бізнес":
                    is_owner = False
                    continue
                if lower_text in ("приватна особа", "власник"):
                    is_owner = True
                    continue

                if ":" not in param_text:
                    continue

                key, val = [part.strip() for part in param_text.split(":", 1)]
                key_lower = key.lower()

                if "загальна площа" in key_lower:
                    area = self._extract_number(val)
                elif "площа кухні" in key_lower:
                    kitchen_area = self._extract_number(val)
                elif "кількість кімнат" in key_lower:
                    rooms = int(self._extract_number(val))
                elif key_lower == "поверх":
                    floor = int(self._extract_number(val))
                elif "поверховість" in key_lower:
                    total_floors = int(self._extract_number(val))
                elif "тип будинку" in key_lower:
                    building_type = val
                elif "тип стін" in key_lower:
                    wall_type = val
                elif "опалення" in key_lower:
                    heating = val
                elif "планування" in key_lower:
                    layout = val
                elif "санвузол" in key_lower or "cанвузол" in key_lower:
                    bathroom = val
                elif "домашні улюбленці" in key_lower:
                    pets_allowed = not ("ні" in val.lower() or "нет" in val.lower())

        # Якщо в описі явно вказано "Власник", уточнюємо прапорець is_owner
        if "власник" in name.lower() or (description and "власник" in description.lower()[:50]):
            is_owner = True

        return Home(
            name=name,
            city=city,
            district=district,
            price=price,
            photo_ulr=photo_url,
            area=area,
            rooms=rooms,
            floor=floor,
            total_floors=total_floors,
            url=url,
            currency=currency,
            kitchen_area=kitchen_area,
            building_type=building_type,
            wall_type=wall_type,
            heating=heating,
            layout=layout,
            bathroom=bathroom,
            pets_allowed=pets_allowed,
            no_commission=no_commission,
            is_owner=is_owner,
            description=description,
        )
