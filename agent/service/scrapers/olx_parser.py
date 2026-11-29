import hashlib
import logging
import re
import time
from pathlib import Path
from types import TracebackType
from typing import Any, Callable
from urllib.parse import quote, urlencode, urljoin

from bs4 import BeautifulSoup
from curl_cffi import requests

from agent.models.home import Home
from core.constants import (
    ACCEPT_LANGUAGE, CITY_SLUGS, DEFAULT_MAX_ITEMS, FETCH_DELAY_SECONDS, FETCH_TIMEOUT_SECONDS, OLX_BASE_URL,
    OLX_CATEGORY_PATH, OLX_NOTHING_FOUND_TEXT, OLX_RANGE_FILTERS, PETS_VALUES, RAW_HTML_DIR, ROOMS_SLUGS,
)

logger: logging.Logger = logging.getLogger(__name__)


def extract_number(text: str) -> int | float:
    """Бере перше число з рядка, ігноруючи роздільники розрядів.

    :param text: Рядок на кшталт ``"12 500 грн"`` або ``"45,5 м²"``.
    :returns: Число як ``int``, якщо воно ціле, інакше ``float``; ``0``, якщо числа немає.
    """
    cleaned = text.replace("\xa0", "").replace(" ", "").replace(",", ".")
    match = re.search(r"\d+(?:\.\d+)?", cleaned)
    if not match:
        return 0

    value = float(match.group(0))
    return int(value) if value.is_integer() else value


def _is_not_no(value: str) -> bool:
    return not any(word in value.lower() for word in ("ні", "нет"))


# Parameter label prefix -> (Home field, value converter). Order matters: "поверховість" must precede "поверх".
PARAMETER_FIELDS: dict[str, tuple[str, Callable[[str], Any]]] = {
    "загальна площа": ("area", extract_number),
    "площа кухні": ("kitchen_area", extract_number),
    "кількість кімнат": ("rooms", lambda v: int(extract_number(v))),
    "поверховість": ("total_floors", lambda v: int(extract_number(v))),
    "поверх": ("floor", lambda v: int(extract_number(v))),
    "тип будинку": ("building_type", str),
    "тип стін": ("wall_type", str),
    "опалення": ("heating", str),
    "планування": ("layout", str),
    "санвузол": ("bathroom", str),
    "cанвузол": ("bathroom", str),  # OLX sometimes serves a Latin "c"
    "домашні улюбленці": ("pets_allowed", _is_not_no),
}


class OlxParser:
    """Збирає оголошення про оренду з OLX.ua: сторінка пошуку -> сторінки оголошень -> об'єкти :class:`Home`."""

    def __init__(self, max_items: int = DEFAULT_MAX_ITEMS, raw_dir: Path = RAW_HTML_DIR) -> None:
        """Відкриває HTTP-сесію з імітацією Chrome.

        :param max_items: Максимальна кількість оголошень для збору.
        :param raw_dir: Директорія, куди зберігаються оригінальні HTML-файли оголошень.
        """
        self.max_items = max_items
        self.raw_dir = raw_dir
        self.session = requests.Session(impersonate="chrome")
        self.session.headers.update({"Accept-Language": ACCEPT_LANGUAGE})

    def __enter__(self) -> "OlxParser":
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        self.session.close()

    def search(self, city: str, price_from: int, price_to: int, filters: dict[str, Any]) -> list[Home]:
        """Знаходить оголошення, зберігає їхній HTML на диск і парсить їх.

        Оголошення, які не вдалося завантажити чи розібрати, логуються й пропускаються.

        :param city: Назва міста українською або англійською.
        :param price_from: Мінімальна ціна; ігнорується, якщо не більша за 0.
        :param price_to: Максимальна ціна; ігнорується, якщо не більша за 0.
        :param filters: Додаткові фільтри, див. :meth:`build_search_url`.
        :returns: Розібрані оголошення, не більше ``max_items``.
        """
        if not self.session.cookies:
            self._fetch(OLX_BASE_URL)

        search_url = self.build_search_url(city, price_from, price_to, filters)
        homes: list[Home] = []

        for url in self.parse_listing_urls(self._fetch(search_url)):
            if len(homes) >= self.max_items:
                break

            try:
                time.sleep(FETCH_DELAY_SECONDS)
                html = self._fetch(url, referer=search_url)
                homes.append(self.parse_home(html, url, self._save_html(url, html)))
            except Exception as exc:
                logger.error("Skipping %s: %s", url, exc)

        return homes

    def build_search_url(self, city: str, price_from: int, price_to: int, filters: dict[str, Any]) -> str:
        """Формує URL пошуку на OLX.

        :param city: Назва міста українською або англійською.
        :param price_from: Мінімальна ціна; ігнорується, якщо не більша за 0.
        :param price_to: Максимальна ціна; ігнорується, якщо не більша за 0.
        :param filters: Необов'язкові ``rooms`` (число або список), ``area_from``, ``area_to``, ``kitchen_area_from``,
            ``floor_from``, ``floor_to``, ``no_commission``, ``only_owner``, ``pets_allowed`` та текстові
            фільтри ``district``, ``street``, ``search_query``.
        :returns: Повний URL сторінки пошуку.
        """
        params: dict[str, Any] = {"currency": "UAH"}
        if price_from > 0:
            params["search[filter_float_price:from]"] = price_from
        if price_to > 0:
            params["search[filter_float_price:to]"] = price_to

        rooms = filters.get("rooms") or []
        for index, room in enumerate([rooms] if isinstance(rooms, int) else rooms):
            if int(room) in ROOMS_SLUGS:
                params[f"search[filter_enum_number_of_rooms_string][{index}]"] = ROOMS_SLUGS[int(room)]

        for name, param in OLX_RANGE_FILTERS.items():
            if filters.get(name):
                params[param] = filters[name]

        if filters.get("no_commission"):
            params["search[filter_bool_commission]"] = 1
        if filters.get("only_owner"):
            params["search[private_business]"] = "private"
        if filters.get("pets_allowed"):
            for index, value in enumerate(PETS_VALUES):
                params[f"search[filter_enum_pets][{index}]"] = value

        text_parts = [str(filters[key]).strip() for key in ("district", "street", "search_query") if filters.get(key)]
        text_segment = f"q-{quote('-'.join(text_parts).replace(' ', '-'))}/" if text_parts else ""

        city_slug = CITY_SLUGS.get(city.strip().lower(), city.strip().lower())
        return f"{OLX_BASE_URL}{OLX_CATEGORY_PATH}/{city_slug}/{text_segment}?{urlencode(params)}"

    def parse_listing_urls(self, search_html: str) -> list[str]:
        """Витягує посилання на оголошення зі сторінки пошуку.

        Коли OLX нічого не знаходить, він заповнює сторінку сторонніми рекомендаціями, тому їх ігноруємо.

        :param search_html: HTML сторінки пошуку.
        :returns: Унікальні абсолютні URL оголошень без query-параметрів.
        """
        soup = BeautifulSoup(search_html, "lxml")
        if OLX_NOTHING_FOUND_TEXT in soup.get_text(" ", strip=True):
            return []

        grids = soup.select('[data-testid="listing-grid"]')
        scope = grids[0] if grids else soup

        urls: list[str] = []
        for card in scope.select('[data-cy="l-card"]'):
            link = card.find("a", href=True)
            href = link["href"].split("?")[0] if link else ""
            url = urljoin(OLX_BASE_URL, href)
            if "/obyavlenie/" in href and url not in urls:
                urls.append(url)

        return urls

    def parse_home(self, html: str, url: str, raw_file_path: str | None = None) -> Home:
        """Парсить сторінку оголошення.

        :param html: HTML сторінки оголошення.
        :param url: URL оголошення.
        :param raw_file_path: Куди збережено оригінальний HTML, якщо збережено.
        :returns: Розібране оголошення.
        """
        soup = BeautifulSoup(html, "lxml")
        name = self._text(soup, "offer_title")
        price_text = self._text(soup, "ad-price-container")
        city, district = self._parse_location(soup)
        description = re.sub(r"^Опис\s*\n?", "", self._text(soup, "ad_description", "\n")).strip() or None
        texts = self._parameter_texts(soup)
        flags = {text.lower() for text in texts}

        return Home(
            name=name,
            city=city,
            district=district,
            price=extract_number(price_text),
            currency="$" if "$" in price_text else "€" if "€" in price_text else "UAH",
            photo_ulr=self._parse_photo(soup),
            url=url,
            description=description,
            raw_file_path=raw_file_path,
            is_owner="бізнес" not in flags or "власник" in f"{name} {(description or '')[:50]}".lower(),
            no_commission="без комісії" in flags,
            **self._parse_parameters(texts),
        )

    def _fetch(self, url: str, referer: str = OLX_BASE_URL) -> str:
        response = self.session.get(url, headers={"Referer": referer}, timeout=FETCH_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.text

    def _save_html(self, url: str, html: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", url.rstrip("/").split("/")[-1].replace(".html", ""))
        url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
        path = self.raw_dir / f"{slug or 'ad'}_{url_hash}.html"

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
        return str(path)

    @staticmethod
    def _text(soup: BeautifulSoup, test_id: str, separator: str = " ") -> str:
        element = soup.find(attrs={"data-testid": test_id})
        return element.get_text(separator, strip=True) if element else ""

    @staticmethod
    def _parse_location(soup: BeautifulSoup) -> tuple[str, str]:
        places = [
            crumb.get_text(strip=True).split(" - ")[-1].strip()
            for crumb in soup.select('[data-testid="breadcrumbs"] li')
            if " - " in crumb.get_text(strip=True)
        ]
        places = [place for place in places if "область" not in place.lower()]
        return (places[0] if places else ""), (places[-1] if len(places) > 1 else "")

    @staticmethod
    def _parse_photo(soup: BeautifulSoup) -> str:
        photo = soup.select_one('[data-testid="ad-photo"] img')
        if photo and photo.get("src"):
            return photo["src"]

        og_image = soup.find("meta", attrs={"property": "og:image"})
        return og_image.get("content", "") if og_image else ""

    @staticmethod
    def _parameter_texts(soup: BeautifulSoup) -> list[str]:
        container = soup.find(attrs={"data-testid": "ad-parameters-container"})
        paragraphs = container.find_all("p") if container else []
        return [paragraph.get_text(strip=True) for paragraph in paragraphs]

    @staticmethod
    def _parse_parameters(texts: list[str]) -> dict[str, Any]:
        parameters: dict[str, Any] = {}
        for text in texts:
            label, _, value = text.partition(":")
            for prefix, (field, convert) in PARAMETER_FIELDS.items():
                if value and label.strip().lower().startswith(prefix):
                    parameters[field] = convert(value.strip())
                    break

        return parameters
