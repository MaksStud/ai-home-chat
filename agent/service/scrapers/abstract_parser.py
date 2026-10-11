from abc import ABC, abstractmethod
import logging
import time
from typing import Any
from curl_cffi import requests
from agent.models.home import Home

logger = logging.getLogger(__name__)


class AbstractParser(ABC):
    """Абстрактний базовий клас для двоступеневого парсингу нерухомості через requests.Session."""

    base_url: str = ""

    def __init__(
        self, timeout: int = 15, max_pages: int = 1, max_items: int | None = None,
        delay: float = 1.0, headers: dict[str, str] | None = None, session: requests.Session | None = None,
    ) -> None:
        self.timeout = timeout
        self.max_pages = max_pages
        self.max_items = max_items
        self.delay = delay

        default_headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "image/avif,image/webp,image/apng,*/*;q=0.8"
            ),
            "Accept-Language": "uk-UA,uk;q=0.9,en-US;q=0.8,en;q=0.7",
        }
        if headers:
            default_headers.update(headers)

        self.session = session or requests.Session(impersonate="chrome")
        self.session.headers.update(default_headers)
        logger.info("[%s.__init__ | Крок 1] HTTP-сесію ініціалізовано (max_pages=%s, max_items=%s)",
                    self.__class__.__name__, max_pages, max_items)

    def _fetch_page(self, url: str, referer: str | None = None) -> str:
        """Завантажує HTML-код сторінки через сесію зі збереженням cookies та Referer."""
        logger.info("[%s._fetch_page | Крок 1] GET-запит до URL: %s", self.__class__.__name__, url)
        req_headers = {"Referer": referer} if referer else {}
        response = self.session.get(url, headers=req_headers, timeout=self.timeout)
        response.raise_for_status()
        logger.info("[%s._fetch_page | Крок 2] Отримано відповідь (статус=%d, розмір=%d байт)",
                    self.__class__.__name__, response.status_code, len(response.text))
        return response.text

    @abstractmethod
    def _build_search_url(self, city: str, price_from: int, price_to: int, page: int = 1, **filters: Any) -> str:
        """Формує URL сторінки пошуку з фільтрами для конкретного сервісу (OLX, DOM.RIA тощо)."""
        pass

    @abstractmethod
    def _parse_listing_urls(self, search_html: str) -> list[str]:
        """Етап 1: Витягує список посилань на окремі квартири зі сторінки каталогу."""
        pass

    @abstractmethod
    def _parse_home_detail(self, detail_html: str, url: str) -> Home:
        """Етап 2: Парсить сторінку конкретної квартири та повертає об'єкт Home."""
        pass

    def get(self, city: str, price_from: int = 0, price_to: int = 100000, **filters: Any) -> list[Home]:
        """Отримує список квартир з урахуванням додаткових фільтрів, заходить на кожну та збирає повну інформацію."""
        cls_name = self.__class__.__name__
        logger.info("[%s.get | Крок 1] Старт парсингу (місто=%s, ціна=%d..%d, фільтри=%s)",
                    cls_name, city, price_from, price_to, filters)
        homes: list[Home] = []
        visited_urls: set[str] = set()

        # Розігрів сесії (отримання початкових cookies з головної сторінки)
        if self.base_url and not self.session.cookies:
            try:
                logger.info("[%s.get | Крок 2] Розігрів сесії (отримання cookies з %s)", cls_name, self.base_url)
                self.session.get(self.base_url, timeout=self.timeout)
            except requests.RequestException:
                pass

        for page in range(1, self.max_pages + 1):
            logger.info("[%s.get | Крок 3] Формування та завантаження сторінки пошуку №%d", cls_name, page)
            search_url = self._build_search_url(city, price_from, price_to, page=page, **filters)
            search_html = self._fetch_page(search_url, referer=self.base_url or None)
            listing_urls = self._parse_listing_urls(search_html)
            logger.info("[%s.get | Крок 4] Знайдено %d посилань на оголошення на сторінці №%d",
                        cls_name, len(listing_urls), page)

            if not listing_urls:
                break

            for idx, url in enumerate(listing_urls, start=1):
                if url in visited_urls:
                    continue
                visited_urls.add(url)

                try:
                    if self.delay > 0:
                        time.sleep(self.delay)
                    logger.info("[%s.get | Крок 5.%d] Парсинг деталей оголошення (%d/%s): %s", 
                                cls_name, idx, len(homes) + 1, self.max_items or "∞", url)
                    detail_html = self._fetch_page(url, referer=search_url)
                    home = self._parse_home_detail(detail_html, url)
                    homes.append(home)
                    logger.info("[%s.get | Крок 6.%d] Зібрано оголошення: '%s' (%s %s, %s м², %s кімн.)",
                                cls_name, idx, home.name, home.price, home.currency, home.area, home.rooms)

                    if self.max_items and len(homes) >= self.max_items:
                        logger.info("[%s.get | Завершено] Досягнуто ліміту max_items=%d", cls_name, self.max_items)
                        return homes
                except Exception as exc:
                    logger.error("[%s.get | Помилка парсингу] %s: %s", cls_name, url, exc)

        logger.info("[%s.get | Завершено] Всього зібрано %d квартир", cls_name, len(homes))
        return homes

    def close(self) -> None:
        """Закриває HTTP-сесію."""
        logger.info("[%s.close | Крок 1] Закриття HTTP-сесії", self.__class__.__name__)
        self.session.close()

    def __enter__(self) -> "AbstractParser":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
