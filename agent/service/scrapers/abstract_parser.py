"""Базовий абстрактний парсер оголошень нерухомості.

Містить клас :class:`AbstractParser`, що реалізує спільну логіку двоступеневого парсингу
(сторінка пошуку → сторінки оголошень), HTTP-сесію через curl_cffi та збереження сирих HTML на диск,
а також константу ``RAW_DATA_DIR`` — типову директорію для збережених HTML-файлів.
"""

from abc import ABC, abstractmethod
from dataclasses import replace
import hashlib
import logging
from pathlib import Path
import re
import time
from typing import Any
from curl_cffi import requests
from agent.models.home import Home

logger = logging.getLogger(__name__)

RAW_DATA_DIR = Path(__file__).resolve().parent.parent.parent.parent / "data" / "raw_html"


class AbstractParser(ABC):
    """Абстрактний базовий клас для двоступеневого парсингу нерухомості зі збереженням сирих HTML на диск.

    Етап 1 — завантаження сторінок пошуку та витягування посилань на оголошення;
    етап 2 — завантаження кожного оголошення, збереження HTML на диск і парсинг у :class:`Home`.
    Підкласи реалізують специфіку конкретного сервісу (OLX, DOM.RIA тощо).

    :cvar base_url: Базовий URL сайту; використовується для розігріву сесії та як Referer.
    """

    base_url: str = ""

    def __init__(
        self, timeout: int = 15, max_pages: int = 1, max_items: int | None = None,
        delay: float = 1.0, headers: dict[str, str] | None = None,
        session: requests.Session | None = None, raw_dir: Path | None = None,
    ) -> None:
        """Ініціалізує HTTP-сесію з браузерними заголовками та директорію для сирих HTML.

        :param timeout: Тайм-аут HTTP-запитів у секундах.
        :param max_pages: Максимальна кількість сторінок пошуку для обходу.
        :param max_items: Максимальна кількість оголошень для збору; ``None`` — без обмеження.
        :param delay: Затримка в секундах перед завантаженням кожного оголошення.
        :param headers: Додаткові HTTP-заголовки, що доповнюють/перевизначають типові.
        :param session: Готова сесія curl_cffi; якщо не задано, створюється нова з імітацією Chrome.
        :param raw_dir: Директорія для збереження HTML-файлів; за замовчуванням ``RAW_DATA_DIR``.
        """
        self.timeout = timeout
        self.max_pages = max_pages
        self.max_items = max_items
        self.delay = delay
        self.raw_dir = raw_dir or RAW_DATA_DIR
        self.raw_dir.mkdir(parents=True, exist_ok=True)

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
        logger.info(
            "[%s.__init__ | Крок 1] HTTP-сесію ініціалізовано (max_pages=%s, max_items=%s, raw_dir=%s)",
            self.__class__.__name__, max_pages, max_items, self.raw_dir,
        )

    def _fetch_page(self, url: str, referer: str | None = None) -> str:
        """Завантажує HTML-код сторінки через сесію зі збереженням cookies та Referer.

        :param url: Адреса сторінки для завантаження.
        :param referer: Значення заголовка Referer; якщо ``None``, заголовок не передається.
        :return: HTML-вміст сторінки.
        :raises curl_cffi.requests.exceptions.HTTPError: Якщо сервер повернув помилковий HTTP-статус
            (через ``raise_for_status``).
        """
        logger.info("[%s._fetch_page | Крок 1] GET-запит до URL: %s", self.__class__.__name__, url)
        req_headers = {"Referer": referer} if referer else {}
        response = self.session.get(url, headers=req_headers, timeout=self.timeout)
        response.raise_for_status()
        logger.info(
            "[%s._fetch_page | Крок 2] Отримано відповідь (статус=%d, розмір=%d байт)",
            self.__class__.__name__, response.status_code, len(response.text),
        )
        return response.text

    def _save_raw_html_to_disk(self, url: str, html_content: str) -> str:
        """Зберігає оригінальний завантажений HTML-файл оголошення на диск.

        Ім'я файлу формується зі slug останнього сегмента URL та короткого MD5-хешу URL.

        :param url: URL оголошення, з якого формується ім'я файлу.
        :param html_content: HTML-вміст сторінки для збереження.
        :return: Шлях до збереженого файлу.
        """
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", url.rstrip("/").split("/")[-1].replace(".html", ""))
        url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
        filename = f"{slug}_{url_hash}.html" if slug else f"ad_{url_hash}.html"
        file_path = self.raw_dir / filename
        file_path.write_text(html_content, encoding="utf-8")
        logger.info("[%s._save_raw_html_to_disk | Крок 1] Оригінальний файл збережено на диск: %s", self.__class__.__name__, file_path)
        return str(file_path)

    def read_and_parse_from_disk(self, file_path: str | Path, url: str = "") -> Home:
        """Читає збережений на диску оригінальний HTML-файл та витягує з нього структурований об'єкт і текст.

        :param file_path: Шлях до збереженого HTML-файлу.
        :param url: URL оголошення, що записується в об'єкт :class:`Home`.
        :return: Об'єкт :class:`Home` із заповненим полем ``raw_file_path``.
        """
        path_obj = Path(file_path)
        logger.info("[%s.read_and_parse_from_disk | Крок 1] Читання вмісту файлу з диска: %s", self.__class__.__name__, path_obj)
        detail_html = path_obj.read_text(encoding="utf-8")
        home = self._parse_home_detail(detail_html, url)
        return replace(home, raw_file_path=str(path_obj))

    @abstractmethod
    def _build_search_url(self, city: str, price_from: int, price_to: int, page: int = 1, **filters: Any) -> str:
        """Формує URL сторінки пошуку з фільтрами для конкретного сервісу (OLX, DOM.RIA тощо).

        :param city: Назва міста.
        :param price_from: Мінімальна ціна.
        :param price_to: Максимальна ціна.
        :param page: Номер сторінки результатів пошуку (починаючи з 1).
        :param filters: Додаткові фільтри пошуку (кімнати, площа, поверх тощо).
        :return: Повний URL сторінки пошуку.
        """
        pass

    @abstractmethod
    def _parse_listing_urls(self, search_html: str) -> list[str]:
        """Етап 1: Витягує список посилань на окремі квартири зі сторінки каталогу.

        :param search_html: HTML-вміст сторінки пошуку.
        :return: Список абсолютних URL оголошень.
        """
        pass

    @abstractmethod
    def _parse_home_detail(self, detail_html: str, url: str) -> Home:
        """Етап 2: Парсить сторінку конкретної квартири та повертає об'єкт Home.

        :param detail_html: HTML-вміст сторінки оголошення.
        :param url: URL оголошення.
        :return: Заповнений об'єкт :class:`Home`.
        """
        pass

    def get(self, city: str, price_from: int = 0, price_to: int = 100000, **filters: Any) -> list[Home]:
        """Отримує список квартир, зберігає оригінальні HTML на диск, читає їх та витягує повну інформацію.

        Спочатку за потреби розігріває сесію (cookies з головної сторінки), потім обходить до ``max_pages``
        сторінок пошуку й завантажує кожне оголошення. Помилки окремих оголошень логуються й пропускаються;
        збір зупиняється при досягненні ``max_items``.

        :param city: Назва міста.
        :param price_from: Мінімальна ціна.
        :param price_to: Максимальна ціна.
        :param filters: Додаткові фільтри пошуку, що передаються в :meth:`_build_search_url`.
        :return: Список зібраних об'єктів :class:`Home`.
        :raises curl_cffi.requests.exceptions.HTTPError: Якщо сторінка пошуку повернула помилковий HTTP-статус.
        """
        cls_name = self.__class__.__name__
        logger.info(
            "[%s.get | Крок 1] Старт парсингу (місто=%s, ціна=%d..%d, фільтри=%s)",
            cls_name, city, price_from, price_to, filters,
        )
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
            logger.info(
                "[%s.get | Крок 4] Знайдено %d посилань на оголошення на сторінці №%d",
                cls_name, len(listing_urls), page,
            )

            if not listing_urls:
                break

            for idx, url in enumerate(listing_urls, start=1):
                if url in visited_urls:
                    continue
                visited_urls.add(url)

                try:
                    if self.delay > 0:
                        time.sleep(self.delay)
                    logger.info(
                        "[%s.get | Крок 5.%d] Завантаження та збереження оголошення (%d/%s): %s",
                        cls_name, idx, len(homes) + 1, self.max_items or "∞", url,
                    )
                    detail_html = self._fetch_page(url, referer=search_url)
                    saved_path = self._save_raw_html_to_disk(url, detail_html)
                    home = self.read_and_parse_from_disk(saved_path, url)
                    homes.append(home)
                    logger.info(
                        "[%s.get | Крок 6.%d] Зібрано оголошення: '%s' (%s %s, %s м², %s кімн.)",
                        cls_name, idx, home.name, home.price, home.currency, home.area, home.rooms,
                    )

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
        """Вхід у контекстний менеджер.

        :return: Поточний екземпляр парсера.
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Вихід із контекстного менеджера із закриттям HTTP-сесії.

        :param exc_type: Тип винятку, що виник у блоці ``with``, або ``None``.
        :param exc_val: Екземпляр винятку або ``None``.
        :param exc_tb: Traceback винятку або ``None``.
        """
        self.close()
