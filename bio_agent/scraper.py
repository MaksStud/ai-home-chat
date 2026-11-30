import logging
import time
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from curl_cffi import requests
from langchain_core.documents import Document

from bio_agent.constants import BIO_BASE_URL, BIO_ENCODING
from core.constants import FETCH_DELAY_SECONDS, FETCH_TIMEOUT_SECONDS

logger: logging.Logger = logging.getLogger(__name__)


def fetch_page(url: str) -> BeautifulSoup:
    """Завантажує сторінку сайту та розбирає її (сайт віддає кодування cp1251).

    :param url: Адреса сторінки.
    :returns: Розібраний HTML.
    """
    response = requests.get(url, impersonate="chrome", timeout=FETCH_TIMEOUT_SECONDS)
    response.raise_for_status()

    return BeautifulSoup(response.content.decode(BIO_ENCODING), "lxml")


def list_biography_urls(limit: int) -> list[str]:
    """Збирає адреси сторінок друку біографій, беручи першого автора з кожної літери алфавіту.

    :param limit: Скільки літер обробити щонайбільше.
    :returns: Адреси повних текстів біографій.
    """
    index = fetch_page(BIO_BASE_URL)
    letter_urls = [urljoin(BIO_BASE_URL, link["href"]) for link in index.select("ul.sort a[href*='let=']")]

    urls: list[str] = []
    for letter_url in letter_urls[:limit]:
        try:
            link = fetch_page(letter_url).select_one("div.bl-bio a[href^='printit.php']")
        except Exception as exc:
            logger.error("Could not load %s: %s", letter_url, exc)
            continue

        if link:
            urls.append(urljoin(letter_url, link["href"]))
        time.sleep(FETCH_DELAY_SECONDS)

    return urls


def scrape_biography(url: str) -> Document:
    """Завантажує повний текст однієї біографії.

    :param url: Адреса сторінки друку біографії.
    :returns: Документ із повним текстом; ім'я письменника та адреса — у метаданих.
    """
    page = fetch_page(url)
    name = page.select_one("h1").get_text(strip=True)
    text = page.select_one("article.prose").get_text("\n", strip=True)

    return Document(page_content=text, metadata={"name": name, "url": url})


def scrape_biographies(limit: int) -> list[Document]:
    """Завантажує біографії письменників, пропускаючи ті, що не вдалося отримати.

    :param limit: Скільки літер алфавіту обробити щонайбільше (по одній біографії з літери).
    :returns: Документи з повними текстами біографій.
    """
    documents: list[Document] = []
    for url in list_biography_urls(limit):
        try:
            documents.append(scrape_biography(url))
        except Exception as exc:
            logger.error("Could not scrape %s: %s", url, exc)
        time.sleep(FETCH_DELAY_SECONDS)

    return documents
