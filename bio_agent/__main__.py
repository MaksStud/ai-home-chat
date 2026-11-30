import logging

from chat import BiographyChat
from constants import BIO_COUNT, EXIT_COMMANDS
from scraper import scrape_biographies
from settings import bio_settings
from store import get_biography_store


def main() -> None:
    """Наповнює базу біографіями, якщо вона порожня, і запускає консольний чат."""
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    store = get_biography_store()
    if store.is_empty():
        store.save_biographies(scrape_biographies(BIO_COUNT))

    chat = BiographyChat(store)
    print("Питайте про біографії письменників (вихід — exit).")
    while (question := input("Ви: ").strip()).lower() not in EXIT_COMMANDS:
        if question:
            print(f"Бот: {chat.answer(question)}")


if __name__ == "__main__":
    main()
