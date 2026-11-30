import logging

from bio_agent.chat import BiographyChat
from bio_agent.constants import BIO_COUNT, EXIT_COMMANDS
from bio_agent.scraper import scrape_biographies
from bio_agent.settings import bio_settings
from bio_agent.store import get_biography_store


def main() -> None:
    """Наповнює базу біографіями, якщо вона порожня, і запускає консольний чат."""
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    if not bio_settings.groq_api_key:
        raise SystemExit("Вкажіть GROQ_API_KEY (https://console.groq.com/keys)")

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
