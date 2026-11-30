BIO_BASE_URL = "https://www.ukrlib.com.ua/bio/"
BIO_ENCODING = "cp1251"
BIO_COUNT = 25  # завдання вимагає щонайменше 20 біографій, беремо із запасом
BIO_DB_NAME = "biographies_db"
BIO_TOP_K = 5
BIO_TEMPERATURE = 0.2

EXIT_COMMANDS = {"exit", "quit", "вихід"}

SYSTEM_PROMPT = (
    "Ти — асистент з біографій українських письменників. Відповідай українською мовою, "
    "використовуючи лише наведений контекст. Якщо в контексті немає відповіді, "
    "скажи, що в базі біографій цієї інформації немає.\n\nКонтекст:\n{context}"
)
