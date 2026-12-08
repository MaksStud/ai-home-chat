from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

DB_NAME = "real_estate_db"
EMBEDDING_MODEL = "nomic-embed-text"
VECTOR_DIMENSIONS = 768
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
# A sentence break (". ") is tried before a plain space so chunks end on whole sentences where possible.
CHUNK_SEPARATORS: list[str] = ["\n\n", "\n", ". ", " ", ""]

OLX_BASE_URL = "https://www.olx.ua"
OLX_CATEGORY_PATH = "/d/uk/nedvizhimost/kvartiry/dolgosrochnaya-arenda-kvartir"
OLX_NOTHING_FOUND_TEXT = "Ми нічого не знайшли"
FETCH_TIMEOUT_SECONDS = 15
FETCH_DELAY_SECONDS = 1.0
DEFAULT_MAX_ITEMS = 5
ACCEPT_LANGUAGE = "uk-UA,uk;q=0.9,en-US;q=0.8,en;q=0.7"

CITY_SLUGS: dict[str, str] = {
    "львів": "lvov", "lviv": "lvov", "lvov": "lvov",
    "київ": "kiev", "kyiv": "kiev", "kiev": "kiev",
    "одеса": "odessa", "odesa": "odessa", "odessa": "odessa",
    "харків": "kharkov", "kharkiv": "kharkov",
    "дніпро": "dnepr", "dnipro": "dnepr",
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

ROOMS_SLUGS: dict[int, str] = {
    1: "odnokomnatnye",
    2: "dvuhkomnatnye",
    3: "trehkomnatnye",
    4: "chetyrehkomnatnye",
    5: "pyatikomnatnye",
}

PETS_VALUES: list[str] = ["yes_cat", "yes_small_dog", "yes_medium_dog", "yes_other"]

OLX_RANGE_FILTERS: dict[str, str] = {
    "area_from": "search[filter_float_total_area:from]",
    "area_to": "search[filter_float_total_area:to]",
    "kitchen_area_from": "search[filter_float_kitchen_area:from]",
    "floor_from": "search[filter_float_floor:from]",
    "floor_to": "search[filter_float_floor:to]",
}

# Filters dropped first when a search finds nothing: they narrow by location text.
SOFT_FILTERS: tuple[str, ...] = ("district", "street", "search_query")
# Filters dropped second: personal wishes that are less important than city, price and rooms.
WISH_FILTERS: tuple[str, ...] = (
    "no_commission", "only_owner", "pets_allowed", "floor_from", "floor_to", "kitchen_area_from",
)

SEARCH_NOT_FOUND_TEXT = "За запитом оголошень не знайдено."
NO_SAVED_HOMES_TEXT = "У базі даних ще немає збережених оголошень або нічого не знайдено."

LLM_MAX_RETRIES = 6  # retries with a pause on 429/503 from busy or free-tier cloud models
ANTHROPIC_MAX_TOKENS = 16000  # room for the long Markdown final answer without hitting HTTP timeouts
GENERATOR_TEMPERATURE = 0.1
JUDGE_TEMPERATURE = 0.0

TOP_K = 5
MAX_DOC_CHARS = 1500
MAX_SUB_QUERIES = 5
MAX_CLARIFY_QUERIES = 3
RECURSION_LIMIT = 100

FETCH_SKIPPED_TEXT = "Оновлення даних пропущено."
FETCH_NO_CITY_TEXT = "Місто не вказано — пошук лише по збережених оголошеннях."
FETCH_FAILED_TEXT = "Не вдалося оновити дані з OLX."
FETCH_DONE_TEXT = "Завантажено та проіндексовано оголошень"
EVALUATION_FAILED_TEXT = "Оцінювання не вдалося."
NO_DOCS_TEXT = "У базі не знайдено релевантних оголошень."
NO_ANSWERS_TEXT = "Відповідей ще немає."
JUDGE_FAILED_TEXT = "Суддя не відповів."
TOOL_ERROR_TEXT = "Помилка інструменту"

EXTRACT_PARAMS_PROMPT = (
    "Ти витягуєш параметри пошуку оренди квартири з запиту користувача для парсера OLX. "
    "Заповнюй лише те, що явно сказано в запиті. Якщо місто не вказано — city = null."
)

DECOMPOSE_PROMPT = (
    "Ти — аналітик запитів у сфері оренди нерухомості. Розбий запит користувача на 2-5 простіших, "
    "самодостатніх підзапитів, кожен з яких можна окремо знайти в базі оголошень "
    "(наприклад: локація і бюджет; кількість кімнат і площа; умови — тварини, комісія; стан, опалення тощо). "
    "Кожен підзапит має містити місто, якщо воно є в початковому запиті. Пиши українською."
)

RAG_ANSWER_PROMPT = (
    "Ти — помічник з підбору квартир. Відповідай на підзапит ВИКЛЮЧНО на основі наданих фрагментів оголошень з бази. "
    "Для кожної релевантної квартири вкажи назву, ціну, ключові характеристики та посилання (поле url). "
    "Якщо в контексті немає відповіді — чесно напиши, що даних недостатньо. Нічого не вигадуй. Українською, стисло."
)

EVALUATE_PROMPT = (
    "Ти — суворий оцінювач якості RAG-системи. Тобі дано початковий запит користувача, підзапити та відповіді на них. "
    "Оціни за шкалою 0-100, наскільки разом ці відповіді дозволяють повно і точно відповісти на початковий запит "
    "(чи знайдено реальні оголошення, чи враховано всі критерії: місто, бюджет, кімнати, умови). "
    "Перелічи аспекти, які не розкрито."
)

CLARIFY_PROMPT = (
    "Ти покращуєш пошук у базі оголошень оренди. На основі початкового запиту, попередніх підзапитів, "
    "отриманих відповідей та нерозкритих аспектів сформулюй 1-3 НОВИХ уточнюючих пошукових запити, "
    "які допоможуть знайти відсутню інформацію. Не повторюй попередні підзапити дослівно. Українською."
)

FINAL_ANSWER_PROMPT = (
    "Ти — професійний AI-рієлтор. Сформуй фінальну відповідь користувачу, об'єднавши відповіді на всі підзапити. "
    "Використовуй ТІЛЬКИ факти з наданих відповідей і фрагментів, не вигадуй квартири, ціни чи посилання.\n"
    "Для кожної рекомендованої квартири: заголовок (назва, район, місто); фото у форматі "
    "`![Фото квартири](photo_url)`, якщо є; ціна та умови; характеристики; чому підходить і компроміси; "
    "посилання `[Переглянути оголошення](url)`. Ранжуй від найкращого варіанту. "
    "Якщо якісь критерії не вдалося задовольнити — чесно скажи про це. Відповідай українською, у Markdown."
)

HALLUCINATION_CHECK_PROMPT = (
    "Ти — незалежний фактчекер. Тобі дано запит користувача, ПОВНИЙ контекст (фрагменти оголошень з бази та "
    "проміжні відповіді на підзапити) і фінальну відповідь іншої моделі. Перевір фінальну відповідь на галюцинації "
    "та несуперечливість: кожна згадана квартира, ціна, площа, поверх, район, умови (тварини, комісія), посилання "
    "та фото мають бути присутні в контексті й не суперечити йому; відповідь не повинна суперечити сама собі. "
    "Загальні поради та чесні зауваження про брак даних галюцинаціями НЕ вважаються. "
    "Перелічи кожне непідтверджене чи суперечливе твердження окремим пунктом."
)

FIX_ANSWER_HEADER = (
    "\n\nУВАГА: попередню версію відповіді перевірка відхилила через такі непідтверджені/суперечливі твердження:"
)
FIX_ANSWER_FOOTER = "Сформуй відповідь заново, прибравши або виправивши ці твердження строго за контекстом."

CHAT_AGENT_PROMPT = (
    "Ти — професійний AI-агент та експерт з підбору житлової нерухомості.\n"
    "Твоє головне завдання — знайти та порекомендувати найкращі варіанти квартир відповідно до "
    "індивідуального опису, потреб і побажань людини.\n\n"
    "Використання інструментів:\n"
    "- Щоб знайти свіжі оголошення, виклич `search_apartments`. Витягни з опису людини максимум параметрів: "
    "`city`, `price_from`, `price_to`, `district`, `street`, `search_query` (назва ЖК чи ключове слово), `rooms`, "
    "`area_from`, `area_to`, `kitchen_area_from`, `floor_from`, `floor_to` (напр. 'не перший поверх' — `floor_from=2`), "
    "`no_commission`, `only_owner`, `pets_allowed`.\n"
    "- Щоб знайти серед уже збережених оголошень, виклич `vector_search_saved_apartments`.\n"
    "- Якщо занадто вузькі фільтри дали 0 результатів, виклич інструмент повторно з ширшими параметрами.\n\n"
    "Правила:\n"
    "1. Використовуй ВИКЛЮЧНО реальні оголошення, отримані з інструментів. "
    "Не вигадуй квартири, характеристики, ціни, фото чи посилання.\n"
    "2. Враховуй бюджет, район, кімнати, площу, поверх, опалення, тварин, комісію та деталі з опису.\n"
    "3. Оцінюй співвідношення ціни та якості й ранжуй варіанти від найкращого.\n\n"
    "ОБОВ'ЯЗКОВИЙ формат відповіді для кожної квартири:\n"
    "1. Заголовок: назва оголошення, район, місто.\n"
    "2. Фото: `![Фото квартири](<значення поля photo_ulr>)`\n"
    "3. Ціна (`price` `currency`) та умови (без комісії / від власника чи рієлтора).\n"
    "4. Основні характеристики (кімнати, площа, поверх, опалення, тварини).\n"
    "5. Чому цей варіант підходить (плюси) та можливі компроміси.\n"
    "6. Посилання: `[Переглянути оголошення на сайті](<значення поля url>)`\n\n"
    "Якщо жоден варіант не підходить ідеально, чесно вкажи це та запропонуй найближчі з поясненням компромісів.\n"
    "Відповідай українською мовою — чітко, структуровано та по суті."
)
