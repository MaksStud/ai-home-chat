# AI Real Estate Agent

[English version](README.md)

ШІ-агент для пошуку оренди квартир у різних містах. Збирає оголошення з підключених сайтів (наразі OLX), зберігає їх у MongoDB з векторним індексом і відповідає на запити природною мовою (RAG + LangGraph).

## Можливості

- **Конвеєр LangGraph** (`POST /graph/ask`) — основний шлях: чат у веб-інтерфейсі надсилає кожне повідомлення сюди. Розбиває запит на підзапити, підтягує свіжі дані, запускає паралельні RAG-ланцюжки, оцінює відповідь суддею з уточненням у циклі та перевіряє на галюцинації.
- **Агент з інструментами** (`POST /ask`) — простіший LangChain-агент, що шукає свіжі оголошення на підключених сайтах і серед збережених у базі. Веб-інтерфейс його не використовує, доступний лише через API.
- **Векторний пошук** (`POST /vector-search`) — пошук оголошень за змістом.
- **Веб-інтерфейс** — сторінка `/` (`frontend/`).
- Кожен запуск графа записується у MongoDB.

## Стек

Python, FastAPI, LangChain / LangGraph, MongoDB Atlas Local (vector search), Ollama (ембединги `nomic-embed-text` та, опційно, LLM), Gemini (опційно).

## Структура

```
agent/service/graph/     граф LangGraph (builder, state, schemas)
agent/service/llm/       чат-агент, інструменти, фабрика моделей
agent/service/scrapers/  парсери сайтів оголошень (наразі OLX)
agent/service/storage/   MongoDB + векторний пошук
backend/                 роути та схеми FastAPI
core/                    налаштування, константи та промпти
frontend/                веб-інтерфейс
data/raw_html/           збережені сторінки оголошень
main.py                  точка входу
```

## Запуск через Docker

Є два compose-файли (використовують однакові контейнери MongoDB та Ollama, тож не запускайте їх одночасно):

**1. Усе локально на Ollama** (`qwen2.5:14b` + суддя `llama3.1:8b`; бажана NVIDIA GPU, інакше закоментуйте блок `deploy` в `docker-compose.yml`):

```bash
docker compose up --build
```

**2. Gemini + Ollama лише для ембедингів:**

```bash
cp .env.example .env   # вкажіть GOOGLE_API_KEY (https://aistudio.google.com/apikey)
docker compose -f docker-compose.gemini.yml up --build
```

Перший запуск завантажує моделі Ollama, це може тривати кілька хвилин. Застосунок: http://localhost:8000.

## Локальний запуск

Потрібні запущені MongoDB (Atlas Local) та Ollama.

```bash
pip install -r requirements.txt
python main.py
```

## Налаштування (змінні середовища)

| Змінна | За замовчуванням | Опис |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | Провайдер генератора: `ollama` або `gemini` |
| `JUDGE_PROVIDER` | `ollama` | Провайдер судді (має бути іншою моделлю, ніж генератор) |
| `GOOGLE_API_KEY` | — | Ключ Gemini |
| `GEMINI_MODEL` / `GEMINI_JUDGE_MODEL` | див. `core/settings.py` | Моделі Gemini |
| `OLLAMA_MODEL` / `OLLAMA_JUDGE_MODEL` | `qwen2.5:14b` / `llama3.1:8b` | Моделі Ollama |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Адреса Ollama |
| `OLLAMA_NUM_CTX` | `8192` | Розмір контексту |
| `MONGO_URI` | `mongodb://localhost:27017/?directConnection=true` | Підключення до MongoDB |
| `GRAPH_MIN_SCORE` | `75` | Мінімальна оцінка відповіді (0–100) |
| `GRAPH_MAX_ITERATIONS` | `3` | Максимум ітерацій уточнення |
| `HALLUCINATION_MAX_RETRIES` | `1` | Спроби виправлення галюцинацій |

## API

Усі ендпоінти, крім `GET /`, — `POST`.

| Ендпоінт | Призначення |
|---|---|
| `/graph/ask` | Основний шлях чату, використовується веб-інтерфейсом (`query`, `fetch_fresh`, `min_score`, `max_iterations`) |
| `/ask` | Простий агент з інструментами, лише API (`query`) |
| `/reset` | Очистити історію діалогу агента `/ask` |
| `/vector-search` | Векторний пошук (`query`, `top_k`) |

Інтерактивна документація: http://localhost:8000/docs.
