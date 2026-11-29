# AI Real Estate Agent

[Українська версія](README.uk.md)

An AI agent for finding apartment rentals in different cities. It collects listings from connected sites (currently OLX), stores them in MongoDB with a vector index, and answers natural-language queries (RAG + LangGraph).

## Features

- **LangGraph pipeline** (`POST /graph/ask`) — the main path: the web interface chat sends every message here. It splits the query into sub-queries, fetches fresh data, runs parallel RAG chains, has a judge score the answer and refines it in a loop, and checks for hallucinations.
- **Tool-calling agent** (`POST /ask`) — a simpler LangChain agent with tools that searches for fresh listings on connected sites and among those stored in the database. Not used by the web interface; available via the API only.
- **Vector search** (`POST /vector-search`) — semantic search over listings.
- **Web interface** — page at `/` (`frontend/`).
- Every graph run is saved to MongoDB.

## Stack

Python, FastAPI, LangChain / LangGraph, MongoDB Atlas Local (vector search), Ollama (`nomic-embed-text` embeddings and, optionally, the LLM), Gemini (optional).

## Structure

```
agent/service/graph/     LangGraph pipeline (builder, state, schemas)
agent/service/llm/       chat agent, tools, model factory
agent/service/scrapers/  listing site parsers (currently OLX)
agent/service/storage/   MongoDB + vector search
backend/                 FastAPI routes and schemas
core/                    settings, constants and prompts
frontend/                web interface
data/raw_html/           saved listing pages
main.py                  entry point
```

## Running with Docker

There are two compose files (they use the same MongoDB and Ollama containers, so do not run them at the same time):

**1. Fully local on Ollama** (`qwen2.5:14b` + judge `llama3.1:8b`; an NVIDIA GPU is recommended, otherwise comment out the `deploy` block in `docker-compose.yml`):

```bash
docker compose up --build
```

**2. Gemini + Ollama for embeddings only:**

```bash
cp .env.example .env   # set GOOGLE_API_KEY (https://aistudio.google.com/apikey)
docker compose -f docker-compose.gemini.yml up --build
```

The first run downloads the Ollama models, which may take a few minutes. The app is available at http://localhost:8000.

## Running locally

Requires running MongoDB (Atlas Local) and Ollama.

```bash
pip install -r requirements.txt
python main.py
```

## Configuration (environment variables)

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | Generator provider: `ollama` or `gemini` |
| `JUDGE_PROVIDER` | `ollama` | Judge provider (must be a different model than the generator) |
| `GOOGLE_API_KEY` | — | Gemini API key |
| `GEMINI_MODEL` / `GEMINI_JUDGE_MODEL` | see `core/settings.py` | Gemini models |
| `OLLAMA_MODEL` / `OLLAMA_JUDGE_MODEL` | `qwen2.5:14b` / `llama3.1:8b` | Ollama models |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama address |
| `OLLAMA_NUM_CTX` | `8192` | Context size |
| `MONGO_URI` | `mongodb://localhost:27017/?directConnection=true` | MongoDB connection |
| `GRAPH_MIN_SCORE` | `75` | Minimum answer score (0–100) |
| `GRAPH_MAX_ITERATIONS` | `3` | Maximum refinement iterations |
| `HALLUCINATION_MAX_RETRIES` | `1` | Hallucination-fix attempts |

## API

All endpoints except `GET /` are `POST`.

| Endpoint | Purpose |
|---|---|
| `/graph/ask` | Main chat path, used by the web interface (`query`, `fetch_fresh`, `min_score`, `max_iterations`) |
| `/ask` | Simple tool-calling agent, API only (`query`) |
| `/reset` | Clear the `/ask` agent's chat history |
| `/vector-search` | Vector search (`query`, `top_k`) |

Interactive docs: http://localhost:8000/docs.
