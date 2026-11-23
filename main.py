"""Точка входу FastAPI-застосунку AI-агента з нерухомості.

Створює застосунок ``app``, монтує статичні файли фронтенду за шляхом ``/frontend``, підключає
роутер з ендпоінтами API та за прямого запуску стартує сервер uvicorn на ``127.0.0.1:8000``.
"""
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import uvicorn

from backend.router import router

app = FastAPI(title="AI Real Estate Agent")

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")
app.include_router(router)


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
