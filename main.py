import logging

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.router import router
from core.constants import FRONTEND_DIR

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

app: FastAPI = FastAPI(title="AI Real Estate Agent")
app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")
app.include_router(router)


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
