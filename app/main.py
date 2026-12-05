from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import Settings, describe_settings, get_settings
from app.retrieval.cache import SQLiteCache
from app.retrieval.openalex import OpenAlexClient


def make_openalex(settings: Settings) -> OpenAlexClient:
    cache = SQLiteCache(settings.openalex_cache_path, settings.openalex_cache_ttl_s)
    api_key = settings.openalex_api_key.get_secret_value() if settings.openalex_api_key else None
    if not api_key:
        logging.getLogger(__name__).warning(
            "OPENALEX_API_KEY is not set: OpenAlex allows only a very small keyless daily budget. "
            "Get a free key at https://openalex.org and put it into .env.")
    return OpenAlexClient(cache, api_key=api_key)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    logging.getLogger(__name__).info("settings: %s", describe_settings(settings))
    app.state.settings = settings
    app.state.openalex = make_openalex(settings)
    app.state.runs = {}
    yield
    await app.state.openalex.aclose()
    app.state.openalex.cache.close()


app = FastAPI(title="Scientific Writer", version="0.1.0", lifespan=lifespan)
app.include_router(router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
