from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any

import httpx

from app.models import Paper
from app.retrieval.cache import SQLiteCache

logger = logging.getLogger(__name__)

BASE_URL = "https://api.openalex.org"
SELECT = ("id,doi,display_name,publication_year,authorships,abstract_inverted_index,"
          "primary_location,cited_by_count")
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_AFTER_S = 30


class OpenAlexQuotaError(RuntimeError):
    """Daily budget exhausted (HTTP 429, reason=daily_budget). Retrying today is pointless."""


class OpenAlexAuthError(RuntimeError):
    """Key rejected or not yet activated (HTTP 401/403)."""


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """OpenAlex ships abstracts as {word: [positions]}; rebuild the plain text."""
    if not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for word, idxs in inverted_index.items():
        for i in idxs:
            positions[i] = word
    return " ".join(positions[i] for i in sorted(positions))


def _short_id(url: str | None) -> str:
    return (url or "").rsplit("/", 1)[-1]


def parse_work(work: dict[str, Any]) -> Paper:
    location = work.get("primary_location") or {}
    return Paper(
        id=_short_id(work.get("id")),
        openalex_id=_short_id(work.get("id")),
        title=work.get("display_name") or "",
        authors=[a["author"]["display_name"] for a in work.get("authorships", [])
                 if a.get("author", {}).get("display_name")],
        year=work.get("publication_year"),
        doi=work.get("doi"),
        abstract=reconstruct_abstract(work.get("abstract_inverted_index")),
        source_url=location.get("landing_page_url") or work.get("doi"),
        cited_by_count=work.get("cited_by_count") or 0,
    )


class OpenAlexClient:
    """Search OpenAlex with a persistent response cache.

    Authentication: since February 2026 OpenAlex uses (free) API keys; the old `mailto` "polite pool"
    is retired and the parameter is ignored. The key is sent as `Authorization: Bearer` (equivalent to
    `?api_key=`, but it stays out of URLs and logs). Without a key requests still work, but with a very
    small daily budget.

    Only successful (HTTP 200) responses are cached. The cache key covers the endpoint and the
    query parameters but NOT the credentials, so they never reach disk.
    """

    def __init__(self, cache: SQLiteCache, *, api_key: str | None = None,
                 http: httpx.AsyncClient | None = None, max_retries: int = 3,
                 backoff_s: float = 1.0) -> None:
        self.cache = cache
        self.api_key = api_key
        self._http = http or httpx.AsyncClient(timeout=30.0)
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.cache_hits = 0
        self.http_requests = 0

    async def search(self, query: str, *, limit: int = 20, from_year: int | None = None) -> list[Paper]:
        filters = ["has_abstract:true"]
        if from_year:
            filters.append(f"from_publication_date:{from_year}-01-01")
        params = {"search": query, "filter": ",".join(filters), "per-page": str(limit), "select": SELECT}
        data = await self._get_json("/works", params)
        papers = [parse_work(w) for w in data.get("results", [])]
        return [p for p in papers if p.title and p.abstract]

    async def _get_json(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        key = hashlib.sha256(json.dumps([path, sorted(params.items())]).encode()).hexdigest()
        cached = self.cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

        for attempt in range(self.max_retries + 1):
            self.http_requests += 1
            delay = self.backoff_s * 2**attempt
            try:
                resp = await self._http.get(BASE_URL + path, params=params, headers=headers)
            except httpx.TransportError as exc:
                if attempt == self.max_retries:
                    raise
                logger.warning("OpenAlex transport error (%s), retrying", exc)
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    self.cache.set(key, data)
                    return data
                self._raise_for_fatal(resp)
                if resp.status_code not in RETRY_STATUS or attempt == self.max_retries:
                    resp.raise_for_status()
                retry_after = resp.headers.get("Retry-After", "")
                if retry_after.isdigit():  # per-second rate limit: wait as the server asks (capped)
                    delay = min(int(retry_after), MAX_RETRY_AFTER_S)
                logger.warning("OpenAlex HTTP %s, retrying in %ss", resp.status_code, delay)
            await asyncio.sleep(delay)
        raise RuntimeError("unreachable")

    def _raise_for_fatal(self, resp: httpx.Response) -> None:
        """Errors that retrying cannot fix: fail fast with an actionable message."""
        if resp.status_code == 429 and "daily_budget" in resp.text:
            raise OpenAlexQuotaError(
                "OpenAlex daily budget is spent (resets at midnight UTC). Set OPENALEX_API_KEY "
                "(free key = 10x the keyless budget) or rely on the cache and try again tomorrow."
                if not self.api_key else
                "OpenAlex daily budget is spent (resets at midnight UTC); cached queries still work.")
        if resp.status_code in (401, 403):
            raise OpenAlexAuthError(
                f"OpenAlex rejected the API key (HTTP {resp.status_code}: {resp.text[:120]!r}). "
                "A new key must be activated via the email verification link.")

    async def aclose(self) -> None:
        await self._http.aclose()
