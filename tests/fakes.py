from __future__ import annotations

import json
from collections.abc import Callable

import httpx

from app.config import Settings
from app.llm.budget import TokenBudget
from app.llm.client import Endpoint, LLMClient, LLMFactory, LLMResponse
from app.retrieval.cache import SQLiteCache
from app.retrieval.openalex import OpenAlexClient

Responder = Callable[[str, str], str]  # (system, user) -> raw model text


class FakeLLM(LLMClient):
    def __init__(self, model: str, budget: TokenBudget, responder: Responder, *, max_completion_cap: int = 4000,
                 usage: tuple[int, int] | None = None) -> None:
        super().__init__(model, budget, max_completion_cap)
        self.responder = responder
        self.usage = usage
        self.finish_reason: str | None = None
        self.calls: list[tuple[str, str]] = []

    async def _send(self, system, user, *, max_tokens, temperature, json_mode):
        self.calls.append((system, user))
        out = self.responder(system, user)
        if isinstance(out, LLMResponse):  # lets a test script a per-call finish_reason
            return out
        p, c = self.usage or (None, None)
        return LLMResponse(out, p, c, self.finish_reason)


def make_factory(responder: Responder, usage: tuple[int, int] | None = None) -> type[LLMFactory]:
    class FakeFactory(LLMFactory):
        def _make_client(self, ep: Endpoint) -> LLMClient:
            return FakeLLM(ep.model, self.budget, responder,
                           max_completion_cap=self.settings.max_completion_tokens_per_call, usage=usage)

    return FakeFactory


def make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, llm_api_key="test", **overrides)


def inverted(text: str) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for i, word in enumerate(text.split()):
        index.setdefault(word, []).append(i)
    return index


def work(n: int, abstract: str | None) -> dict:
    return {
        "id": f"https://openalex.org/W{n}",
        "doi": f"https://doi.org/10.1/{n}",
        "display_name": f"Paper number {n}",
        "publication_year": 2020 + n,
        "authorships": [{"author": {"display_name": f"Author {n}"}}],
        "abstract_inverted_index": inverted(abstract) if abstract else None,
        "primary_location": {"landing_page_url": f"https://example.org/{n}"},
        "cited_by_count": n,
    }


def make_openalex(works: list[dict], *, cache: SQLiteCache | None = None):
    """OpenAlexClient on a mock transport; returns (client, request_log)."""
    log: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        log.append(request)
        return httpx.Response(200, json={"results": works})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAlexClient(cache or SQLiteCache(":memory:"), http=http, backoff_s=0), log


def jdump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
