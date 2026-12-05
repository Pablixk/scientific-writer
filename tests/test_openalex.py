import httpx
import pytest

from app.retrieval.cache import SQLiteCache
from app.retrieval.openalex import (
    OpenAlexAuthError,
    OpenAlexClient,
    OpenAlexQuotaError,
    reconstruct_abstract,
)
from tests.fakes import make_openalex, work

ABSTRACT = "Adaptive learning rates accelerate grokking in small transformers on modular arithmetic."


def test_reconstruct_abstract_orders_words_by_position():
    assert reconstruct_abstract({"world": [1], "Hello": [0], "again": [2, 3]}) == "Hello world again again"
    assert reconstruct_abstract(None) == ""


async def test_search_parses_and_drops_papers_without_abstract():
    client, _ = make_openalex([work(1, ABSTRACT), work(2, None)])
    papers = await client.search("grokking")
    assert [p.openalex_id for p in papers] == ["W1"]
    assert papers[0].abstract == ABSTRACT
    assert papers[0].authors == ["Author 1"] and papers[0].year == 2021


async def test_second_identical_search_is_served_from_cache():
    client, log = make_openalex([work(1, ABSTRACT)])
    first = await client.search("grokking", limit=5)
    second = await client.search("grokking", limit=5)
    assert first == second
    assert len(log) == 1 and client.cache_hits == 1
    await client.search("another query", limit=5)  # different params -> new request
    assert len(log) == 2


async def test_api_key_goes_in_bearer_header_not_url_and_not_in_cache_key():
    cache = SQLiteCache(":memory:")
    a, log_a = make_openalex([work(1, ABSTRACT)], cache=cache)
    a.api_key = "secret-key-1"
    await a.search("grokking")
    assert log_a[0].headers["Authorization"] == "Bearer secret-key-1"
    assert "secret-key-1" not in str(log_a[0].url) and "api_key" not in log_a[0].url.params
    assert "mailto" not in log_a[0].url.params  # retired polite pool

    b, log_b = make_openalex([work(1, ABSTRACT)], cache=cache)  # other key, same cache
    b.api_key = "secret-key-2"
    await b.search("grokking")
    assert log_b == []  # cache hit despite a different key


async def test_keyless_requests_send_no_authorization_header():
    client, log = make_openalex([work(1, ABSTRACT)])
    await client.search("grokking")
    assert "Authorization" not in log[0].headers


def _client_with(handler, **kw):
    return OpenAlexClient(SQLiteCache(":memory:"), backoff_s=0,
                          http=httpx.AsyncClient(transport=httpx.MockTransport(handler)), **kw)


async def test_daily_budget_429_fails_fast_without_retries():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429, json={"reason": "daily_budget"})

    with pytest.raises(OpenAlexQuotaError, match="daily budget"):
        await _client_with(handler).search("q")
    assert calls["n"] == 1


async def test_per_second_429_is_retried_and_inactive_key_fails_fast():
    calls = {"n": 0}

    def rate_limited(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"reason": "rate_limit"})
        return httpx.Response(200, json={"results": [work(1, ABSTRACT)]})

    assert len(await _client_with(rate_limited).search("q")) == 1 and calls["n"] == 2

    inactive = _client_with(lambda r: httpx.Response(403, json={"code": "key_not_activated"}), api_key="k")
    with pytest.raises(OpenAlexAuthError, match="activated"):
        await inactive.search("q")


async def test_errors_are_retried_and_never_cached():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"results": [work(1, ABSTRACT)]})

    cache = SQLiteCache(":memory:")
    client = OpenAlexClient(cache, http=httpx.AsyncClient(transport=httpx.MockTransport(handler)), backoff_s=0)
    assert len(await client.search("q")) == 1
    assert calls["n"] == 3

    always_fail = OpenAlexClient(SQLiteCache(":memory:"), backoff_s=0, max_retries=1,
                                 http=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    with pytest.raises(httpx.HTTPStatusError):
        await always_fail.search("q")
    assert always_fail.cache.get("anything") is None


def test_cache_ttl_expiry():
    cache = SQLiteCache(":memory:", ttl_s=0)
    cache.set("k", {"a": 1})
    import time
    time.sleep(0.01)
    assert cache.get("k") is None
    cache.ttl_s = 3600
    assert cache.get("k") == {"a": 1}
