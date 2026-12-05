import pytest

from app.llm.budget import BudgetExceeded, TokenBudget
from app.llm.client import LLMOutputError
from app.models import Critique
from tests.fakes import FakeLLM, jdump


def test_reserve_blocks_calls_that_could_exceed_limit():
    b = TokenBudget(max_total=1000)
    r = b.reserve(300, 400)
    assert b.remaining == 300
    with pytest.raises(BudgetExceeded):
        b.reserve(200, 200)  # concurrent call would overshoot
    b.settle(r, 250, 100, 0, 0)
    assert b.used == 350 and b.reserved == 0 and b.remaining == 650


async def test_client_records_real_usage_and_caps_completion():
    b = TokenBudget(max_total=10_000)
    llm = FakeLLM("m", b, lambda s, u: "ok", max_completion_cap=500, usage=(120, 30))
    await llm.complete("sys", "user", max_tokens=100_000)
    assert (b.used_prompt, b.used_completion, b.calls) == (120, 30, 1)


async def test_client_refuses_call_over_budget_without_calling_model():
    b = TokenBudget(max_total=100)
    llm = FakeLLM("m", b, lambda s, u: "ok", max_completion_cap=4000)
    with pytest.raises(BudgetExceeded):
        await llm.complete("sys", "user")
    assert llm.calls == [] and b.used == 0


async def test_failed_call_releases_reservation():
    b = TokenBudget(max_total=10_000)

    def boom(s, u):
        raise RuntimeError("network")

    llm = FakeLLM("m", b, boom)
    with pytest.raises(RuntimeError):
        await llm.complete("s", "u")
    assert b.reserved == 0 and b.used == 0


async def test_complete_json_repairs_once_then_fails():
    b = TokenBudget(max_total=100_000)
    answers = iter(["not json", '```json\n' + jdump({"score": 7, "issues": []}) + '\n```'])
    llm = FakeLLM("m", b, lambda s, u: next(answers))
    out = await llm.complete_json("s", "u", Critique)
    assert out.score == 7 and len(llm.calls) == 2

    bad = FakeLLM("m", b, lambda s, u: jdump({"score": 99}))  # violates le=10 every time
    with pytest.raises(LLMOutputError, match="3 attempts"):
        await bad.complete_json("s", "u", Critique)
    assert len(bad.calls) == 3  # original + two repairs, no endless loop
