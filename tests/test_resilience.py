"""Regression tests for the second real-model failure: one section hit the token limit in `refine`
and the whole step (and run) was lost; plus switching thinking off via extra_body."""
from types import SimpleNamespace

from app.config import JudgeOverride, Settings
from app.llm.budget import TokenBudget
from app.llm.client import LLMFactory, LLMResponse, OpenAICompatibleClient
from app.paper.manuscript import render_report
from app.runtime import build_runtime
from app.service import run_research
from tests.fakes import make_factory, make_openalex, make_settings, work
from tests.test_workflow import ABSTRACT_1, ABSTRACT_2, BAD_CLAIM, scripted_llm


async def test_section_that_hits_token_limit_keeps_previous_text_and_run_continues():
    base = scripted_llm([])

    def responder(system: str, user: str):
        if "scientific editor" in system and 'title="Synthesis"' in user:
            return LLMResponse("", None, None, "length")  # thinking ate the whole limit
        return base(system, user)

    settings = make_settings(max_iterations=3)
    openalex, _ = make_openalex([work(1, ABSTRACT_1), work(2, ABSTRACT_2)])
    rt = build_runtime(settings, openalex, factory_cls=make_factory(responder))
    state = await run_research("How do adaptive learning rates affect grokking?", rt)

    assert not (state.stop_reason or "").startswith("error"), state.stop_reason
    assert state.stop_reason == "max_iterations"  # kept going through all review rounds
    intro, synthesis = state.sections
    assert BAD_CLAIM not in [c.text for c in intro.claims]  # refined section was fixed
    assert BAD_CLAIM in [c.text for c in synthesis.claims]  # failed section kept its old text
    assert len({c.id for s in state.sections for c in s.claims}) == sum(len(s.claims) for s in state.sections)
    assert state.warnings and "Synthesis" in state.warnings[0]
    assert "## Warnings" in render_report(state)


async def test_run_fails_only_if_no_section_could_be_refined():
    base = scripted_llm([])

    def responder(system: str, user: str):
        if "scientific editor" in system:
            return LLMResponse("", None, None, "length")
        return base(system, user)

    openalex, _ = make_openalex([work(1, ABSTRACT_1), work(2, ABSTRACT_2)])
    rt = build_runtime(make_settings(max_iterations=3), openalex, factory_cls=make_factory(responder))
    state = await run_research("How do adaptive learning rates affect grokking?", rt)
    assert state.stop_reason.startswith("error: refine")
    assert state.sections  # the last good draft is still there


# ---- extra_body (e.g. disabling thinking) ------------------------------------------------------

THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def test_extra_body_is_read_from_env_as_json(monkeypatch):
    monkeypatch.setenv("LLM_EXTRA_BODY", '{"chat_template_kwargs": {"enable_thinking": false}}')
    assert Settings(_env_file=None).llm_extra_body == THINKING_OFF


def test_judges_inherit_extra_body_only_on_the_same_endpoint():
    s = make_settings(llm_base_url="http://a/v1", llm_extra_body=THINKING_OFF,
                      judges={"logic": JudgeOverride(base_url="http://b/v1", model="lm", api_key="lk"),
                              "reviewer": JudgeOverride(base_url="http://b/v1", model="rm", api_key="rk",
                                                        extra_body={"x": 1})})
    f = LLMFactory(s, TokenBudget(1000))
    assert f.generator_endpoint().extra_body == THINKING_OFF
    assert f.judge_endpoint("verifier").extra_body == THINKING_OFF  # same endpoint -> inherited
    assert f.judge_endpoint("logic").extra_body == {}               # other provider -> not leaked
    assert f.judge_endpoint("reviewer").extra_body == {"x": 1}      # explicit override wins


async def test_extra_body_is_sent_with_the_request():
    sent: dict = {}

    async def fake_create(**kwargs):
        sent.update(kwargs)
        msg = SimpleNamespace(content='{"a": 1}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)

    def client(extra_body):
        c = OpenAICompatibleClient(base_url="http://x/v1", api_key="k", model="m", budget=TokenBudget(100_000),
                                   max_completion_cap=100, extra_body=extra_body)
        c._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        return c

    await client(THINKING_OFF).complete("s", "u")
    assert sent["extra_body"] == THINKING_OFF and sent["max_tokens"] == 100
    sent.clear()
    await client(None).complete("s", "u")
    assert "extra_body" not in sent


# ---- critics must not take the run down ---------------------------------------------------------

async def test_critic_cut_off_by_token_limit_is_skipped_and_run_continues():
    base = scripted_llm([])

    def responder(system: str, user: str):
        if "LOGIC critic" in system:
            return LLMResponse("", None, None, "length")  # a thinking model ran out of tokens
        return base(system, user)

    openalex, _ = make_openalex([work(1, ABSTRACT_1), work(2, ABSTRACT_2)])
    rt = build_runtime(make_settings(max_iterations=3), openalex, factory_cls=make_factory(responder))
    state = await run_research("How do adaptive learning rates affect grokking?", rt)

    assert state.stop_reason == "accepted", state.stop_reason  # review still happened and decided
    assert state.iteration >= 1 and state.review is not None
    assert state.logic_critique is None and state.methodology_critique is not None
    assert any("critic 'logic'" in w for w in state.warnings)


def test_startup_summary_shows_effective_settings_but_no_secrets():
    from app.config import describe_settings
    s = Settings(_env_file=None, llm_api_key="sk-very-secret", llm_model="m1", judge_model="j1",
                 max_completion_tokens_per_call=16000, llm_extra_body=THINKING_OFF)
    text = describe_settings(s)
    assert "model=m1" in text and "judges=j1" in text and "max_completion_per_call=16000" in text
    assert "extra_body=set" in text and "openalex_key=MISSING" in text
    assert "sk-very-secret" not in text
