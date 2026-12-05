from pathlib import Path

import pytest

from app.config import JudgeOverride, Settings
from app.llm.budget import TokenBudget
from app.llm.judges import Judge, JudgeRegistry
from app.models import Critique
from app.runtime import build_default_judges, build_runtime
from tests.fakes import jdump, make_factory, make_openalex, make_settings


def test_each_judge_can_run_on_its_own_model_and_endpoint():
    s = make_settings(llm_model="gen-model", judge_model="judge-model",
                      judges={"logic": JudgeOverride(model="logic-model", base_url="http://localhost:1/v1",
                                                     api_key="logic-key")})
    f = make_factory(lambda a, b: "")(s, TokenBudget(1000))
    assert f.generator_endpoint().model == "gen-model"
    assert f.judge_endpoint("verifier").model == "judge-model"  # shared judge default
    assert f.judge_endpoint("logic").model == "logic-model"      # per-judge override
    assert f.judge_endpoint("logic").base_url == "http://localhost:1/v1"
    assert f.judge_endpoint("logic").api_key == "logic-key"      # own key for the other provider
    assert f.judge_endpoint("verifier").api_key == "test"        # same endpoint: generator key


def test_judges_fall_back_to_generator_model_by_default():
    s = make_settings(llm_model="gen-model")
    f = make_factory(lambda a, b: "")(s, TokenBudget(1000))
    assert f.judge_endpoint("reviewer").model == "gen-model"


def test_judge_overrides_come_from_nested_env_vars(monkeypatch):
    monkeypatch.setenv("JUDGES__LOGIC__MODEL", "env-logic-model")
    monkeypatch.setenv("JUDGES__REVIEWER__TEMPERATURE", "0.3")
    s = Settings(_env_file=None)
    assert s.judges["logic"].model == "env-logic-model"
    assert s.judges["reviewer"].temperature == 0.3


async def test_judge_uses_its_own_prompt_and_client(tmp_path: Path):
    prompt = tmp_path / "my_logic.md"
    prompt.write_text("CUSTOM LOGIC PROMPT", encoding="utf-8")
    s = make_settings(llm_model="gen", judge_model="jm",
                      judges={"logic": JudgeOverride(prompt_path=prompt, model="logic-m")})
    seen: dict[str, str] = {}

    def responder(system: str, user: str) -> str:
        seen["system"] = system
        return jdump({"score": 6, "issues": ["x"], "recommendations": []})

    factory = make_factory(responder)(s, TokenBudget(1_000_000))
    registry = build_default_judges(factory, s)
    out = await registry.get("logic").evaluate("manuscript")
    assert seen["system"].startswith("CUSTOM LOGIC PROMPT")
    assert "## Output format" in seen["system"] and '"score"' in seen["system"]  # exact keys are shown
    assert registry.get("logic").client.model == "logic-m"
    assert registry.get("methodology").client.model == "jm"
    assert out.score == 6
    assert not registry.get("verifier").system_prompt.startswith("CUSTOM")


async def test_custom_judge_can_be_registered_and_replaces_builtin():
    class Novelty(Judge[Critique]):
        name = "novelty"
        output_model = Critique

        async def evaluate(self, content: str) -> Critique:
            return Critique(critic="novelty", score=3)

    s = make_settings()
    registry = build_default_judges(make_factory(lambda a, b: "")(s, TokenBudget(1000)), s)
    registry.register(Novelty())
    assert "novelty" in registry.names()
    assert (await registry.get("novelty").evaluate("x")).score == 3
    with pytest.raises(KeyError, match="unknown judge"):
        registry.get("nope")


def test_build_runtime_wires_verifier_with_settings():
    openalex, _ = make_openalex([])
    s = make_settings(verifier_min_confidence=0.9, max_verifications_per_iteration=7,
                      max_total_tokens_per_run=12345)
    rt = build_runtime(s, openalex, factory_cls=make_factory(lambda a, b: ""))
    assert rt.verifier.min_confidence == 0.9 and rt.verifier.max_verifications == 7
    assert rt.budget.max_total == 12345


def test_every_judge_can_pick_its_own_model_including_the_verifier(monkeypatch):
    monkeypatch.setenv("JUDGES__VERIFIER__MODEL", "cheap-model")
    monkeypatch.setenv("JUDGES__VERIFIER__BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("JUDGES__VERIFIER__API_KEY", "ollama")
    s = Settings(_env_file=None, llm_api_key="gen-key", llm_model="gen-model")
    f = make_factory(lambda a, b: "")(s, TokenBudget(1000))
    v = f.judge_endpoint("verifier")
    assert (v.model, v.base_url, v.api_key) == ("cheap-model", "http://localhost:11434/v1", "ollama")
    assert f.judge_endpoint("reviewer").model == "gen-model"  # others untouched


def test_other_endpoint_without_own_model_or_key_is_rejected_at_startup():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as err:
        make_settings(llm_model="gen-model",
                      judges={"verifier": JudgeOverride(base_url="http://localhost:11434/v1")})
    text = str(err.value)
    assert "judge 'verifier'" in text and "JUDGES__VERIFIER__MODEL" in text and "JUDGES__VERIFIER__API_KEY" in text

    with pytest.raises(ValidationError, match="JUDGES__REVIEWER__MODEL"):  # only the key is given
        make_settings(judges={"reviewer": JudgeOverride(base_url="http://x/v1", api_key="k")})
    with pytest.raises(ValidationError, match="JUDGES__LOGIC__API_KEY"):  # only the model is given
        make_settings(judges={"logic": JudgeOverride(base_url="http://x/v1", model="m")})


def test_shared_judge_defaults_are_validated_the_same_way():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="judge 'methodology'"):
        make_settings(judge_base_url="http://x/v1")  # applies to all four judges, none has model/key
    ok = make_settings(judge_base_url="http://x/v1", judge_model="m", judge_api_key="k")
    f = make_factory(lambda a, b: "")(ok, TokenBudget(1000))
    assert {f.judge_endpoint(n).base_url for n in ("logic", "methodology", "verifier", "reviewer")} == {"http://x/v1"}
    # per-judge values beat shared ones; the one judge on the generator's endpoint needs nothing extra
    mixed = make_settings(judge_model="shared", judges={"reviewer": JudgeOverride(model="rev")})
    f = make_factory(lambda a, b: "")(mixed, TokenBudget(1000))
    assert f.judge_endpoint("reviewer").model == "rev" and f.judge_endpoint("logic").model == "shared"


def test_explicit_same_values_and_generator_endpoint_are_accepted():
    # explicitly repeating the generator's model on another endpoint is a deliberate choice, not an accident
    make_settings(llm_model="m", judges={"verifier": JudgeOverride(
        base_url="http://x/v1", model="m", api_key="k")})
    # same endpoint as the generator -> inheriting model and key is fine
    make_settings(llm_base_url="http://a/v1", judges={"reviewer": JudgeOverride(base_url="http://a/v1")})


def test_misspelled_judge_name_is_an_error_not_a_silent_noop(monkeypatch):
    import pytest
    from pydantic import ValidationError

    monkeypatch.setenv("JUDGES__REVIWER__MODEL", "x")
    with pytest.raises(ValidationError, match="unknown judge name"):
        Settings(_env_file=None)
