from app.config import Settings, references_heading_for
from app.paper.manuscript import render_manuscript
from app.prompts_loader import PROMPTS_DIR, load_prompt
from app.runtime import build_runtime
from app.service import run_research
from tests.fakes import make_factory, make_openalex, make_settings, work
from tests.test_workflow import ABSTRACT_1, ABSTRACT_2, scripted_llm


def test_output_language_comes_from_env(monkeypatch):
    monkeypatch.setenv("OUTPUT_LANGUAGE", "Russian")
    assert Settings(_env_file=None).output_language == "Russian"
    assert Settings(_env_file=None, output_language="English").output_language == "English"


def test_references_heading_follows_language_with_override():
    assert references_heading_for(make_settings()) == "References"
    assert references_heading_for(make_settings(output_language="Russian")) == "Список литературы"
    assert references_heading_for(make_settings(output_language="ru")) == "Список литературы"
    assert references_heading_for(make_settings(output_language="Klingon")) == "References"
    assert references_heading_for(make_settings(output_language="Russian", references_heading="Литература")) == "Литература"


def test_placeholder_is_replaced_in_every_language_aware_prompt():
    language_aware = ["planner", "writer", "refiner", "logic_critic", "methodology_critic", "reviewer", "verifier"]
    for name in language_aware:
        raw = (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")
        assert "{{OUTPUT_LANGUAGE}}" in raw, name
        rendered = load_prompt(name, language="Russian")
        assert "{{" not in rendered and "Russian" in rendered, name
    # search queries must stay English for OpenAlex regardless of the output language
    assert "{{OUTPUT_LANGUAGE}}" not in (PROMPTS_DIR / "search_queries.md").read_text(encoding="utf-8")


async def test_language_reaches_all_llm_calls_and_the_paper():
    systems: list[str] = []
    base = scripted_llm([])

    def spy(system: str, user: str) -> str:
        systems.append(system)
        return base(system, user)

    settings = make_settings(output_language="Russian", max_iterations=3)
    openalex, _ = make_openalex([work(1, ABSTRACT_1), work(2, ABSTRACT_2)])
    rt = build_runtime(settings, openalex, factory_cls=make_factory(spy))
    state = await run_research("Как адаптивные learning rates влияют на grokking?", rt)

    def prompts_for(marker: str) -> list[str]:
        return [s for s in systems if marker in s]

    for marker in ("research planner", "scientific writer", "scientific editor", "LOGIC critic",
                   "METHODOLOGY critic", "verify ONE claim", "final REVIEWER"):
        found = prompts_for(marker)
        assert found, marker
        assert all("Russian" in s and "{{" not in s for s in found), marker
    assert all("Russian" not in s for s in prompts_for("keyword search over titles"))

    paper = render_manuscript(state, references_heading=references_heading_for(settings))
    assert "## Список литературы" in paper and "## References" not in paper
