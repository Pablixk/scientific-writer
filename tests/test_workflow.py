"""End-to-end run of the LangGraph workflow with a scripted fake LLM and a mocked OpenAlex."""
import re

from app.llm.client import LLMFactory
from app.paper.manuscript import claim_stats, render_manuscript, render_report
from app.runtime import build_runtime
from app.service import run_research
from tests.fakes import jdump, make_factory, make_openalex, make_settings, work

ABSTRACT_1 = ("We study grokking in small transformers. Adaptive learning rates accelerate grokking by roughly "
              "forty percent on modular arithmetic tasks, compared with a fixed schedule baseline.")
ABSTRACT_2 = ("We analyse weight decay and its effect on generalisation. Stronger weight decay delays the "
              "transition from memorisation to generalisation in algorithmic datasets.")
QUOTE_1 = "Adaptive learning rates accelerate grokking by roughly forty percent"

GOOD_CLAIM = "Adaptive learning rates accelerate grokking in small transformers."
BAD_CLAIM = "Adaptive learning rates always reduce the number of model parameters."


def scripted_llm(calls: list[str]):
    """Behaves like a model whose first draft has one fabricated claim that the refiner then removes."""

    def draft(include_bad: bool) -> str:
        text = f"Adaptive learning rates speed up grokking [P001]."
        claims = [{"text": GOOD_CLAIM, "paper_ids": ["P001"]}]
        if include_bad:
            text += " They also reduce the parameter count [P002]."
            claims.append({"text": BAD_CLAIM, "paper_ids": ["P002"]})
        return jdump({"markdown": text, "claims": claims})

    def responder(system: str, user: str) -> str:
        if "keyword search over titles" in system:
            calls.append("queries")
            return jdump({"queries": ["adaptive learning rate grokking"]})
        if "research planner" in system:
            calls.append("plan")
            return jdump({"title": "Adaptive learning rates and grokking", "sections": [
                {"title": "Introduction", "goal": "Motivate", "paper_ids": ["P001", "P002"]},
                {"title": "Synthesis", "goal": "Compare", "paper_ids": ["P001", "P002", "P999"]},
            ]})
        if "scientific writer" in system:
            calls.append("write")
            return draft(include_bad=True)
        if "scientific editor" in system:
            calls.append("refine")
            return draft(include_bad=False)
        if "LOGIC critic" in system:
            return jdump({"score": 7, "issues": ["minor"], "recommendations": ["tighten"]})
        if "METHODOLOGY critic" in system:
            return jdump({"score": 7, "issues": [], "recommendations": []})
        if "verify ONE claim" in system:
            if GOOD_CLAIM in user:
                return jdump({"verdict": "supported", "confidence": 0.95, "evidence_quote": QUOTE_1, "reason": "stated"})
            # a judge that hallucinates support with a quote that is not in the abstract
            return jdump({"verdict": "supported", "confidence": 0.99,
                          "evidence_quote": "reduces the number of parameters drastically", "reason": "trust me"})
        if "final REVIEWER" in system:
            calls.append("review")
            has_bad = BAD_CLAIM in user or "parameter count" in user
            return jdump({"novelty": 6, "technical_quality": 7, "clarity": 8, "reproducibility": 6,
                          "citation_quality": 5 if has_bad else 9, "overall": 6.0 if has_bad else 9.0,
                          "decision": "revise" if has_bad else "accept", "major_issues": ["unsupported claim"] if has_bad else []})
        raise AssertionError(f"unexpected prompt: {system[:60]}")

    return responder


def build(responder, **settings_kw):
    settings_kw.setdefault("max_iterations", 3)
    settings = make_settings(**settings_kw)
    openalex, log = make_openalex([work(1, ABSTRACT_1), work(2, ABSTRACT_2)])
    factory: type[LLMFactory] = make_factory(responder)
    return build_runtime(settings, openalex, factory_cls=factory), log


async def test_full_loop_fixes_unsupported_claim_and_accepts():
    calls: list[str] = []
    rt, _ = build(scripted_llm(calls))
    progress: list[str] = []
    state = await run_research("How do adaptive learning rates affect grokking?", rt,
                               lambda node, _s: progress.append(node))

    assert state.stop_reason == "accepted", state.stop_reason
    assert state.iteration == 2 and len(state.history) == 2
    # round 1: fabricated support was downgraded by the verifier, not accepted
    first = state.history[0]
    assert first.claims_supported == 2 and first.claims_insufficient == 2 and first.claims_contradicted == 0
    assert state.history[0].decision == "revise" and state.history[1].decision == "accept"
    # round 2: only the grounded claim is left and it is verified against the abstract
    stats = claim_stats(state)
    assert (stats.total, stats.supported, stats.insufficient) == (2, 2, 0)
    assert all(v.verdict == "supported" and v.evidence_quote for v in state.verifications)
    assert [p.id for p in state.papers] == ["P001", "P002"]
    assert "queries" in calls and calls.count("refine") == 2  # one refine call per section
    assert "refine" in progress and "review" in progress

    paper = render_manuscript(state)
    assert paper.startswith("# Adaptive learning rates and grokking")
    assert "[P001] Author 1 (2021). Paper number 1." in paper and "parameter count" not in paper
    report = render_report(state, rt.budget.snapshot())
    assert "supported" in report and "abstracts only" in report


async def test_unknown_paper_ids_from_planner_are_dropped_and_unknown_markers_reported():
    calls: list[str] = []
    base = scripted_llm(calls)

    def responder(system: str, user: str) -> str:
        if "scientific writer" in system:  # cites a paper that does not exist
            return jdump({"markdown": "Claim [P777].", "claims": [{"text": GOOD_CLAIM, "paper_ids": ["P777"]}]})
        if "scientific editor" in system:
            return jdump({"markdown": "Claim [P777].", "claims": [{"text": GOOD_CLAIM, "paper_ids": ["P777"]}]})
        return base(system, user)

    rt, _ = build(responder, max_iterations=1)
    state = await run_research("How do adaptive learning rates affect grokking?", rt)
    assert all("P999" not in s.paper_ids for s in state.sections)
    assert state.stop_reason == "max_iterations"
    assert any("never retrieved" in i for i in state.citation_critique.issues)
    assert claim_stats(state).supported == 0  # nothing can be "supported" by a non-existent paper


async def test_token_budget_stops_the_run_gracefully():
    calls: list[str] = []
    settings = make_settings(max_total_tokens_per_run=9_000, max_completion_tokens_per_call=1_000)
    openalex, _ = make_openalex([work(1, ABSTRACT_1), work(2, ABSTRACT_2)])
    factory = make_factory(scripted_llm(calls), usage=(1_000, 1_000))  # every call "costs" 2000 tokens
    rt = build_runtime(settings, openalex, factory_cls=factory)
    state = await run_research("How do adaptive learning rates affect grokking?", rt)
    assert state.stop_reason == "budget_exceeded"
    assert rt.budget.used <= rt.budget.max_total and rt.budget.reserved == 0


async def test_no_papers_found_ends_run_without_calling_writer():
    calls: list[str] = []
    settings = make_settings()
    openalex, _ = make_openalex([])
    rt = build_runtime(settings, openalex, factory_cls=make_factory(scripted_llm(calls)))
    state = await run_research("A question nobody has studied at all", rt)
    assert state.stop_reason == "no_papers"
    assert "plan" not in calls and "write" not in calls and "review" not in calls
    assert state.sections == []


async def test_openalex_cache_is_hit_on_repeated_runs():
    settings = make_settings(max_iterations=1)
    openalex, log = make_openalex([work(1, ABSTRACT_1), work(2, ABSTRACT_2)])
    for _ in range(2):
        rt = build_runtime(settings, openalex, factory_cls=make_factory(scripted_llm([])))
        await run_research("How do adaptive learning rates affect grokking?", rt)
    assert len(log) == 1 and openalex.cache_hits == 1


def test_citation_marker_regex_is_strict():
    from app.paper.manuscript import CITATION_MARKER
    assert CITATION_MARKER.findall("a [P001][P12] b [x] [P1x]") == ["P001", "P12"]
    assert re.compile(r"\[(P\d+)\]").pattern == CITATION_MARKER.pattern
