"""Regression tests for the failure seen with a real model: SectionDraft answers without `markdown`,
`claim` instead of `text`, and empty / cut-off answers."""
import pytest

from app.llm.budget import TokenBudget
from app.llm.client import LLMOutputError
from app.llm.schema import json_skeleton, output_format_instructions
from app.models import ClaimDraft, Outline, Review, SectionDraft
from tests.fakes import FakeLLM, jdump


def test_every_call_gets_exact_key_names_in_the_system_prompt():
    text = output_format_instructions(SectionDraft)
    for key in ('"markdown"', '"claims"', '"text"', '"paper_ids"'):
        assert key in text
    assert "Required top-level keys: `markdown`" in text
    outline = json_skeleton(Outline)
    assert '"sections"' in outline and '"goal"' in outline  # nested models are expanded, no $ref
    assert "$ref" not in outline
    assert "accept | revise | reject" in json_skeleton(Review)


async def test_complete_json_appends_format_for_generator_calls_too():
    llm = FakeLLM("m", TokenBudget(1_000_000), lambda s, u: jdump({"markdown": "t [P001]", "claims": []}))
    await llm.complete_json("WRITER PROMPT", "user", SectionDraft)
    system, _ = llm.calls[0]
    assert system.startswith("WRITER PROMPT") and '"markdown"' in system


def test_common_key_name_slips_are_accepted():
    d = SectionDraft.model_validate_json(jdump({
        "text": "Body [P001].",
        "claims": [{"claim": "Fact one.", "papers": ["P001"]}, {"statement": "Fact two.", "citations": ["P002"]}],
    }))
    assert d.markdown == "Body [P001]."
    assert [(c.text, c.paper_ids) for c in d.claims] == [("Fact one.", ["P001"]), ("Fact two.", ["P002"])]
    assert ClaimDraft(text="x").paper_ids == []  # construction by canonical name still works


async def test_repair_prompt_names_the_concrete_error_and_shows_previous_answer():
    answers = iter([jdump({"claims": []}), jdump({"markdown": "ok", "claims": []})])
    llm = FakeLLM("m", TokenBudget(1_000_000), lambda s, u: next(answers))
    out = await llm.complete_json("s", "user text", SectionDraft)
    assert out.markdown == "ok" and len(llm.calls) == 2
    repair = llm.calls[1][1]
    assert repair.startswith("user text") and "markdown: Field required" in repair
    assert '"claims"' in repair  # previous answer is echoed back


async def test_truncated_answer_fails_fast_with_actionable_hint():
    llm = FakeLLM("thinker", TokenBudget(1_000_000), lambda s, u: "")
    llm.finish_reason = "length"
    with pytest.raises(LLMOutputError, match="MAX_COMPLETION_TOKENS_PER_CALL"):
        await llm.complete_json("s", "u", SectionDraft)
    assert len(llm.calls) == 1  # no pointless retries with the same limit


async def test_empty_answer_is_retried_then_reported():
    llm = FakeLLM("m", TokenBudget(1_000_000), lambda s, u: "")
    with pytest.raises(LLMOutputError, match="no JSON object"):
        await llm.complete_json("s", "u", SectionDraft)
    assert len(llm.calls) == 3
