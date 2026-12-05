from __future__ import annotations

import logging

from app.graph.state import ResearchState
from app.llm.client import LLMOutputError
from app.models import Critique
from app.paper.manuscript import render_manuscript
from app.runtime import Runtime

logger = logging.getLogger(__name__)


async def _run_judge(name: str, state: ResearchState, rt: Runtime) -> Critique:
    content = (
        f"<research_question>\n{state.research_question}\n</research_question>\n\n"
        f"<manuscript>\n{render_manuscript(state)}\n</manuscript>"
    )
    critique = await rt.judges.get(name).evaluate(content)
    return critique.model_copy(update={"critic": name})  # never trust the model for identity


async def _critic_update(name: str, field: str, state: ResearchState, rt: Runtime) -> dict:
    """A critic that cannot produce valid output (e.g. cut off by the token limit) must not end the
    run: the manuscript is already written and verified. Its feedback is simply missing this round;
    the reviewer and refiner both handle a missing critique. BudgetExceeded still propagates."""
    try:
        return {field: await _run_judge(name, state, rt)}
    except LLMOutputError as exc:
        logger.warning("critic %r failed, continuing without its feedback: %s", name, exc)
        return {field: None,
                "warnings": [f"iteration {state.iteration}: critic '{name}' produced no valid output "
                             f"and was skipped ({str(exc)[:160]})"]}


async def logic_critic(state: ResearchState, rt: Runtime) -> dict:
    return await _critic_update("logic", "logic_critique", state, rt)


async def methodology_critic(state: ResearchState, rt: Runtime) -> dict:
    return await _critic_update("methodology", "methodology_critique", state, rt)
