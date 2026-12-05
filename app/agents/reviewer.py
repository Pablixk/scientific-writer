from __future__ import annotations

from app.graph.state import ResearchState
from app.models import Critique, IterationRecord
from app.paper.manuscript import claim_stats, render_manuscript
from app.runtime import Runtime


def _fmt(c: Critique | None) -> str:
    if c is None:
        return ""
    lines = [f"- {i}" for i in c.issues[:10]]
    return f"<report critic=\"{c.critic}\" score=\"{c.score}\">\n" + "\n".join(lines) + "\n</report>"


def should_accept(state: ResearchState, rt: Runtime) -> bool:
    """Quality gate applied in code, independent of what the LLM reviewer decided."""
    stats = claim_stats(state)
    return (
        state.review is not None
        and state.review.overall >= rt.settings.accept_score
        and stats.contradicted == 0
        and stats.supported_ratio >= rt.settings.min_supported_ratio
    )


async def reviewer(state: ResearchState, rt: Runtime) -> dict:
    stats = claim_stats(state)
    content = (
        f"<research_question>\n{state.research_question}\n</research_question>\n\n"
        f"<manuscript>\n{render_manuscript(state)}\n</manuscript>\n\n"
        f"<critic_reports>\n"
        + "\n".join(_fmt(c) for c in (state.logic_critique, state.methodology_critique, state.citation_critique))
        + "\n</critic_reports>\n\n"
        f"<claim_verification total=\"{stats.total}\" supported=\"{stats.supported}\" "
        f"contradicted=\"{stats.contradicted}\" insufficient_evidence=\"{stats.insufficient}\" />"
    )
    review = await rt.judges.get("reviewer").evaluate(content)
    iteration = state.iteration + 1
    updated = state.model_copy(update={"review": review, "iteration": iteration})

    stop_reason = None
    if should_accept(updated, rt):
        stop_reason = "accepted"
    elif iteration >= rt.settings.max_iterations:
        stop_reason = "max_iterations"

    record = IterationRecord(
        iteration=iteration, overall=review.overall, decision=review.decision,
        claims_total=stats.total, claims_supported=stats.supported,
        claims_contradicted=stats.contradicted, claims_insufficient=stats.insufficient,
        tokens_used=rt.budget.used,
    )
    return {"review": review, "iteration": iteration, "history": [record], "stop_reason": stop_reason}
