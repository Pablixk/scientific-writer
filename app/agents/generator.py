from __future__ import annotations

import asyncio

from app.graph.state import ResearchState
from app.models import Section, SectionDraft
from app.paper.manuscript import format_papers, renumber_claims
from app.prompts_loader import load_prompt
from app.runtime import Runtime
from app.utils import gather_all


def _outline_text(state: ResearchState) -> str:
    return "\n".join(f"{i}. {s.title}: {s.goal}" for i, s in enumerate(state.sections, start=1))


async def generate(state: ResearchState, rt: Runtime) -> dict:
    """Write every planned section from the abstracts of its assigned papers."""
    papers = {p.id: p for p in state.papers}
    sem = asyncio.Semaphore(rt.settings.llm_concurrency)
    system = load_prompt("writer", language=rt.settings.output_language)

    async def write(section: Section) -> SectionDraft:
        user = (
            f"<research_question>\n{state.research_question}\n</research_question>\n\n"
            f"<manuscript_title>{state.title}</manuscript_title>\n"
            f"<outline>\n{_outline_text(state)}\n</outline>\n\n"
            f"<current_section title=\"{section.title}\">\n{section.goal}\n</current_section>\n\n"
            f"<papers>\n{format_papers([papers[i] for i in section.paper_ids if i in papers])}\n</papers>"
        )
        async with sem:
            return await rt.generator.complete_json(
                system, user, SectionDraft,
                temperature=rt.settings.llm_temperature, json_mode=rt.settings.llm_json_mode,
            )

    drafts = await gather_all([write(s) for s in state.sections])
    numbered = renumber_claims([d.claims for d in drafts])
    sections = [
        s.model_copy(update={"markdown": d.markdown, "claims": claims})
        for s, d, claims in zip(state.sections, drafts, numbered, strict=True)
    ]
    return {"sections": sections}
