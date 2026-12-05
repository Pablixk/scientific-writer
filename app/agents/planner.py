from __future__ import annotations

from app.graph.state import ResearchState
from app.models import Outline, Section
from app.paper.manuscript import format_papers
from app.prompts_loader import load_prompt
from app.runtime import Runtime

FALLBACK_PAPERS_PER_SECTION = 6


async def plan(state: ResearchState, rt: Runtime) -> dict:
    user = (
        f"<research_question>\n{state.research_question}\n</research_question>\n\n"
        f"<papers>\n{format_papers(state.papers, max_abstract_chars=500)}\n</papers>"
    )
    outline = await rt.generator.complete_json(
        load_prompt("planner", language=rt.settings.output_language), user, Outline,
        temperature=rt.settings.llm_temperature, json_mode=rt.settings.llm_json_mode,
    )
    valid = {p.id for p in state.papers}
    default_ids = [p.id for p in state.papers][:FALLBACK_PAPERS_PER_SECTION]
    sections = [
        Section(title=s.title, goal=s.goal,
                paper_ids=[i for i in dict.fromkeys(s.paper_ids) if i in valid] or default_ids)
        for s in outline.sections
    ]
    return {"title": outline.title, "sections": sections}
