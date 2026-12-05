from __future__ import annotations

import logging
import re
from itertools import zip_longest

from app.graph.state import ResearchState
from app.llm.budget import BudgetExceeded
from app.models import Paper, SearchQueries
from app.prompts_loader import load_prompt
from app.runtime import Runtime
from app.utils import gather_all

logger = logging.getLogger(__name__)


def _dedupe_key(p: Paper) -> str:
    return p.openalex_id or p.doi or re.sub(r"\W+", " ", p.title.casefold()).strip()


async def research(state: ResearchState, rt: Runtime) -> dict:
    """LLM proposes search queries; OpenAlex (cached) returns papers with abstracts.
    The LLM never invents bibliography: every paper comes from OpenAlex."""
    queries = [state.research_question]
    try:
        out = await rt.generator.complete_json(
            load_prompt("search_queries"), state.research_question, SearchQueries,
            temperature=rt.settings.llm_temperature, json_mode=rt.settings.llm_json_mode,
        )
        queries = [q.strip() for q in out.queries if q.strip()][:5] or queries
    except BudgetExceeded:
        raise
    except Exception as exc:
        logger.warning("query generation failed (%s); searching with the raw question", exc)

    per_query = rt.settings.max_papers
    result_lists = await gather_all([rt.openalex.search(q, limit=per_query) for q in queries])

    merged: list[Paper] = []
    seen: set[str] = set()
    # round-robin across queries so every angle is represented
    for batch in zip_longest(*result_lists):
        for paper in batch:
            if paper is None or _dedupe_key(paper) in seen:
                continue
            seen.add(_dedupe_key(paper))
            merged.append(paper)
    merged = merged[: rt.settings.max_papers]

    if not merged:
        return {"queries": queries, "papers": [], "stop_reason": "no_papers"}
    papers = [p.model_copy(update={"id": f"P{i:03d}"}) for i, p in enumerate(merged, start=1)]
    return {"queries": queries, "papers": papers}
