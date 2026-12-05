from __future__ import annotations

from collections.abc import Callable

from app.graph.state import ResearchState
from app.graph.workflow import build_graph
from app.runtime import Runtime

ProgressCallback = Callable[[str, ResearchState], None]


async def run_research(question: str, rt: Runtime, on_progress: ProgressCallback | None = None) -> ResearchState:
    """Run the whole graph for one research question and return the final state.

    `on_progress(last_finished_node, state_snapshot)` is called after every graph step.
    """
    graph = build_graph(rt)
    final = ResearchState(research_question=question)
    last_node = "start"
    config = {"recursion_limit": 30 + 6 * rt.settings.max_iterations}
    async for mode, data in graph.astream(final, config=config, stream_mode=["updates", "values"]):
        if mode == "updates":
            last_node = next(reversed(data), last_node)
        else:
            final = data if isinstance(data, ResearchState) else ResearchState.model_validate(data)
            if on_progress:
                on_progress(last_node, final)
    return final
