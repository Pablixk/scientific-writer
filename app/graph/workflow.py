import logging
from collections.abc import Awaitable, Callable

from langgraph.graph import END, START, StateGraph

from app.agents.citation_critic import citation_critic
from app.agents.critics import logic_critic, methodology_critic
from app.agents.generator import generate
from app.agents.planner import plan
from app.agents.refiner import refine
from app.agents.researcher import research
from app.agents.reviewer import reviewer
from app.graph.state import ResearchState
from app.llm.budget import BudgetExceeded
from app.runtime import Runtime

logger = logging.getLogger(__name__)

CRITICS = ("logic_critic", "methodology_critic", "citation_critic")

NodeFn = Callable[[ResearchState, Runtime], Awaitable[dict]]


def _node(name: str, fn: NodeFn, rt: Runtime):
    """Wrap an agent: no-op once the run has a stop_reason; budget exhaustion and unexpected
    errors end the run gracefully (the last good draft is kept) instead of crashing the graph."""

    async def run(state: ResearchState) -> dict:
        if state.stop_reason:
            return {}
        try:
            return await fn(state, rt)
        except BudgetExceeded as exc:
            logger.warning("%s: %s", name, exc)
            return {"stop_reason": "budget_exceeded"}
        except Exception as exc:
            logger.exception("%s failed", name)
            return {"stop_reason": f"error: {name}: {type(exc).__name__}: {exc}"[:300]}

    run.__name__ = name
    return run


def route_after_review(state: ResearchState) -> str:
    return "finish" if state.stop_reason else "refine"


def build_graph(rt: Runtime):
    """research -> plan -> generate -> [3 critics in parallel] -> review -> (refine -> critics ...) | END"""
    g = StateGraph(ResearchState)
    nodes: dict[str, NodeFn] = {
        "research": research, "plan": plan, "generate": generate,
        "logic_critic": logic_critic, "methodology_critic": methodology_critic,
        "citation_critic": citation_critic, "review": reviewer, "refine": refine,
    }
    for name, fn in nodes.items():
        g.add_node(name, _node(name, fn, rt))

    g.add_edge(START, "research")
    g.add_edge("research", "plan")
    g.add_edge("plan", "generate")
    for critic in CRITICS:
        g.add_edge("generate", critic)
        g.add_edge("refine", critic)
    g.add_edge(list(CRITICS), "review")  # join: waits for all three critics
    g.add_conditional_edges("review", route_after_review, {"refine": "refine", "finish": END})
    return g.compile()
