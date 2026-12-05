from __future__ import annotations

import operator
from typing import Annotated

from pydantic import BaseModel, Field

from app.models import (
    ClaimVerification,
    Critique,
    IterationRecord,
    Paper,
    Review,
    Section,
)


def keep_first_reason(old: str | None, new: str | None) -> str | None:
    """Parallel critics may fail at the same time; keep the first reason instead of conflicting."""
    return old or new


class ResearchState(BaseModel):
    research_question: str

    # research / planning
    queries: list[str] = Field(default_factory=list)
    papers: list[Paper] = Field(default_factory=list)
    title: str = ""

    # manuscript
    sections: list[Section] = Field(default_factory=list)

    # critics (overwritten every iteration; each parallel critic owns exactly one field)
    logic_critique: Critique | None = None
    methodology_critique: Critique | None = None
    citation_critique: Critique | None = None
    verifications: list[ClaimVerification] = Field(default_factory=list)

    # review loop
    review: Review | None = None
    iteration: int = 0  # completed review rounds
    history: Annotated[list[IterationRecord], operator.add] = Field(default_factory=list)
    # non-fatal problems (e.g. a section that could not be refined); shown in the report
    warnings: Annotated[list[str], operator.add] = Field(default_factory=list)

    # "accepted" | "max_iterations" | "budget_exceeded" | "no_papers" | "error: ..."
    stop_reason: Annotated[str | None, keep_first_reason] = None
