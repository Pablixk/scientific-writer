from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from app.config import references_heading_for
from app.graph.state import ResearchState
from app.paper.manuscript import claim_stats, render_manuscript, render_report
from app.runtime import Runtime, build_runtime
from app.service import run_research

logger = logging.getLogger(__name__)
router = APIRouter()


class RunRequest(BaseModel):
    question: str = Field(min_length=10, max_length=1000)


class RunInfo(BaseModel):
    id: str
    status: Literal["running", "finished", "failed"]
    question: str
    current_node: str = "start"
    iteration: int = 0
    stop_reason: str | None = None
    overall_score: float | None = None
    claims: dict[str, int] = Field(default_factory=dict)
    tokens: dict[str, int] = Field(default_factory=dict)


@dataclass
class RunRecord:
    id: str
    question: str
    rt: Runtime
    status: str = "running"
    node: str = "start"
    state: ResearchState | None = None
    task: asyncio.Task | None = field(default=None, repr=False)

    def info(self) -> RunInfo:
        s = self.state
        stats = claim_stats(s) if s else None
        return RunInfo(
            id=self.id, status=self.status, question=self.question, current_node=self.node,  # type: ignore[arg-type]
            iteration=s.iteration if s else 0,
            stop_reason=s.stop_reason if s else None,
            overall_score=s.review.overall if s and s.review else None,
            claims={"total": stats.total, "supported": stats.supported,
                    "contradicted": stats.contradicted, "insufficient_evidence": stats.insufficient}
            if stats else {},
            tokens=self.rt.budget.snapshot(),
        )


async def _execute(record: RunRecord) -> None:
    def on_progress(node: str, state: ResearchState) -> None:
        record.node, record.state = node, state

    try:
        record.state = await run_research(record.question, record.rt, on_progress)
        reason = record.state.stop_reason or ""
        record.status = "failed" if reason.startswith("error") or reason == "no_papers" else "finished"
    except Exception:
        logger.exception("run %s crashed", record.id)
        record.status = "failed"


def _get(request: Request, run_id: str) -> RunRecord:
    record = request.app.state.runs.get(run_id)
    if record is None:
        raise HTTPException(404, "run not found")
    return record


@router.post("/runs", status_code=202, response_model=RunInfo)
async def create_run(body: RunRequest, request: Request) -> RunInfo:
    app = request.app
    rt = build_runtime(app.state.settings, app.state.openalex)
    record = RunRecord(id=uuid.uuid4().hex[:12], question=body.question, rt=rt)
    record.task = asyncio.create_task(_execute(record))
    app.state.runs[record.id] = record
    return record.info()


@router.get("/runs/{run_id}", response_model=RunInfo)
async def get_run(run_id: str, request: Request) -> RunInfo:
    return _get(request, run_id).info()


@router.get("/runs/{run_id}/paper", response_class=PlainTextResponse)
async def get_paper(run_id: str, request: Request) -> str:
    record = _get(request, run_id)
    if not record.state:
        return ""
    return render_manuscript(record.state, references_heading=references_heading_for(record.rt.settings))


@router.get("/runs/{run_id}/report", response_class=PlainTextResponse)
async def get_report(run_id: str, request: Request) -> str:
    record = _get(request, run_id)
    return render_report(record.state, record.rt.budget.snapshot()) if record.state else ""
