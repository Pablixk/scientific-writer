import asyncio

import httpx
from fastapi import FastAPI

from app.api import routes
from app.runtime import build_runtime as real_build_runtime
from tests.fakes import make_factory, make_openalex, make_settings, work
from tests.test_workflow import ABSTRACT_1, ABSTRACT_2, scripted_llm


def make_app(monkeypatch) -> FastAPI:
    app = FastAPI()
    app.include_router(routes.router)
    app.state.settings = make_settings(max_iterations=3)
    app.state.openalex, _ = make_openalex([work(1, ABSTRACT_1), work(2, ABSTRACT_2)])
    app.state.runs = {}
    monkeypatch.setattr(
        routes, "build_runtime",
        lambda s, o: real_build_runtime(s, o, factory_cls=make_factory(scripted_llm([]))),
    )
    return app


async def test_run_lifecycle(monkeypatch):
    app = make_app(monkeypatch)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        created = await client.post("/runs", json={"question": "How do adaptive learning rates affect grokking?"})
        assert created.status_code == 202
        run_id = created.json()["id"]

        for _ in range(100):
            info = (await client.get(f"/runs/{run_id}")).json()
            if info["status"] != "running":
                break
            await asyncio.sleep(0.05)

        assert info["status"] == "finished" and info["stop_reason"] == "accepted"
        assert info["claims"]["supported"] == info["claims"]["total"] == 2
        assert info["tokens"]["calls"] > 0

        paper = (await client.get(f"/runs/{run_id}/paper")).text
        report = (await client.get(f"/runs/{run_id}/report")).text
        assert paper.startswith("# Adaptive learning rates and grokking") and "## References" in paper
        assert "| C001 |" in report and "supported" in report


async def test_validation_and_unknown_run(monkeypatch):
    app = make_app(monkeypatch)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        assert (await client.post("/runs", json={"question": "short"})).status_code == 422
        assert (await client.get("/runs/nope")).status_code == 404
