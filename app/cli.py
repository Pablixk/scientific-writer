from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from app.config import describe_settings, get_settings, references_heading_for
from app.main import make_openalex
from app.paper.manuscript import render_manuscript, render_report
from app.runtime import build_runtime
from app.service import run_research


async def _main(question: str, out: Path) -> None:
    settings = get_settings()
    print(f"settings: {describe_settings(settings)}")
    openalex = make_openalex(settings)
    rt = build_runtime(settings, openalex)
    try:
        state = await run_research(question, rt, lambda node, _s: print(f"  done: {node}"))
    finally:
        await openalex.aclose()
        openalex.cache.close()
    out.write_text(render_manuscript(state, references_heading=references_heading_for(settings)),
                   encoding="utf-8")
    report_path = out.with_suffix(".report.md")
    report_path.write_text(render_report(state, rt.budget.snapshot()), encoding="utf-8")
    print(f"stop reason: {state.stop_reason}; tokens: {rt.budget.used}/{rt.budget.max_total}")
    print(f"paper:  {out}\nreport: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a verified literature-review paper")
    parser.add_argument("question")
    parser.add_argument("-o", "--out", type=Path, default=Path("paper.md"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(_main(args.question, args.out))


if __name__ == "__main__":
    main()
