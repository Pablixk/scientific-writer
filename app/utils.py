from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any


async def gather_all[T](coros: list[Coroutine[Any, Any, T]]) -> list[T]:
    """Like asyncio.gather, but the first failure cancels the sibling tasks (they would otherwise
    keep spending tokens in the background) and is re-raised unwrapped."""
    tasks: list[asyncio.Task[T]] = []
    try:
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(c) for c in coros]
    except BaseExceptionGroup as group:
        raise group.exceptions[0] from None
    return [t.result() for t in tasks]
