"""Pluggable LLM judges.

A judge = (name, system prompt, output schema, LLM client). Each judge owns its prompt and
may run on a different model/endpoint than the generator, which limits self-preference bias.

To plug in your own judge:

    class MyJudge(Judge[Critique]):
        name = "novelty"
        output_model = Critique
        async def evaluate(self, content: str) -> Critique: ...

    registry.register(MyJudge())

or, for the common prompt-driven case, `PromptJudge(name, output_model, system_prompt, client)`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from app.llm.client import LLMClient


class Judge[T: BaseModel](ABC):
    name: str
    output_model: type[T]

    @abstractmethod
    async def evaluate(self, content: str) -> T:
        """Judge `content` (already formatted by the caller) and return a structured verdict."""


class PromptJudge[T: BaseModel](Judge[T]):
    def __init__(self, name: str, output_model: type[T], system_prompt: str, client: LLMClient, *,
                 temperature: float = 0.0, max_tokens: int | None = None, json_mode: bool = True) -> None:
        self.name = name
        self.output_model = output_model
        self.client = client
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        # The output-format section (exact keys) is appended by LLMClient.complete_json.
        self.system_prompt = system_prompt

    async def evaluate(self, content: str) -> T:
        return await self.client.complete_json(
            self.system_prompt, content, self.output_model,
            max_tokens=self.max_tokens, temperature=self.temperature, json_mode=self.json_mode,
        )


class JudgeRegistry:
    def __init__(self) -> None:
        self._judges: dict[str, Judge] = {}

    def register(self, judge: Judge) -> None:
        self._judges[judge.name] = judge  # re-registering a name replaces the built-in judge

    def get(self, name: str) -> Judge:
        try:
            return self._judges[name]
        except KeyError:
            raise KeyError(f"unknown judge {name!r}; registered: {sorted(self._judges)}") from None

    def names(self) -> list[str]:
        return sorted(self._judges)
