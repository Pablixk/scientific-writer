from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.llm.budget import BudgetExceeded, TokenBudget, estimate_tokens
from app.llm.schema import output_format_instructions

logger = logging.getLogger(__name__)


class LLMOutputError(RuntimeError):
    """The model did not return JSON matching the requested schema (after retries)."""


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None  # "stop", "length", ...


class LLMClient(ABC):
    """Budget-aware LLM client. Subclasses only implement `_send`."""

    def __init__(self, model: str, budget: TokenBudget, max_completion_cap: int = 4000) -> None:
        self.model = model
        self.budget = budget
        self.max_completion_cap = max_completion_cap

    @abstractmethod
    async def _send(self, system: str, user: str, *, max_tokens: int, temperature: float,
                    json_mode: bool) -> LLMResponse: ...

    async def complete(self, system: str, user: str, *, max_tokens: int | None = None,
                       temperature: float = 0.0, json_mode: bool = False) -> LLMResponse:
        max_tokens = min(max_tokens or self.max_completion_cap, self.max_completion_cap)
        est_prompt = estimate_tokens(system) + estimate_tokens(user)
        reservation = self.budget.reserve(est_prompt, max_tokens)  # may raise BudgetExceeded
        try:
            resp = await self._send(system, user, max_tokens=max_tokens,
                                    temperature=temperature, json_mode=json_mode)
        except BaseException:
            self.budget.release(reservation)
            raise
        self.budget.settle(reservation, resp.prompt_tokens, resp.completion_tokens,
                           fallback_prompt=est_prompt, fallback_completion=estimate_tokens(resp.text))
        return resp

    async def complete_json[T: BaseModel](self, system: str, user: str, schema: type[T], *,
                                          max_tokens: int | None = None, temperature: float = 0.0,
                                          json_mode: bool = True, retries: int = 2) -> T:
        """Call the model and validate the answer against `schema`.

        The exact key names of `schema` are appended to the system prompt, so callers never have to
        describe the format by hand. On invalid output the model gets up to `retries` repair attempts
        that quote the concrete validation errors (all counted against the token budget).
        A response cut off by the token limit is not retried: the same limit would cut it off again.
        """
        full_system = f"{system}\n\n{output_format_instructions(schema)}"
        prompt = user
        last_error = ""
        for attempt in range(retries + 1):
            resp = await self.complete(full_system, prompt, max_tokens=max_tokens,
                                       temperature=temperature, json_mode=json_mode)
            if resp.finish_reason == "length":
                raise LLMOutputError(
                    f"{self.model}: the answer was cut off by the token limit "
                    f"(finish_reason=length, {resp.completion_tokens} completion tokens). Raise "
                    "MAX_COMPLETION_TOKENS_PER_CALL; for 'thinking' models, reasoning tokens count against "
                    "this limit, so also consider a non-reasoning model or disabling thinking.")
            try:
                return schema.model_validate_json(extract_json(resp.text))
            except (ValidationError, ValueError) as exc:
                last_error = _short_error(exc)
                logger.warning("invalid output from %s (attempt %d/%d, finish_reason=%s, %d chars): %s | starts: %r",
                               self.model, attempt + 1, retries + 1, resp.finish_reason, len(resp.text),
                               last_error, resp.text[:160])
                prompt = (
                    f"{user}\n\n---\nYour previous answer was rejected: {last_error}\n"
                    f"Start of your previous answer:\n{resp.text[:1200]}\n\n"
                    "Return ONLY one valid JSON object with exactly the required key names."
                )
        raise LLMOutputError(f"{self.model}: invalid structured output after {retries + 1} attempts: {last_error}")


def _short_error(exc: Exception) -> str:
    """Compact error text (pydantic's default message echoes the whole input back)."""
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in exc.errors()[:8])
    return str(exc)[:300]


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> str:
    """Strip code fences / surrounding prose and return the outermost JSON object."""
    text = _FENCE.sub("", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model output")
    candidate = text[start : end + 1]
    json.loads(candidate)  # fail early with a clear error
    return candidate


class OpenAICompatibleClient(LLMClient):
    def __init__(self, *, base_url: str, api_key: str, model: str, budget: TokenBudget,
                 max_completion_cap: int, timeout_s: float = 120.0,
                 max_tokens_param: str = "max_tokens", extra_body: dict | None = None) -> None:
        super().__init__(model, budget, max_completion_cap)
        from openai import AsyncOpenAI  # imported lazily: keeps tests free of network setup

        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key or "not-set", timeout=timeout_s)
        self._max_tokens_param = max_tokens_param
        self._extra_body = extra_body or {}

    async def _send(self, system: str, user: str, *, max_tokens: int, temperature: float,
                    json_mode: bool) -> LLMResponse:
        kwargs: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            self._max_tokens_param: max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self._extra_body:
            kwargs["extra_body"] = self._extra_body
        completion = await self._client.chat.completions.create(**kwargs)
        usage = completion.usage
        choice = completion.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            finish_reason=choice.finish_reason,
        )


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    api_key: str
    model: str
    temperature: float
    max_tokens: int | None = None
    extra_body: dict = field(default_factory=dict)


class LLMFactory:
    """Resolves which endpoint/model each role uses and builds clients sharing one budget.

    Roles: "generator" plus any judge name. Override `_make_client` in tests.
    """

    def __init__(self, settings: Settings, budget: TokenBudget) -> None:
        self.settings = settings
        self.budget = budget
        self._clients: dict[tuple[str, str, str, str], LLMClient] = {}
        self._same_model_judges: list[str] = []

    def generator_endpoint(self) -> Endpoint:
        s = self.settings
        return Endpoint(s.llm_base_url, s.llm_api_key.get_secret_value(), s.llm_model, s.llm_temperature,
                        extra_body=s.llm_extra_body)

    def judge_endpoint(self, name: str) -> Endpoint:
        s = self.settings
        o = s.judges.get(name)
        g = self.generator_endpoint()
        base_url = (o and o.base_url) or s.judge_base_url or g.base_url
        if o and o.extra_body is not None:
            extra_body = o.extra_body
        else:  # provider-specific fields are only safe on the generator's own endpoint
            extra_body = g.extra_body if base_url == g.base_url else {}
        return Endpoint(
            base_url=base_url,
            api_key=(
                (o and o.api_key and o.api_key.get_secret_value())
                or (s.judge_api_key.get_secret_value() if s.judge_api_key else "")
                or g.api_key
            ),
            model=(o and o.model) or s.judge_model or g.model,
            temperature=o.temperature if o and o.temperature is not None else s.judge_temperature,
            max_tokens=o.max_tokens if o else None,
            extra_body=extra_body,
        )

    def generator(self) -> LLMClient:
        return self._client_for(self.generator_endpoint())

    def for_judge(self, name: str) -> LLMClient:
        ep = self.judge_endpoint(name)
        gen = self.generator_endpoint()
        if (ep.base_url, ep.model) == (gen.base_url, gen.model):
            self._same_model_judges.append(name)
            if len(self._same_model_judges) == 1:  # warn once per run, not once per judge
                logger.warning("judges use the same model as the generator (%s): self-preference bias is "
                               "likely; set JUDGE_MODEL (or JUDGES__<NAME>__MODEL for one judge)", ep.model)
        return self._client_for(ep)

    def _client_for(self, ep: Endpoint) -> LLMClient:
        key = (ep.base_url, ep.api_key, ep.model, json.dumps(ep.extra_body, sort_keys=True))
        if key not in self._clients:
            self._clients[key] = self._make_client(ep)
        return self._clients[key]

    def _make_client(self, ep: Endpoint) -> LLMClient:
        return OpenAICompatibleClient(
            base_url=ep.base_url, api_key=ep.api_key, model=ep.model, budget=self.budget,
            max_completion_cap=self.settings.max_completion_tokens_per_call,
            timeout_s=self.settings.llm_timeout_s,
            max_tokens_param=self.settings.llm_max_tokens_param,
            extra_body=ep.extra_body,
        )


__all__ = ["BudgetExceeded", "Endpoint", "LLMClient", "LLMFactory", "LLMOutputError",
           "LLMResponse", "OpenAICompatibleClient", "extract_json"]
