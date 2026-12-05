from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.llm.budget import TokenBudget
from app.llm.client import LLMClient, LLMFactory
from app.llm.judges import JudgeRegistry, PromptJudge
from app.models import ClaimVerdict, Critique, Review
from app.prompts_loader import load_prompt
from app.retrieval.openalex import OpenAlexClient
from app.verification.verifier import Verifier

# name -> (output schema, default max completion tokens; None = global per-call cap)
DEFAULT_JUDGES: dict[str, tuple[type, int | None]] = {
    "logic": (Critique, None),
    "methodology": (Critique, None),
    "verifier": (ClaimVerdict, None),
    "reviewer": (Review, None),
}
PROMPT_FILES = {"logic": "logic_critic", "methodology": "methodology_critic",
                "verifier": "verifier", "reviewer": "reviewer"}


@dataclass
class Runtime:
    """Everything one run needs. A fresh Runtime (and TokenBudget) is built per run;
    the OpenAlex client and its cache are shared between runs."""

    settings: Settings
    budget: TokenBudget
    generator: LLMClient
    judges: JudgeRegistry
    verifier: Verifier
    openalex: OpenAlexClient


def build_default_judges(factory: LLMFactory, settings: Settings) -> JudgeRegistry:
    registry = JudgeRegistry()
    for name, (schema, default_max_tokens) in DEFAULT_JUDGES.items():
        override = settings.judges.get(name)
        endpoint = factory.judge_endpoint(name)
        registry.register(PromptJudge(
            name, schema,
            load_prompt(PROMPT_FILES[name], override.prompt_path if override else None,
                        settings.output_language),
            factory.for_judge(name),
            temperature=endpoint.temperature,
            max_tokens=endpoint.max_tokens or default_max_tokens,
            json_mode=settings.llm_json_mode,
        ))
    return registry


def build_runtime(settings: Settings, openalex: OpenAlexClient, *,
                  factory_cls: type[LLMFactory] = LLMFactory) -> Runtime:
    budget = TokenBudget(settings.max_total_tokens_per_run)
    factory = factory_cls(settings, budget)
    judges = build_default_judges(factory, settings)
    verifier = Verifier(
        judges.get("verifier"),
        min_confidence=settings.verifier_min_confidence,
        concurrency=settings.llm_concurrency,
        max_verifications=settings.max_verifications_per_iteration,
    )
    return Runtime(settings, budget, factory.generator(), judges, verifier, openalex)
