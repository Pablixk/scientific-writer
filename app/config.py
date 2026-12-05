from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class JudgeOverride(BaseModel):
    """Per-judge overrides. Any field left as None falls back to the judge defaults,
    which in turn fall back to the generator LLM settings."""

    base_url: str | None = None
    api_key: SecretStr | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    prompt_path: Path | None = None  # replaces the built-in system prompt of this judge
    extra_body: dict[str, Any] | None = None  # None = inherit (see Settings.llm_extra_body)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # Generator LLM (any OpenAI-compatible endpoint)
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.4
    llm_timeout_s: float = 120.0
    llm_json_mode: bool = True  # send response_format={"type": "json_object"}
    # Newer OpenAI models want "max_completion_tokens"; most compatible servers want "max_tokens".
    llm_max_tokens_param: str = "max_tokens"
    # Extra JSON fields merged into every request body, e.g. to switch thinking off on vLLM/Qwen:
    #   LLM_EXTRA_BODY={"chat_template_kwargs": {"enable_thinking": false}}
    # Judges on the same endpoint inherit it; judges on another base_url do not (unknown fields can
    # be rejected by other providers) unless JUDGES__<NAME>__EXTRA_BODY is set.
    llm_extra_body: dict[str, Any] = Field(default_factory=dict)

    # Judges: shared defaults, then per-judge overrides in `judges`
    judge_base_url: str | None = None
    judge_api_key: SecretStr | None = None
    judge_model: str | None = None
    judge_temperature: float = 0.0
    judges: dict[str, JudgeOverride] = Field(default_factory=dict)

    # Token limits
    max_total_tokens_per_run: int = 300_000
    max_completion_tokens_per_call: int = 8_000

    # OpenAlex + cache
    # Free key from openalex.org (the old `mailto` polite pool was retired in Feb 2026 and is ignored).
    openalex_api_key: SecretStr | None = None
    openalex_cache_path: Path = Path(".cache/openalex.sqlite")
    openalex_cache_ttl_s: int = 7 * 24 * 3600

    # Output language of the manuscript and of all free-text judge feedback.
    # A language name ("Russian", "German") or code ("ru") the LLM understands.
    output_language: str = "English"
    # Heading of the bibliography; None = pick from a built-in table by language, else "References".
    references_heading: str | None = None

    # Workflow
    max_iterations: int = 3  # max number of review rounds
    max_papers: int = 20
    accept_score: float = 8.0
    min_supported_ratio: float = 0.8  # share of claims that must be supported to accept
    verifier_min_confidence: float = 0.7
    max_verifications_per_iteration: int = 60
    llm_concurrency: int = 5

    @model_validator(mode="after")
    def _validate_judges(self) -> Settings:
        """Fail at startup instead of sending the generator's model name / API key to another server.

        Resolution order per judge: JUDGES__<NAME>__* > JUDGE_* (shared) > generator settings.
        """
        unknown = sorted(set(self.judges) - set(JUDGE_NAMES))
        if unknown:
            raise ValueError(f"unknown judge name(s) in JUDGES__<NAME>__*: {unknown}; valid names: "
                             f"{list(JUDGE_NAMES)}")
        problems = []
        for name in JUDGE_NAMES:
            o = self.judges.get(name)
            base_url = (o and o.base_url) or self.judge_base_url or self.llm_base_url
            if base_url == self.llm_base_url:
                continue  # same endpoint as the generator: inheriting model/key is fine
            missing = []
            if not ((o and o.model) or self.judge_model):
                missing.append(f"JUDGES__{name.upper()}__MODEL (or JUDGE_MODEL)")
            if self.llm_api_key.get_secret_value() and not ((o and o.api_key) or self.judge_api_key):
                missing.append(f"JUDGES__{name.upper()}__API_KEY (or JUDGE_API_KEY)")
            if missing:
                problems.append(
                    f"judge '{name}' is configured for another endpoint ({base_url}) but has no own "
                    f"{' and no own '.join(missing)}. Without them the generator's model name / API key "
                    "would be sent to that server.")
        if problems:
            raise ValueError("\n" + "\n".join(problems))
        return self


JUDGE_NAMES = ("logic", "methodology", "verifier", "reviewer")


REFERENCES_HEADINGS = {
    "english": "References", "en": "References",
    "russian": "Список литературы", "ru": "Список литературы", "русский": "Список литературы",
    "german": "Literaturverzeichnis", "de": "Literaturverzeichnis",
    "french": "Références", "fr": "Références",
    "spanish": "Referencias", "es": "Referencias",
    "ukrainian": "Список літератури", "uk": "Список літератури",
    "chinese": "参考文献", "zh": "参考文献",
}


def references_heading_for(settings: Settings) -> str:
    return settings.references_heading or REFERENCES_HEADINGS.get(
        settings.output_language.strip().casefold(), "References")


def describe_settings(s: Settings) -> str:
    """One-line summary of the settings that are actually in effect (no secrets).
    Printed at startup because real environment variables silently override .env."""
    judge_model = s.judge_model or s.llm_model
    return (
        f"model={s.llm_model} judges={judge_model} endpoint={s.llm_base_url.split('/')[2]} | "
        f"max_completion_per_call={s.max_completion_tokens_per_call} max_total_per_run={s.max_total_tokens_per_run} | "
        f"iterations<={s.max_iterations} papers<={s.max_papers} language={s.output_language} | "
        f"extra_body={'set' if s.llm_extra_body else 'none'} openalex_key={'set' if s.openalex_api_key else 'MISSING'}"
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
