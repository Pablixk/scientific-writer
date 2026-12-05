from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).parent / "prompts"
LANGUAGE_PLACEHOLDER = "{{OUTPUT_LANGUAGE}}"


def load_prompt(name: str, override: Path | None = None, language: str = "English") -> str:
    """Load a prompt by name from app/prompts, or from `override` if given.

    The placeholder {{OUTPUT_LANGUAGE}} is replaced with the configured output language.
    (A custom prompt without the placeholder simply ignores the language setting.)
    """
    path = override if override is not None else PROMPTS_DIR / f"{name}.md"
    return path.read_text(encoding="utf-8").strip().replace(LANGUAGE_PLACEHOLDER, language)
