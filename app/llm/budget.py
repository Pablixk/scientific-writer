from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    """Raised before an LLM call that could push the run over its token limit."""


def estimate_tokens(text: str) -> int:
    """Deliberately pessimistic (~3 chars/token) so the budget errs on the safe side."""
    return len(text) // 3 + 1


@dataclass
class TokenBudget:
    """Shared by every LLM client of a single run (generator and all judges).

    Flow per call: reserve(worst case) -> call -> settle(actual usage).
    Reservations make the limit hold even when calls run concurrently.
    """

    max_total: int
    used_prompt: int = 0
    used_completion: int = 0
    reserved: int = 0
    calls: int = field(default=0)

    @property
    def used(self) -> int:
        return self.used_prompt + self.used_completion

    @property
    def remaining(self) -> int:
        return max(self.max_total - self.used - self.reserved, 0)

    def reserve(self, prompt_tokens_estimate: int, max_completion: int) -> int:
        need = prompt_tokens_estimate + max_completion
        if need > self.remaining:
            raise BudgetExceeded(
                f"token budget exhausted: need up to {need}, remaining {self.remaining} "
                f"(used {self.used} of {self.max_total})"
            )
        self.reserved += need
        return need

    def settle(self, reservation: int, prompt_tokens: int | None, completion_tokens: int | None,
               fallback_prompt: int, fallback_completion: int) -> None:
        """Replace the reservation with real usage (or the estimate if the API gave none)."""
        self.reserved = max(self.reserved - reservation, 0)
        self.used_prompt += prompt_tokens if prompt_tokens is not None else fallback_prompt
        self.used_completion += completion_tokens if completion_tokens is not None else fallback_completion
        self.calls += 1

    def release(self, reservation: int) -> None:
        """Failed call: give the reservation back."""
        self.reserved = max(self.reserved - reservation, 0)

    def snapshot(self) -> dict[str, int]:
        return {
            "max_total": self.max_total,
            "used": self.used,
            "used_prompt": self.used_prompt,
            "used_completion": self.used_completion,
            "calls": self.calls,
        }
