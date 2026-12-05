"""Claim-level verification against paper abstracts.

Principle: `supported` has to be earned. Whatever is not positively proven becomes
`insufficient_evidence`, never `supported`. The judge's answer is only accepted if

  1. the cited paper has a usable abstract (otherwise no LLM call at all),
  2. the judge returned a verbatim quote that really occurs in that abstract,
  3. the confidence is at least `min_confidence`.

Judge crashes / invalid output also degrade to `insufficient_evidence`.
`BudgetExceeded` is the one exception that propagates, so the workflow can stop cleanly.
"""
from __future__ import annotations

import asyncio
import logging
import re

from app.llm.budget import BudgetExceeded
from app.llm.judges import Judge
from app.models import Claim, ClaimVerdict, ClaimVerification, Paper, Verdict
from app.utils import gather_all

logger = logging.getLogger(__name__)

MIN_ABSTRACT_CHARS = 80
MIN_QUOTE_WORDS = 4


def _normalize(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold()).strip()


def quote_in_text(quote: str | None, text: str) -> bool:
    """Whitespace/punctuation/case-insensitive verbatim check (needs >= MIN_QUOTE_WORDS words)."""
    if not quote:
        return False
    q = _normalize(quote)
    return len(q.split()) >= MIN_QUOTE_WORDS and q in _normalize(text)


def build_verifier_input(claim: Claim, paper: Paper) -> str:
    return (
        f"<claim>\n{claim.text}\n</claim>\n\n"
        f"<paper id=\"{paper.id}\" year=\"{paper.year or 'n/a'}\">\n"
        f"<title>{paper.title}</title>\n<abstract>\n{paper.abstract}\n</abstract>\n</paper>"
    )


class Verifier:
    def __init__(self, judge: Judge[ClaimVerdict], *, min_confidence: float = 0.7,
                 concurrency: int = 5, max_verifications: int | None = None) -> None:
        self.judge = judge
        self.min_confidence = min_confidence
        self.max_verifications = max_verifications
        self._sem = asyncio.Semaphore(concurrency)

    async def verify_pair(self, claim: Claim, paper: Paper | None) -> ClaimVerification:
        def insufficient(reason: str, **extra) -> ClaimVerification:
            return ClaimVerification(claim_id=claim.id, paper_id=paper.id if paper else "",
                                     verdict="insufficient_evidence", reason=reason, **extra)

        if paper is None:
            return insufficient("cited paper id is not in the retrieved set")
        if len(paper.abstract.strip()) < MIN_ABSTRACT_CHARS:
            return insufficient("paper has no usable abstract; claim cannot be checked")

        try:
            async with self._sem:
                raw = await self.judge.evaluate(build_verifier_input(claim, paper))
        except BudgetExceeded:
            raise
        except Exception as exc:  # judge unreachable / invalid output -> never "supported"
            logger.warning("verifier failed for %s/%s: %s", claim.id, paper.id, exc)
            return insufficient(f"verifier error: {type(exc).__name__}")

        return self._apply_safeguards(claim, paper, raw)

    def _apply_safeguards(self, claim: Claim, paper: Paper, raw: ClaimVerdict) -> ClaimVerification:
        verdict: Verdict = raw.verdict
        reason = raw.reason
        downgraded_from: Verdict | None = None

        if verdict != "insufficient_evidence":
            problem = None
            if not quote_in_text(raw.evidence_quote, paper.abstract):
                problem = "evidence quote missing or not found verbatim in the abstract"
            elif raw.confidence < self.min_confidence:
                problem = f"confidence {raw.confidence:.2f} below threshold {self.min_confidence:.2f}"
            if problem:
                downgraded_from, verdict = verdict, "insufficient_evidence"
                reason = f"{problem}. Judge said: {raw.reason}"

        return ClaimVerification(
            claim_id=claim.id, paper_id=paper.id, verdict=verdict, confidence=raw.confidence,
            evidence_quote=raw.evidence_quote if verdict != "insufficient_evidence" else None,
            reason=reason, downgraded_from=downgraded_from,
        )

    async def verify_claims(self, claims: list[Claim], papers: dict[str, Paper]) -> list[ClaimVerification]:
        """Verify every (claim, cited paper) pair, within the per-iteration verification limit.

        Pairs over the limit, and claims without any citation, are reported as insufficient_evidence.
        """
        results: list[ClaimVerification] = []
        pairs: list[tuple[Claim, str]] = []
        for claim in claims:
            if not claim.paper_ids:
                results.append(ClaimVerification(claim_id=claim.id, paper_id="",
                                                 verdict="insufficient_evidence",
                                                 reason="claim has no citation"))
            pairs.extend((claim, pid) for pid in dict.fromkeys(claim.paper_ids))

        limit = self.max_verifications if self.max_verifications is not None else len(pairs)
        checked, skipped = pairs[:limit], pairs[limit:]
        results.extend(await gather_all([self.verify_pair(c, papers.get(pid)) for c, pid in checked]))
        results.extend(
            ClaimVerification(claim_id=c.id, paper_id=pid, verdict="insufficient_evidence",
                              reason="not checked: per-iteration verification limit reached")
            for c, pid in skipped
        )
        return results


def aggregate_claim_verdicts(claims: list[Claim], verifications: list[ClaimVerification]) -> dict[str, Verdict]:
    """Claim-level verdict: contradicted if any source contradicts; supported if some source
    supports; otherwise insufficient_evidence."""
    by_claim: dict[str, list[Verdict]] = {c.id: [] for c in claims}
    for v in verifications:
        by_claim.setdefault(v.claim_id, []).append(v.verdict)
    out: dict[str, Verdict] = {}
    for cid, verdicts in by_claim.items():
        if "contradicted" in verdicts:
            out[cid] = "contradicted"
        elif "supported" in verdicts:
            out[cid] = "supported"
        else:
            out[cid] = "insufficient_evidence"
    return out
