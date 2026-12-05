from __future__ import annotations

from app.graph.state import ResearchState
from app.models import Critique
from app.paper.manuscript import CITATION_MARKER, all_claims
from app.runtime import Runtime
from app.verification.verifier import aggregate_claim_verdicts

MAX_LISTED = 25


async def citation_critic(state: ResearchState, rt: Runtime) -> dict:
    """Claim-level verification of the whole manuscript against the cited abstracts,
    plus a deterministic check for citation markers that point to non-existent papers."""
    papers = {p.id: p for p in state.papers}
    claims = all_claims(state.sections)
    verifications = await rt.verifier.verify_claims(claims, papers)
    verdicts = aggregate_claim_verdicts(claims, verifications)

    issues: list[str] = []
    recs: list[str] = []

    unknown = sorted({m for s in state.sections for m in CITATION_MARKER.findall(s.markdown)} - papers.keys())
    if unknown:
        issues.append(f"Citation markers refer to papers that were never retrieved: {', '.join(unknown)}")
        recs.append("Remove or replace citations to non-existent papers; cite only provided paper ids.")

    by_claim = {}
    for v in verifications:
        by_claim.setdefault(v.claim_id, []).append(v)
    listed = 0
    for c in claims:
        verdict = verdicts[c.id]
        if verdict == "supported" or listed >= MAX_LISTED:
            continue
        listed += 1
        reason = next((v.reason for v in by_claim.get(c.id, []) if v.verdict == verdict and v.reason), "")
        issues.append(f"{c.id} [{verdict}] {c.text} — {reason}".strip(" —"))
    if listed:
        recs.append("Rewrite contradicted claims to match the source; for insufficient_evidence claims state only "
                    "what the cited abstract says, re-cite a better source, soften, or remove.")
    if not claims:
        issues.append("The manuscript contains no verifiable claims.")

    supported = sum(1 for v in verdicts.values() if v == "supported")
    score = 10.0 * supported / len(claims) if claims else 0.0
    critique = Critique(critic="citation", score=round(score, 2), issues=issues, recommendations=recs)
    return {"verifications": verifications, "citation_critique": critique}
