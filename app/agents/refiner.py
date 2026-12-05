from __future__ import annotations

import asyncio
import logging

from app.graph.state import ResearchState
from app.llm.client import LLMOutputError
from app.models import ClaimDraft, Critique, Section, SectionDraft
from app.paper.manuscript import CITATION_MARKER, format_papers, renumber_claims
from app.prompts_loader import load_prompt
from app.runtime import Runtime
from app.utils import gather_all
from app.verification.verifier import aggregate_claim_verdicts

logger = logging.getLogger(__name__)

MAX_FEEDBACK_ITEMS = 8


def _critique_text(c: Critique | None) -> str:
    if c is None:
        return ""
    items = [f"- issue: {i}" for i in c.issues[:MAX_FEEDBACK_ITEMS]]
    items += [f"- fix: {r}" for r in c.recommendations[:MAX_FEEDBACK_ITEMS]]
    return f"<feedback critic=\"{c.critic}\" score=\"{c.score}\">\n" + "\n".join(items) + "\n</feedback>"


async def refine(state: ResearchState, rt: Runtime) -> dict:
    """Rewrite each section using verification results and critic feedback.
    All sections are revised in one pass; if the token budget runs out mid-way, no section is
    replaced and the previous (already verified) draft stays final."""
    papers = {p.id: p for p in state.papers}
    all_claims = [c for s in state.sections for c in s.claims]
    verdicts = aggregate_claim_verdicts(all_claims, state.verifications)
    ver_by_claim: dict[str, list] = {}
    for v in state.verifications:
        ver_by_claim.setdefault(v.claim_id, []).append(v)

    feedback = "\n".join(
        _critique_text(c) for c in (state.logic_critique, state.methodology_critique, state.citation_critique)
    )
    sem = asyncio.Semaphore(rt.settings.llm_concurrency)
    system = load_prompt("refiner", language=rt.settings.output_language)

    async def rewrite(section: Section) -> tuple[SectionDraft | None, str | None]:
        """Returns (new draft, None) or (None, error). A model that fails on one section must not
        discard the work done on the others: that section simply keeps its previous text."""
        claim_lines = []
        for c in section.claims:
            reasons = "; ".join(f"{v.paper_id or '-'}: {v.reason}" for v in ver_by_claim.get(c.id, []) if v.reason)
            claim_lines.append(
                f"- {c.id} [{verdicts.get(c.id, 'insufficient_evidence')}] cites {c.paper_ids}: {c.text}"
                + (f"  (verifier: {reasons})" if reasons else "")
            )
        # papers available: those planned for the section plus anything it already cites
        ids = list(dict.fromkeys(section.paper_ids + CITATION_MARKER.findall(section.markdown)))
        user = (
            f"<research_question>\n{state.research_question}\n</research_question>\n\n"
            f"<section title=\"{section.title}\" goal=\"{section.goal}\">\n{section.markdown}\n</section>\n\n"
            f"<claims_with_verification>\n" + "\n".join(claim_lines) + "\n</claims_with_verification>\n\n"
            f"{feedback}\n\n"
            f"<papers>\n{format_papers([papers[i] for i in ids if i in papers])}\n</papers>"
        )
        try:
            async with sem:
                draft = await rt.generator.complete_json(
                    system, user, SectionDraft,
                    temperature=rt.settings.llm_temperature, json_mode=rt.settings.llm_json_mode,
                )
        except LLMOutputError as exc:  # BudgetExceeded is a different class and still propagates
            logger.warning("refine: section %r kept unchanged: %s", section.title, exc)
            return None, str(exc)
        return draft, None

    results = await gather_all([rewrite(s) for s in state.sections])
    if all(draft is None for draft, _ in results):
        raise LLMOutputError(f"no section could be refined; first error: {results[0][1]}")

    # unchanged sections re-enter numbering as drafts, so claim ids stay globally unique
    drafts = [
        draft or SectionDraft(markdown=s.markdown,
                              claims=[ClaimDraft(text=c.text, paper_ids=c.paper_ids) for c in s.claims])
        for s, (draft, _) in zip(state.sections, results, strict=True)
    ]
    numbered = renumber_claims([d.claims for d in drafts])
    sections = [
        s.model_copy(update={"markdown": d.markdown, "claims": claims})
        for s, d, claims in zip(state.sections, drafts, numbered, strict=True)
    ]
    warnings = [
        f"iteration {state.iteration}: section '{s.title}' was not refined and kept its previous text "
        f"({err[:160]})"
        for s, (draft, err) in zip(state.sections, results, strict=True) if draft is None
    ]
    return {"sections": sections, "warnings": warnings}
