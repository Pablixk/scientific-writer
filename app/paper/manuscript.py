from __future__ import annotations

import re
from dataclasses import dataclass

from app.graph.state import ResearchState
from app.models import Claim, ClaimDraft, Paper, Section
from app.verification.verifier import aggregate_claim_verdicts

CITATION_MARKER = re.compile(r"\[(P\d+)\]")


def all_claims(sections: list[Section]) -> list[Claim]:
    return [c for s in sections for c in s.claims]


def renumber_claims(drafts: list[list[ClaimDraft]]) -> list[list[Claim]]:
    """Assign globally unique ids (C001, C002, ...) across sections, in reading order."""
    n = 0
    out: list[list[Claim]] = []
    for section_claims in drafts:
        numbered = []
        for d in section_claims:
            n += 1
            numbered.append(Claim(id=f"C{n:03d}", text=d.text, paper_ids=list(dict.fromkeys(d.paper_ids))))
        out.append(numbered)
    return out


def cited_ids(sections: list[Section]) -> list[str]:
    """Paper ids actually cited inline in the text, in order of first appearance."""
    seen: dict[str, None] = {}
    for s in sections:
        for m in CITATION_MARKER.finditer(s.markdown):
            seen.setdefault(m.group(1))
    return list(seen)


def format_papers(papers: list[Paper], max_abstract_chars: int | None = None) -> str:
    """Prompt-safe paper listing; content is wrapped in tags so prompts can mark it untrusted."""
    parts = []
    for p in papers:
        abstract = p.abstract if max_abstract_chars is None else p.abstract[:max_abstract_chars]
        parts.append(
            f'<paper id="{p.id}" year="{p.year or "n/a"}">\n<title>{p.title}</title>\n'
            f"<abstract>{abstract}</abstract>\n</paper>"
        )
    return "\n".join(parts)


@dataclass
class ClaimStats:
    total: int = 0
    supported: int = 0
    contradicted: int = 0
    insufficient: int = 0

    @property
    def supported_ratio(self) -> float:
        return self.supported / self.total if self.total else 0.0


def claim_stats(state: ResearchState) -> ClaimStats:
    claims = all_claims(state.sections)
    verdicts = aggregate_claim_verdicts(claims, state.verifications)
    stats = ClaimStats(total=len(claims))
    for c in claims:
        v = verdicts.get(c.id, "insufficient_evidence")
        if v == "supported":
            stats.supported += 1
        elif v == "contradicted":
            stats.contradicted += 1
        else:
            stats.insufficient += 1
    return stats


def _reference_line(p: Paper) -> str:
    authors = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
    link = p.doi or p.source_url or ""
    return f"[{p.id}] {authors or 'Unknown authors'} ({p.year or 'n.d.'}). {p.title}. {link}".strip()


def render_manuscript(state: ResearchState, *, with_references: bool = True,
                      references_heading: str = "References") -> str:
    if not state.sections:
        return ""
    lines = [f"# {state.title or state.research_question}", ""]
    for s in state.sections:
        lines += [f"## {s.title}", "", s.markdown.strip(), ""]
    if with_references:
        by_id = {p.id: p for p in state.papers}
        refs = [by_id[i] for i in cited_ids(state.sections) if i in by_id]
        if refs:
            lines += [f"## {references_heading}", ""] + [_reference_line(p) + "  " for p in refs]
    return "\n".join(lines).strip() + "\n"


def _cell(text: str, limit: int = 220) -> str:
    text = " ".join((text or "").split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_report(state: ResearchState, tokens: dict[str, int] | None = None) -> str:
    stats = claim_stats(state)
    claims = all_claims(state.sections)
    verdicts = aggregate_claim_verdicts(claims, state.verifications)
    by_claim: dict[str, list] = {}
    for v in state.verifications:
        by_claim.setdefault(v.claim_id, []).append(v)

    lines = ["# Verification report", ""]
    lines.append(f"- Stop reason: **{state.stop_reason or 'n/a'}**; review rounds: {state.iteration}")
    if state.review:
        r = state.review
        lines.append(f"- Reviewer: overall **{r.overall}**/10, decision **{r.decision}** "
                     f"(novelty {r.novelty}, quality {r.technical_quality}, clarity {r.clarity}, "
                     f"reproducibility {r.reproducibility}, citations {r.citation_quality})")
    lines.append(f"- Claims: {stats.total} total, {stats.supported} supported, "
                 f"{stats.contradicted} contradicted, {stats.insufficient} insufficient_evidence")
    lines.append("- Evidence basis: **abstracts only** (not full texts)")
    if tokens:
        lines.append(f"- Tokens: {tokens.get('used', 0)} used of {tokens.get('max_total', 0)} "
                     f"in {tokens.get('calls', 0)} calls")

    if state.warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in state.warnings]

    if state.review and state.review.major_issues:
        lines += ["", "## Major issues (reviewer)", ""] + [f"- {i}" for i in state.review.major_issues]

    lines += ["", "## Claims", "", "| Claim | Text | Status | Source | Quote / reason |", "|---|---|---|---|---|"]
    for c in claims:
        vs = by_claim.get(c.id, [])
        best = next((v for v in vs if v.verdict == verdicts[c.id]), None)
        detail = (best.evidence_quote or best.reason) if best else "not verified"
        src = best.paper_id if best and best.paper_id else ", ".join(c.paper_ids) or "-"
        lines.append(f"| {c.id} | {_cell(c.text)} | {verdicts[c.id]} | {src} | {_cell(detail)} |")

    if state.history:
        lines += ["", "## Iterations", "", "| # | overall | decision | supported | contradicted | insufficient | tokens |",
                  "|---|---|---|---|---|---|---|"]
        for h in state.history:
            lines.append(f"| {h.iteration} | {h.overall} | {h.decision} | {h.claims_supported}/{h.claims_total} "
                         f"| {h.claims_contradicted} | {h.claims_insufficient} | {h.tokens_used} |")
    return "\n".join(lines) + "\n"
