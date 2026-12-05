"""Domain models shared by agents, judges, the graph and the API."""
from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, BaseModel, Field

# "supported" must be earned (quote + confidence); anything unproven is insufficient_evidence.
Verdict = Literal["supported", "contradicted", "insufficient_evidence"]

# LLM-output models accept common alternative key names. The canonical name (first choice) is the
# one shown to the model; the rest only absorb typical slips of weaker models.
_PAPER_IDS = AliasChoices("paper_ids", "papers", "sources", "citations")


class Paper(BaseModel):
    id: str  # local label used in the manuscript, e.g. "P003"
    openalex_id: str = ""
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    abstract: str = ""
    source_url: str | None = None
    cited_by_count: int = 0


# ---- Planner / generator -------------------------------------------------------------

class SectionPlan(BaseModel):
    title: str
    goal: str
    paper_ids: list[str] = Field(default_factory=list, validation_alias=_PAPER_IDS)


class Outline(BaseModel):
    title: str
    sections: list[SectionPlan]


class ClaimDraft(BaseModel):
    """An atomic factual statement the writer attributes to cited papers."""
    text: str = Field(validation_alias=AliasChoices("text", "claim", "statement"))
    paper_ids: list[str] = Field(default_factory=list, validation_alias=_PAPER_IDS)


class SectionDraft(BaseModel):
    """LLM output for one section: prose with inline [P001] markers + the claims it makes."""
    markdown: str = Field(validation_alias=AliasChoices("markdown", "text", "content", "section_text"))
    claims: list[ClaimDraft] = Field(default_factory=list)


class Claim(BaseModel):
    id: str
    text: str
    paper_ids: list[str] = Field(default_factory=list)


class Section(BaseModel):
    title: str
    goal: str = ""
    paper_ids: list[str] = Field(default_factory=list)
    markdown: str = ""
    claims: list[Claim] = Field(default_factory=list)


class SearchQueries(BaseModel):
    queries: list[str]


# ---- Judges --------------------------------------------------------------------------

class Critique(BaseModel):
    critic: str = ""  # set by code, not trusted from the model
    score: float = Field(ge=0, le=10)
    issues: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class ClaimVerdict(BaseModel):
    """Raw verifier-judge output for one (claim, paper abstract) pair."""
    verdict: Verdict = "insufficient_evidence"
    confidence: float = Field(default=0.0, ge=0, le=1)
    evidence_quote: str | None = None  # verbatim sentence from the abstract
    reason: str = ""


class ClaimVerification(BaseModel):
    """Verified result after deterministic safeguards."""
    claim_id: str
    paper_id: str
    verdict: Verdict
    confidence: float = 0.0
    evidence_quote: str | None = None
    reason: str = ""
    downgraded_from: Verdict | None = None  # set when a safeguard overrode the judge


class Review(BaseModel):
    novelty: float = Field(ge=0, le=10)
    technical_quality: float = Field(ge=0, le=10)
    clarity: float = Field(ge=0, le=10)
    reproducibility: float = Field(ge=0, le=10)
    citation_quality: float = Field(ge=0, le=10)
    overall: float = Field(ge=0, le=10)
    decision: Literal["accept", "revise", "reject"]
    major_issues: list[str] = Field(default_factory=list)


class IterationRecord(BaseModel):
    iteration: int
    overall: float
    decision: str
    claims_total: int
    claims_supported: int
    claims_contradicted: int
    claims_insufficient: int
    tokens_used: int
