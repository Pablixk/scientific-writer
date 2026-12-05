import pytest

from app.llm.budget import BudgetExceeded
from app.llm.judges import Judge
from app.models import Claim, ClaimVerdict, Paper
from app.verification.verifier import Verifier, aggregate_claim_verdicts, quote_in_text

ABSTRACT = ("We study grokking in small transformers. Adaptive learning rates accelerate grokking by roughly "
            "forty percent on modular arithmetic tasks, compared with a fixed schedule baseline.")
QUOTE = "Adaptive learning rates accelerate grokking by roughly forty percent"


class ScriptedJudge(Judge[ClaimVerdict]):
    name = "verifier"
    output_model = ClaimVerdict

    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result, self.error, self.calls = result, error, 0

    async def evaluate(self, content: str) -> ClaimVerdict:
        self.calls += 1
        if self.error:
            raise self.error
        return self.result


PAPER = Paper(id="P001", title="Grokking", abstract=ABSTRACT)
CLAIM = Claim(id="C001", text="Adaptive learning rates accelerate grokking.", paper_ids=["P001"])


async def verify(result=None, error=None, paper=PAPER, **kw):
    judge = ScriptedJudge(result, error)
    out = await Verifier(judge, **kw).verify_pair(CLAIM, paper)
    return out, judge


async def test_valid_supported_verdict_is_accepted():
    out, _ = await verify(ClaimVerdict(verdict="supported", confidence=0.9, evidence_quote=QUOTE, reason="ok"))
    assert out.verdict == "supported" and out.downgraded_from is None and out.evidence_quote == QUOTE


async def test_supported_with_fabricated_quote_is_downgraded():
    out, _ = await verify(ClaimVerdict(verdict="supported", confidence=0.99,
                                       evidence_quote="Adaptive rates always win on every dataset", reason="x"))
    assert out.verdict == "insufficient_evidence" and out.downgraded_from == "supported"
    assert out.evidence_quote is None


async def test_supported_without_quote_or_with_low_confidence_is_downgraded():
    no_quote, _ = await verify(ClaimVerdict(verdict="supported", confidence=0.99))
    low_conf, _ = await verify(ClaimVerdict(verdict="supported", confidence=0.5, evidence_quote=QUOTE))
    for out in (no_quote, low_conf):
        assert out.verdict == "insufficient_evidence" and out.downgraded_from == "supported"


async def test_contradicted_needs_the_same_proof():
    ok, _ = await verify(ClaimVerdict(verdict="contradicted", confidence=0.9, evidence_quote=QUOTE))
    bad, _ = await verify(ClaimVerdict(verdict="contradicted", confidence=0.9, evidence_quote="made up text here ok"))
    assert ok.verdict == "contradicted"
    assert bad.verdict == "insufficient_evidence" and bad.downgraded_from == "contradicted"


async def test_missing_or_empty_abstract_skips_llm_and_is_insufficient():
    out, judge = await verify(ClaimVerdict(verdict="supported", confidence=1, evidence_quote=QUOTE),
                              paper=Paper(id="P001", title="t", abstract=""))
    assert out.verdict == "insufficient_evidence" and judge.calls == 0
    out, judge = await verify(ClaimVerdict(), paper=None)
    assert out.verdict == "insufficient_evidence" and judge.calls == 0


async def test_judge_failure_never_yields_supported():
    out, _ = await verify(error=ValueError("invalid JSON"))
    assert out.verdict == "insufficient_evidence" and "verifier error" in out.reason


async def test_budget_exceeded_is_not_swallowed():
    with pytest.raises(BudgetExceeded):
        await verify(error=BudgetExceeded("out of tokens"))


async def test_default_verdict_of_model_is_insufficient():
    assert ClaimVerdict().verdict == "insufficient_evidence"


async def test_verify_claims_handles_uncited_claims_and_limit():
    judge = ScriptedJudge(ClaimVerdict(verdict="supported", confidence=0.9, evidence_quote=QUOTE))
    claims = [Claim(id="C001", text="a", paper_ids=["P001"]),
              Claim(id="C002", text="b", paper_ids=[]),
              Claim(id="C003", text="c", paper_ids=["P001"])]
    results = await Verifier(judge, max_verifications=1).verify_claims(claims, {"P001": PAPER})
    verdicts = aggregate_claim_verdicts(claims, results)
    assert verdicts == {"C001": "supported", "C002": "insufficient_evidence", "C003": "insufficient_evidence"}
    assert judge.calls == 1  # the second pair was over the limit and not sent to the judge


def test_aggregate_contradiction_beats_support():
    from app.models import ClaimVerification as V
    claims = [Claim(id="C001", text="x", paper_ids=["P1", "P2"])]
    vs = [V(claim_id="C001", paper_id="P1", verdict="supported"),
          V(claim_id="C001", paper_id="P2", verdict="contradicted")]
    assert aggregate_claim_verdicts(claims, vs)["C001"] == "contradicted"


def test_quote_matching_ignores_case_and_punctuation_but_needs_enough_words():
    assert quote_in_text("adaptive LEARNING rates, accelerate grokking", ABSTRACT)
    assert not quote_in_text("grokking", ABSTRACT)
    assert not quote_in_text(None, ABSTRACT)
