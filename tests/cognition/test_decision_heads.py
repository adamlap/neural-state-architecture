import pytest

from nsa.cognition.decision_heads import (
    ChoiceDecisionHead, ScoreDecisionHead, VerifyDecisionHead,
)


def test_choice_head_selects_and_returns_distribution():
    result = ChoiceDecisionHead().decide({"retrieve": 2.0, "reason": 0.5, "answer": -1.0})
    assert result.decision == "retrieve"
    assert result.probabilities["retrieve"] > result.probabilities["reason"]
    assert sum(result.probabilities.values()) == pytest.approx(1.0)
    assert not result.abstained


def test_choice_head_abstains_when_margin_is_small():
    result = ChoiceDecisionHead(min_margin=0.2).decide({"a": 1.0, "b": 0.95})
    assert result.decision == "abstain" and result.abstained
    assert "margin" in result.reason


def test_geometry_can_change_ranking_but_has_no_authority():
    head = ChoiceDecisionHead(geometry_weight=2.0)
    plain = head.decide({"a": 1.0, "b": 1.1})
    guided = head.decide({"a": 1.0, "b": 1.1},
                         geometry_scores={"a": 0.9, "b": 0.0})
    assert plain.decision == "b" and guided.decision == "a"
    assert guided.metadata["geometry_used"] is True


def test_choice_head_rejects_unknown_prior_and_invalid_values():
    with pytest.raises(ValueError, match="not choices"):
        ChoiceDecisionHead().decide({"a": 1.0}, priors={"b": 1.0})
    with pytest.raises(ValueError, match="positive"):
        ChoiceDecisionHead().decide({"a": 1.0}, priors={"a": 0.0})


def test_verify_head_supports_refutes_and_abstains():
    head = VerifyDecisionHead(temperature=0.1, min_margin=0.2)
    supported = head.decide(support=0.9, contradiction=0.1, evidence_count=2)
    refuted = head.decide(support=0.1, contradiction=0.9, evidence_count=2)
    unclear = head.decide(support=0.4, contradiction=0.35, evidence_count=2)
    absent = head.decide(support=1.0, contradiction=0.0, evidence_count=0)
    assert supported.decision == "supported" and refuted.decision == "refuted"
    tied = head.decide(support=0.5, contradiction=0.5, evidence_count=2)
    assert unclear.abstained and absent.abstained and tied.abstained
    assert supported.metadata["support_probability_is_calibrated"] is False


def test_verify_head_rejects_negative_or_non_finite_evidence():
    head = VerifyDecisionHead()
    with pytest.raises(ValueError, match="non-negative"):
        head.decide(support=-1.0, contradiction=0.0, evidence_count=1)
    with pytest.raises(ValueError, match="finite"):
        head.decide(support=float("nan"), contradiction=0.0, evidence_count=1)


def test_score_head_aggregates_named_signals_and_exposes_provenance():
    head = ScoreDecisionHead({"relevance": 0.7, "reliability": 0.3}, threshold=0.65)
    result = head.decide({"relevance": 0.8, "reliability": 0.5, "unused": 0.0})
    assert result.score == pytest.approx(0.71) and result.decision == "pass"
    assert result.metadata["weights"] == {"relevance": 0.7, "reliability": 0.3}


def test_score_head_rejects_missing_out_of_range_and_bad_weights():
    with pytest.raises(ValueError, match="missing"):
        ScoreDecisionHead({"a": 1.0}).decide({"b": 0.5})
    with pytest.raises(ValueError, match="0, 1"):
        ScoreDecisionHead({"a": 1.0}).decide({"a": 2.0})
    with pytest.raises(ValueError, match="non-negative"):
        ScoreDecisionHead({"a": -1.0})
