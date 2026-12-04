from nsa.sensory.attention import AttentionCandidate, SalienceCompetition
from nsa.sensory.signals import Modality, NeuralSignal


def candidate(source, salience, *, error=0.0, goal=0.0, novelty=0.0):
    signal = NeuralSignal(source, Modality.VISION, (0.1,), salience=salience)
    return AttentionCandidate(signal, error, goal, novelty)


def test_attention_selects_highest_scoring_events_with_fixed_budget():
    selector = SalienceCompetition(capacity=2)
    items = [
        candidate("quiet", 0.1),
        candidate("goal", 0.2, goal=1.0),
        candidate("surprise", 0.3, error=1.0),
        candidate("salient", 1.0),
    ]
    selected = selector.broadcast(items)
    assert len(selected) == 2
    assert {item.signal.source for item in selected} == {"salient", "surprise"}


def test_attention_keeps_stable_order_for_ties():
    selector = SalienceCompetition(capacity=1)
    results = selector.select([candidate("first", 0.5), candidate("second", 0.5)])
    assert results[0].candidate.signal.source == "first"
    assert results[0].selected
    assert not results[1].selected


def test_attention_rejects_invalid_weights_and_candidate_metrics():
    import pytest
    with pytest.raises(ValueError):
        SalienceCompetition(salience_weight=0, prediction_weight=0, goal_weight=0, novelty_weight=0)
    with pytest.raises(ValueError):
        candidate("bad", 0.5, error=-1)
