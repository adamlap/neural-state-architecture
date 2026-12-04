import pytest
import torch

from nsa.runtime.cce_governed_feedback import GovernedCognitiveFeedback
from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.sensory.attention import AttentionCandidate, SalienceCompetition
from nsa.sensory.cce_bridge import SensoryCCEProposalBridge
from nsa.sensory.signals import Modality, NeuralSignal


def _attended(selected=True):
    signal = NeuralSignal(
        "camera.front", Modality.VISION, (0.8, 0.2, 0.1),
        confidence=0.9, salience=0.8,
    )
    candidate = AttentionCandidate(signal)
    return SalienceCompetition(capacity=1).select([candidate])[0]


def test_bridge_emits_deterministic_proposal_only_for_selected_events():
    bridge = SensoryCCEProposalBridge(4)
    first = bridge.propose(_attended())
    second = bridge.propose(_attended())
    assert first == second
    assert len(first.working_delta) == 4
    assert first.confidence == pytest.approx(0.9)
    assert first.source == "sensory:camera.front:vision"


def test_bridge_rejects_unselected_events():
    signal = NeuralSignal("camera", Modality.VISION, (1.0,), salience=0.2)
    result = SalienceCompetition(capacity=1).select([
        AttentionCandidate(signal),
        AttentionCandidate(NeuralSignal("other", Modality.AUDIO, (1.0,), salience=0.9)),
    ])[1]
    with pytest.raises(ValueError):
        SensoryCCEProposalBridge(2).propose(result)


def test_proposal_still_requires_governed_feedback_and_is_bounded():
    proposal = SensoryCCEProposalBridge(3).propose(_attended())
    state = PersistentCognitiveState(3, learning_rate=1.0)
    result = GovernedCognitiveFeedback(state, max_norm=0.05).apply(proposal, dt=1.0)
    assert result.accepted
    assert result.clipped_norm <= 0.050001
    assert result.snapshot.update_count == 1
    assert torch.isfinite(result.snapshot.working).all()
