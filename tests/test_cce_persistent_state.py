from __future__ import annotations

import pytest
import torch

from nsa.runtime.cce_persistent_state import PersistentCognitiveState


def test_state_persists_and_changes_with_observations() -> None:
    state = PersistentCognitiveState(3, learning_rate=1.0, decay=0.5)
    first = state.observe(torch.tensor([1.0, 0.0, 0.0]), dt=1.0)
    second = state.observe(torch.tensor([0.0, 1.0, 0.0]), dt=1.0)

    assert first.update_count == 1
    assert second.update_count == 2
    assert not torch.allclose(first.working, second.working)
    assert torch.linalg.vector_norm(second.self_state).item() > 0.0
    assert second.elapsed_seconds == 2.0


def test_target_channel_is_persistent_and_optional() -> None:
    state = PersistentCognitiveState(2, learning_rate=1.0)
    state.observe(torch.tensor([0.2, 0.4]), dt=1.0, target=torch.tensor([1.0, 0.0]))
    snapshot = state.observe(torch.tensor([0.2, 0.4]), dt=1.0)

    assert torch.allclose(snapshot.goal, torch.tensor([1.0, 0.0]))
    assert 0.0 <= snapshot.uncertainty <= 1.0


def test_nonfinite_observation_fails_closed() -> None:
    state = PersistentCognitiveState(2)
    try:
        state.observe(torch.tensor([float("nan"), 0.0]), dt=1.0)
    except ValueError as exc:
        assert "finite" in str(exc)
    else:
        raise AssertionError("non-finite observation was accepted")


def test_checkpoint_round_trip_restores_all_owned_channels() -> None:
    from dataclasses import replace

    from nsa.normative.state import NormativeState

    source = PersistentCognitiveState(3, decay=0.3, learning_rate=0.7)
    source.observe(torch.tensor([0.2, 0.4, 0.6]), dt=1.5, target=torch.tensor([0.0, 1.0, 0.0]))
    source.set_normative(NormativeState(
        values={"harm": 0.2, "sensitivity": 0.8},
        confidence=0.75,
        source="checkpoint-test",
    ))
    source.update_memory("episode:coffee", 0.9)
    source.update_memory("novelty", 0.25)

    checkpoint = source.checkpoint()
    restored = PersistentCognitiveState(3)
    restored.restore_checkpoint(checkpoint)

    assert restored.dimension == source.dimension
    assert restored._decay == source._decay
    assert restored._learning_rate == source._learning_rate
    assert torch.equal(restored.snapshot().working, source.snapshot().working)
    assert torch.equal(restored.snapshot().self_state, source.snapshot().self_state)
    assert torch.equal(restored.snapshot().goal, source.snapshot().goal)
    assert restored.snapshot().uncertainty == source.snapshot().uncertainty
    assert restored.snapshot().elapsed_seconds == source.snapshot().elapsed_seconds
    assert restored.snapshot().update_count == source.snapshot().update_count
    assert restored.normative == source.normative
    assert restored._memory == source._memory

    # Checkpoint tensors and restored tensors must not alias live state.
    checkpoint.working[0] = 99.0
    assert restored.snapshot().working[0].item() != 99.0
    restored.snapshot().working[1] = 77.0
    assert source.snapshot().working[1].item() != 77.0


def test_restore_from_copies_normative_and_memory_channels() -> None:
    from nsa.normative.state import NormativeState

    source = PersistentCognitiveState(2)
    source.set_normative(NormativeState({"harm": 0.4}, confidence=0.8, source="test"))
    source.update_memory("fact", 0.6)
    target = PersistentCognitiveState(2)
    target.restore_from(source)

    assert target.normative == source.normative
    assert target._memory == {"fact": 0.6}
    source.update_memory("fact", 0.1)
    assert target._memory == {"fact": 0.6}


def test_checkpoint_validation_fails_before_mutating_live_state() -> None:
    from dataclasses import replace

    state = PersistentCognitiveState(2)
    state.observe(torch.tensor([0.3, 0.7]), dt=1.0)
    before = state.checkpoint()
    invalid = replace(before, schema_version=999)

    try:
        state.restore_checkpoint(invalid)
    except ValueError as exc:
        assert "schema" in str(exc)
    else:
        raise AssertionError("unsupported checkpoint schema was accepted")

    assert torch.equal(state.snapshot().working, before.working)
    assert state.snapshot().update_count == before.update_count


def test_state_rejects_nonfinite_time_and_memory_values() -> None:
    state = PersistentCognitiveState(2)
    with pytest.raises(ValueError, match="dt"):
        state.observe(torch.tensor([0.0, 1.0]), dt=float("nan"))
    with pytest.raises(ValueError, match="memory value"):
        state.update_memory("bad", float("inf"))
    with pytest.raises(ValueError, match="memory key"):
        state.update_memory("", 0.5)
