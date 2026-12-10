from __future__ import annotations

import json

import pytest
import torch

from nsa.normative.state import NormativeAssessmentMetadata, NormativeState
from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.runtime.checkpoint_io import checkpoint_from_json, checkpoint_to_json


def test_checkpoint_json_round_trip_is_deterministic_and_restorable() -> None:
    state = PersistentCognitiveState(3, decay=0.25, learning_rate=0.8)
    state.observe(torch.tensor([0.1, 0.4, 0.9]), dt=2.0, target=torch.tensor([1.0, 0.0, 0.0]))
    metadata = NormativeAssessmentMetadata(
        assessment_id="assessment-1",
        source="unit-test",
        classifier_version="test-v1",
        timestamp_utc=123.0,
        sequence_id=7,
        policy_version="policy-v1",
        confidence=0.8,
    )
    state.set_normative(NormativeState(
        values={"harm": 0.1, "sensitivity": 0.7},
        confidence=0.85,
        source="unit-test",
        metadata=metadata,
    ))
    state.update_memory("episode:one", 0.75)

    encoded = checkpoint_to_json(state.checkpoint())
    assert encoded == checkpoint_to_json(state.checkpoint())
    decoded = checkpoint_from_json(encoded)

    restored = PersistentCognitiveState(3)
    restored.restore_checkpoint(decoded)
    assert torch.equal(restored.snapshot().working, state.snapshot().working)
    assert torch.equal(restored.snapshot().self_state, state.snapshot().self_state)
    assert torch.equal(restored.snapshot().goal, state.snapshot().goal)
    assert restored.normative == state.normative
    assert restored._memory == state._memory


def test_checkpoint_json_rejects_tampering() -> None:
    state = PersistentCognitiveState(2)
    encoded = checkpoint_to_json(state.checkpoint())
    envelope = json.loads(encoded)
    envelope["payload"]["working"][0] = 123.0

    with pytest.raises(ValueError, match="integrity"):
        checkpoint_from_json(json.dumps(envelope))


def test_checkpoint_json_rejects_unknown_envelope_version() -> None:
    state = PersistentCognitiveState(2)
    envelope = json.loads(checkpoint_to_json(state.checkpoint()))
    envelope["format_version"] = 99

    with pytest.raises(ValueError, match="version"):
        checkpoint_from_json(json.dumps(envelope))


def test_checkpoint_json_rejects_unknown_payload_fields_even_with_valid_digest() -> None:
    import hashlib

    state = PersistentCognitiveState(2)
    envelope = json.loads(checkpoint_to_json(state.checkpoint()))
    envelope["payload"]["unreviewed_field"] = True
    canonical = json.dumps(
        envelope["payload"], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    envelope["sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    with pytest.raises(ValueError, match="payload fields"):
        checkpoint_from_json(json.dumps(envelope))
