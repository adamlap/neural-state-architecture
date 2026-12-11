from __future__ import annotations

import pytest

from nsa.runtime.state_contracts import (
    MemoryKind,
    MemoryRecord,
    MemoryValidation,
    PredictionOutcome,
    PredictionRecord,
    WorkspaceSnapshot,
)


def test_prediction_and_outcome_are_linked_by_identity() -> None:
    prediction = PredictionRecord(
        prediction_id="p-1",
        region_id="vision:camera-1",
        model_version="constant-velocity-v1",
        created_at=10.0,
        horizon_seconds=0.5,
        values=(0.2, 0.8),
        confidence=0.7,
        source_signal_id="s-42",
    )
    outcome = PredictionOutcome(
        prediction_id=prediction.prediction_id,
        observed_at=10.5,
        values=(0.3, 0.7),
        error=0.1,
    )

    assert outcome.prediction_id == prediction.prediction_id
    assert outcome.observed_at >= prediction.created_at


def test_workspace_is_bounded_by_explicit_ids_and_lifecycle() -> None:
    workspace = WorkspaceSnapshot(
        revision=3,
        updated_at=12.0,
        active_task="track-change",
        selected_signal_ids=("s-1", "s-2"),
        expires_at=15.0,
    )
    assert workspace.revision == 3
    assert workspace.expires_at == 15.0


def test_model_derived_memory_can_remain_provisional_with_evidence() -> None:
    memory = MemoryRecord(
        record_id="m-1",
        kind=MemoryKind.PROTOTYPE,
        content="person waving",
        source="assistant-model",
        confidence=0.55,
        validation=MemoryValidation.PROVISIONAL,
        created_at=20.0,
        evidence_ids=("event-1", "event-2"),
        representation=(0.1, 0.2, 0.3),
    )
    assert memory.validation is MemoryValidation.PROVISIONAL
    assert memory.evidence_ids == ("event-1", "event-2")


@pytest.mark.parametrize(
    "factory",
    [
        lambda: PredictionRecord("p", "r", "v", 0.0, 0.0, (1.0,), 0.5),
        lambda: PredictionRecord("p", "r", "v", 0.0, 1.0, (float("nan"),), 0.5),
        lambda: PredictionOutcome("p", 1.0, (1.0,), -0.1),
        lambda: WorkspaceSnapshot(0, 2.0, selected_signal_ids=("s", "s")),
        lambda: MemoryRecord(
            "m", MemoryKind.SEMANTIC, "fact", "model", 1.2,
            MemoryValidation.PROVISIONAL, 0.0,
        ),
    ],
)
def test_invalid_state_contracts_fail_closed(factory) -> None:
    with pytest.raises(ValueError):
        factory()
