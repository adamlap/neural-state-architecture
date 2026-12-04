"""Tests for tamper-evident experiment recording and replay."""
import json

import pytest

from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.runtime.experiment_recorder import (
    ExperimentRecorder,
    read_experiment,
    replay_experiment,
)
from nsa.runtime.operating_runtime import NSAOperatingRuntime
from nsa.sensory.signals import Modality, NeuralSignal


def signal(value: float, timestamp: float) -> NeuralSignal:
    return NeuralSignal(
        source="camera-1",
        modality=Modality.VISION,
        values=(value, value / 2),
        timestamp=timestamp,
        confidence=0.9,
        salience=0.8,
        sequence=int(timestamp),
        metadata={"frame": int(timestamp)},
    )


def test_record_and_replay_reproduces_cognitive_state(tmp_path):
    path = tmp_path / "run.jsonl"
    batches = [
        ([signal(0.1, 1.0), signal(0.2, 2.0)], 0.1),
        ([signal(0.9, 3.0)], 0.2),
    ]
    with ExperimentRecorder(path, experiment_id="replay-check") as recorder:
        for signals, dt in batches:
            recorder.record_batch(signals, dt=dt)

    experiment_id, records = read_experiment(path)
    assert experiment_id == "replay-check"
    assert len(records) == 2
    assert records[0].signals[0].metadata["frame"] == 1

    original = NSAOperatingRuntime(PersistentCognitiveState(4))
    replayed = NSAOperatingRuntime(PersistentCognitiveState(4))
    for signals, dt in batches:
        original.step(signals, dt=dt)
    replay_experiment(path, replayed)

    assert replayed.snapshot().update_count == original.snapshot().update_count
    assert replayed.snapshot().working.tolist() == pytest.approx(
        original.snapshot().working.tolist()
    )
    assert replayed.snapshot().goal.tolist() == pytest.approx(
        original.snapshot().goal.tolist()
    )


def test_hash_chain_detects_payload_tampering(tmp_path):
    path = tmp_path / "tampered.jsonl"
    with ExperimentRecorder(path, experiment_id="tamper") as recorder:
        recorder.record_batch([signal(0.5, 1.0)], dt=0.1)

    lines = path.read_text(encoding="utf-8").splitlines()
    envelope = json.loads(lines[1])
    envelope["payload"]["signals"][0]["values"][0] = 0.99
    lines[1] = json.dumps(envelope)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="hash"):
        read_experiment(path)


def test_recorder_rejects_non_finite_dt_and_non_json_metadata(tmp_path):
    path = tmp_path / "invalid.jsonl"
    with ExperimentRecorder(path, experiment_id="validation") as recorder:
        with pytest.raises(ValueError):
            recorder.record_batch([signal(0.1, 1.0)], dt=float("nan"))
        invalid = NeuralSignal(
            source="camera",
            modality=Modality.VISION,
            values=(0.1,),
            metadata={"opaque": object()},
        )
        with pytest.raises(ValueError, match="JSON-compatible"):
            recorder.record_batch([invalid], dt=0.1)


def test_replay_requires_ready_runtime(tmp_path):
    path = tmp_path / "empty-run.jsonl"
    with ExperimentRecorder(path, experiment_id="empty"):
        pass
    runtime = NSAOperatingRuntime(PersistentCognitiveState(4))
    runtime.step([signal(0.1, 1.0)], dt=0.1)
    with pytest.raises(RuntimeError, match="ready"):
        replay_experiment(path, runtime)
