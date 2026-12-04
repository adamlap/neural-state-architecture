"""Append-only, hash-chained experiment recording and deterministic replay.

The recorder stores the exact typed sensory inputs and caller-supplied elapsed
time for each manual runtime step. It does not persist model outputs or claim
that hardware capture timestamps are reproducible; it makes the recorded input
sequence auditable and replayable against a chosen runtime configuration.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

from nsa.runtime.operating_runtime import NSAOperatingRuntime, OperatingRuntimeStep
from nsa.sensory.signals import Modality, NeuralSignal

SCHEMA_VERSION = 1
_GENESIS = "0" * 64


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _signal_to_dict(signal: NeuralSignal) -> dict[str, Any]:
    try:
        metadata = json.loads(_canonical_json(dict(signal.metadata)))
    except (TypeError, ValueError) as exc:
        raise ValueError("signal metadata must contain only JSON-compatible values") from exc
    return {
        "source": signal.source,
        "modality": signal.modality.value,
        "values": list(signal.values),
        "timestamp": signal.timestamp,
        "confidence": signal.confidence,
        "salience": signal.salience,
        "sequence": signal.sequence,
        "metadata": metadata,
    }


def _signal_from_dict(data: dict[str, Any]) -> NeuralSignal:
    return NeuralSignal(
        source=data["source"],
        modality=Modality(data["modality"]),
        values=tuple(float(value) for value in data["values"]),
        timestamp=float(data["timestamp"]),
        confidence=float(data["confidence"]),
        salience=float(data["salience"]),
        sequence=int(data["sequence"]),
        metadata=data.get("metadata", {}),
    )


@dataclass(frozen=True, slots=True)
class RecordedBatch:
    sequence: int
    dt: float
    signals: tuple[NeuralSignal, ...]
    digest: str


class ExperimentRecorder:
    """Append-only JSONL writer with a SHA-256 hash chain for tamper detection."""

    def __init__(self, path: str | Path, *, experiment_id: str) -> None:
        if not isinstance(experiment_id, str) or not experiment_id.strip():
            raise ValueError("experiment_id must be non-empty")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("x", encoding="utf-8")
        self._sequence = 0
        self._previous_hash = _GENESIS
        self._closed = False
        self._write({
            "type": "header",
            "schema_version": SCHEMA_VERSION,
            "experiment_id": experiment_id,
        })

    def _write(self, payload: dict[str, Any]) -> None:
        canonical = _canonical_json(payload)
        digest = hashlib.sha256((self._previous_hash + canonical).encode("utf-8")).hexdigest()
        envelope = {
            "previous_hash": self._previous_hash,
            "payload": payload,
            "hash": digest,
        }
        self._file.write(_canonical_json(envelope) + "\n")
        self._file.flush()
        self._previous_hash = digest

    def record_batch(self, signals: Sequence[NeuralSignal], *, dt: float) -> None:
        if self._closed:
            raise RuntimeError("recorder is closed")
        elapsed = float(dt)
        if not math.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError("dt must be finite and >= 0")
        payload = {
            "type": "batch",
            "sequence": self._sequence,
            "dt": elapsed,
            "signals": [_signal_to_dict(signal) for signal in signals],
        }
        self._write(payload)
        self._sequence += 1

    def close(self) -> None:
        if not self._closed:
            self._file.close()
            self._closed = True

    def __enter__(self) -> "ExperimentRecorder":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


def read_experiment(path: str | Path) -> tuple[str, tuple[RecordedBatch, ...]]:
    """Read and fully verify a recording before returning any replayable batches."""
    previous_hash = _GENESIS
    experiment_id: str | None = None
    batches: list[RecordedBatch] = []
    expected_sequence = 0
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                envelope = json.loads(line)
                payload = envelope["payload"]
                supplied_previous = envelope["previous_hash"]
                supplied_hash = envelope["hash"]
                if supplied_previous != previous_hash:
                    raise ValueError("broken hash chain")
                actual_hash = hashlib.sha256(
                    (previous_hash + _canonical_json(payload)).encode("utf-8")
                ).hexdigest()
                if supplied_hash != actual_hash:
                    raise ValueError("record hash mismatch")
                if line_number == 1:
                    if payload.get("type") != "header" or payload.get("schema_version") != SCHEMA_VERSION:
                        raise ValueError("unsupported or missing experiment header")
                    experiment_id = payload.get("experiment_id")
                    if not isinstance(experiment_id, str) or not experiment_id:
                        raise ValueError("invalid experiment id")
                else:
                    if payload.get("type") != "batch":
                        raise ValueError("unexpected record type")
                    sequence = payload.get("sequence")
                    if sequence != expected_sequence:
                        raise ValueError("non-contiguous batch sequence")
                    dt = float(payload["dt"])
                    if not math.isfinite(dt) or dt < 0.0:
                        raise ValueError("invalid batch dt")
                    signals = tuple(_signal_from_dict(item) for item in payload["signals"])
                    batches.append(RecordedBatch(sequence, dt, signals, supplied_hash))
                    expected_sequence += 1
                previous_hash = supplied_hash
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid experiment recording at line {line_number}: {exc}") from exc
    if experiment_id is None:
        raise ValueError("experiment recording is empty")
    return experiment_id, tuple(batches)


def replay_experiment(
    path: str | Path,
    runtime: NSAOperatingRuntime,
) -> tuple[OperatingRuntimeStep, ...]:
    """Replay a verified recording through a fresh, ready manual-step runtime."""
    if runtime.lifecycle.value != "ready" or runtime.metrics().processed_batches:
        raise RuntimeError("replay requires a fresh, ready runtime with no prior steps")
    _, batches = read_experiment(path)
    return tuple(runtime.step(batch.signals, dt=batch.dt) for batch in batches)


__all__ = [
    "SCHEMA_VERSION",
    "RecordedBatch",
    "ExperimentRecorder",
    "read_experiment",
    "replay_experiment",
]
