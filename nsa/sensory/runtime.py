"""Event-driven orchestration for the continuous sensory substrate.

The runtime updates local predictive state for every observation, then applies
bounded attention to decide which events may be proposed to the CCE. It does
not invoke an LLM and never mutates CCE state directly.
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import Callable

from nsa.sensory.attention import AttentionCandidate, AttentionResult, SalienceCompetition
from nsa.sensory.bus import BusClosedError, NeuralSubscription
from nsa.sensory.cce_bridge import SensoryCCEProposalBridge
from nsa.sensory.dynamics import FieldSnapshot, PredictionResult, PredictiveRegion, TrailingField
from nsa.sensory.signals import NeuralSignal


@dataclass(frozen=True, slots=True)
class SensoryObservation:
    """Local processing result; produced for every signal, attended or not."""

    signal: NeuralSignal
    prediction: PredictionResult
    field: FieldSnapshot
    novelty: float


@dataclass(frozen=True, slots=True)
class SensoryRegionSnapshot:
    """Detached, read-only status for one source/modality processing region."""

    source: str
    modality: str
    dimension: int
    updates: int
    last_timestamp: float | None
    field: FieldSnapshot
    mean_prediction_error: float
    velocity: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SensoryBatchResult:
    """One bounded processing batch and its optional CCE proposals."""

    observations: tuple[SensoryObservation, ...]
    attention: tuple[AttentionResult, ...]
    proposals: tuple[object, ...]


class SensoryRuntime:
    """Consume sensory events continuously without requiring model inference.

    Local state is partitioned by (source, modality), allowing each sensor stream
    to have its own feature dimension and temporal dynamics. Every event updates
    its local predictor and trailing field. Only the top-k attention results are
    forwarded as optional, proposal-only CCE feedback.
    """

    def __init__(
        self,
        subscription: NeuralSubscription,
        *,
        attention: SalienceCompetition | None = None,
        cce_bridge: SensoryCCEProposalBridge | None = None,
        time_constant: float = 0.5,
        goal_relevance: Callable[[NeuralSignal], float] | None = None,
    ) -> None:
        if time_constant <= 0.0:
            raise ValueError("time_constant must be > 0")
        self.subscription = subscription
        self.attention = attention or SalienceCompetition()
        self.cce_bridge = cce_bridge
        self.time_constant = float(time_constant)
        self.goal_relevance = goal_relevance
        self._regions: dict[tuple[str, str], tuple[TrailingField, PredictiveRegion]] = {}
        self._last_timestamp: dict[tuple[str, str], float] = {}
        self._stopped = False
        self._running = False
        self.batches_processed = 0
        self.events_processed = 0

    def _local_observation(self, signal: NeuralSignal) -> SensoryObservation:
        key = (signal.source, signal.modality.value)
        region = self._regions.get(key)
        if region is None:
            region = (
                TrailingField(len(signal.values), time_constant=self.time_constant),
                PredictiveRegion(len(signal.values)),
            )
            self._regions[key] = region
        field, predictor = region
        previous_timestamp = self._last_timestamp.get(key)
        dt = 1.0 if previous_timestamp is None else max(
            1e-6, signal.timestamp - previous_timestamp
        )
        self._last_timestamp[key] = signal.timestamp
        prediction = predictor.observe(signal.values, dt=dt)
        snapshot = field.update(signal.values, dt=dt)
        novelty = prediction.error / (1.0 + prediction.error)
        return SensoryObservation(signal, prediction, snapshot, novelty)

    def process_batch(self, signals: list[NeuralSignal]) -> SensoryBatchResult:
        """Process a finite batch synchronously; useful for deterministic tests."""
        observations = tuple(self._local_observation(signal) for signal in signals)
        candidates = [
            AttentionCandidate(
                signal=item.signal,
                prediction_error=item.novelty,
                goal_relevance=(
                    self.goal_relevance(item.signal) if self.goal_relevance else 0.0
                ),
                novelty=item.novelty,
            )
            for item in observations
        ]
        attention = self.attention.select(candidates)
        proposals = tuple(
            self.cce_bridge.propose(result)
            for result in attention
            if result.selected and self.cce_bridge is not None
        )
        self.batches_processed += 1
        self.events_processed += len(observations)
        return SensoryBatchResult(observations, attention, proposals)

    def region_snapshots(self) -> tuple[SensoryRegionSnapshot, ...]:
        """Return immutable region telemetry without exposing mutable internals."""
        snapshots = []
        for (source, modality), (field, predictor) in sorted(self._regions.items()):
            snapshots.append(
                SensoryRegionSnapshot(
                    source=source,
                    modality=modality,
                    dimension=field.dimension,
                    updates=field.snapshot().updates,
                    last_timestamp=self._last_timestamp.get((source, modality)),
                    field=field.snapshot(),
                    mean_prediction_error=float(predictor.mean_error),
                    velocity=predictor.velocity,
                )
            )
        return tuple(snapshots)

    def checkpoint(self) -> dict:
        """Return a validated, secret-free snapshot of local sensory dynamics.

        Checkpointing requires a quiescent consumer and an empty subscription
        queue. Pending signals are not silently omitted from a checkpoint.
        """
        queue = self.subscription._state.queue
        if self._running or self._stopped or self.subscription._closed:
            raise RuntimeError("sensory runtime must be active and quiescent to checkpoint")
        if not queue.empty():
            raise RuntimeError("cannot checkpoint with pending sensory signals")
        regions = []
        for (source, modality), (field, predictor) in sorted(self._regions.items()):
            regions.append({
                "source": source,
                "modality": modality,
                "last_timestamp": self._last_timestamp.get((source, modality)),
                "field": {
                    "dimension": field.dimension,
                    "time_constant": field.time_constant,
                    "state": list(field.state),
                    "elapsed": field._elapsed,
                    "updates": field._updates,
                },
                "predictor": {
                    "dimension": predictor.dimension,
                    "error_threshold": predictor.error_threshold,
                    "velocity_learning_rate": predictor.velocity_learning_rate,
                    "last": None if predictor._last is None else list(predictor._last),
                    "velocity": list(predictor.velocity),
                    "last_dt": predictor._last_dt,
                    "updates": predictor._updates,
                    "mean_error": predictor.mean_error,
                },
            })
        attention = {
            "capacity": self.attention.capacity,
            "weights": list(self.attention.weights),
            "reliability_weight": self.attention.reliability_weight,
            "source_reliability": dict(self.attention._source_reliability),
        }
        bridge = None if self.cce_bridge is None else {
            "dimension": self.cce_bridge.dimension,
            "confidence_scale": self.cce_bridge.confidence_scale,
        }
        return {
            "schema": "nsa.sensory-runtime.checkpoint.v1",
            "time_constant": self.time_constant,
            "attention": attention,
            "bridge": bridge,
            "regions": regions,
            "batches_processed": self.batches_processed,
            "events_processed": self.events_processed,
        }

    def restore_checkpoint(self, checkpoint: dict) -> None:
        """Validate a complete sensory checkpoint before replacing live dynamics."""
        queue = self.subscription._state.queue
        if self._running or self._stopped or self.subscription._closed:
            raise RuntimeError("sensory runtime must be active and quiescent to restore")
        if not queue.empty():
            raise RuntimeError("cannot restore with pending sensory signals")
        required = {
            "schema", "time_constant", "attention", "bridge", "regions",
            "batches_processed", "events_processed",
        }
        if type(checkpoint) is not dict or set(checkpoint) != required:
            raise ValueError("invalid sensory checkpoint fields")
        if checkpoint["schema"] != "nsa.sensory-runtime.checkpoint.v1":
            raise ValueError("unsupported sensory checkpoint schema")
        time_constant = checkpoint["time_constant"]
        if type(time_constant) not in (int, float) or not isfinite(time_constant) or time_constant <= 0.0:
            raise ValueError("invalid sensory checkpoint time_constant")
        for name in ("batches_processed", "events_processed"):
            if type(checkpoint[name]) is not int or checkpoint[name] < 0:
                raise ValueError(f"invalid sensory checkpoint {name}")

        raw_attention = checkpoint["attention"]
        if type(raw_attention) is not dict or set(raw_attention) != {
            "capacity", "weights", "reliability_weight", "source_reliability",
        }:
            raise ValueError("invalid sensory attention checkpoint")
        weights = raw_attention["weights"]
        if type(weights) is not list or len(weights) != 4 or any(
            type(value) not in (int, float) or not isfinite(value) or value < 0.0
            for value in weights
        ):
            raise ValueError("invalid sensory attention weights")
        reliability_weight = raw_attention["reliability_weight"]
        if type(reliability_weight) not in (int, float) or not isfinite(reliability_weight) or reliability_weight < 0.0:
            raise ValueError("invalid sensory reliability weight")
        source_reliability = raw_attention["source_reliability"]
        if type(source_reliability) is not dict:
            raise ValueError("invalid sensory source reliability")
        attention = SalienceCompetition(
            capacity=raw_attention["capacity"],
            salience_weight=weights[0],
            prediction_weight=weights[1],
            goal_weight=weights[2],
            novelty_weight=weights[3],
            reliability_weight=float(reliability_weight),
        )
        # The checkpoint stores already-normalized weights. Preserve their exact
        # floating-point representation instead of normalizing a second time.
        attention.weights = tuple(float(value) for value in weights)
        attention.set_source_reliability(source_reliability)

        raw_bridge = checkpoint["bridge"]
        bridge = None
        if raw_bridge is not None:
            if type(raw_bridge) is not dict or set(raw_bridge) != {"dimension", "confidence_scale"}:
                raise ValueError("invalid sensory CCE bridge checkpoint")
            from nsa.sensory.cce_bridge import SensoryCCEProposalBridge
            bridge = SensoryCCEProposalBridge(
                raw_bridge["dimension"], confidence_scale=raw_bridge["confidence_scale"],
            )

        raw_regions = checkpoint["regions"]
        if type(raw_regions) is not list:
            raise ValueError("invalid sensory regions checkpoint")
        regions: dict[tuple[str, str], tuple[TrailingField, PredictiveRegion]] = {}
        last_timestamps: dict[tuple[str, str], float] = {}
        for raw in raw_regions:
            if type(raw) is not dict or set(raw) != {"source", "modality", "last_timestamp", "field", "predictor"}:
                raise ValueError("invalid sensory region checkpoint")
            source, modality = raw["source"], raw["modality"]
            if not isinstance(source, str) or not source or not isinstance(modality, str) or not modality:
                raise ValueError("invalid sensory region identity")
            key = (source, modality)
            if key in regions:
                raise ValueError("duplicate sensory region checkpoint")
            timestamp = raw["last_timestamp"]
            if timestamp is not None and (type(timestamp) not in (int, float) or not isfinite(timestamp)):
                raise ValueError("invalid sensory region timestamp")

            field_data, predictor_data = raw["field"], raw["predictor"]
            if type(field_data) is not dict or set(field_data) != {"dimension", "time_constant", "state", "elapsed", "updates"}:
                raise ValueError("invalid sensory field checkpoint")
            if type(predictor_data) is not dict or set(predictor_data) != {
                "dimension", "error_threshold", "velocity_learning_rate", "last",
                "velocity", "last_dt", "updates", "mean_error",
            }:
                raise ValueError("invalid predictive region checkpoint")
            dimension = field_data["dimension"]
            if type(dimension) is not int or dimension < 1 or predictor_data["dimension"] != dimension:
                raise ValueError("invalid sensory region dimension")
            field_tau = field_data["time_constant"]
            elapsed = field_data["elapsed"]
            updates = field_data["updates"]
            field_state = field_data["state"]
            if type(field_tau) not in (int, float) or not isfinite(field_tau) or field_tau <= 0.0:
                raise ValueError("invalid sensory field time constant")
            if type(elapsed) not in (int, float) or not isfinite(elapsed) or elapsed < 0.0:
                raise ValueError("invalid sensory field elapsed time")
            if type(updates) is not int or updates < 0 or type(field_state) is not list or len(field_state) != dimension:
                raise ValueError("invalid sensory field state")
            if any(type(value) not in (int, float) or not isfinite(value) for value in field_state):
                raise ValueError("non-finite sensory field state")
            field = TrailingField(dimension, time_constant=float(field_tau))
            field._state = tuple(float(value) for value in field_state)
            field._elapsed = float(elapsed)
            field._updates = updates

            error_threshold = predictor_data["error_threshold"]
            velocity_rate = predictor_data["velocity_learning_rate"]
            last_dt = predictor_data["last_dt"]
            predictor_updates = predictor_data["updates"]
            mean_error = predictor_data["mean_error"]
            velocity = predictor_data["velocity"]
            last = predictor_data["last"]
            if type(error_threshold) not in (int, float) or not isfinite(error_threshold) or error_threshold < 0.0:
                raise ValueError("invalid predictive error threshold")
            if type(velocity_rate) not in (int, float) or not isfinite(velocity_rate) or not 0.0 < velocity_rate <= 1.0:
                raise ValueError("invalid predictive velocity learning rate")
            if type(last_dt) not in (int, float) or not isfinite(last_dt) or last_dt <= 0.0:
                raise ValueError("invalid predictive last_dt")
            if type(predictor_updates) is not int or predictor_updates < 0:
                raise ValueError("invalid predictive update count")
            if type(mean_error) not in (int, float) or not isfinite(mean_error) or mean_error < 0.0:
                raise ValueError("invalid predictive mean error")
            if type(velocity) is not list or len(velocity) != dimension or any(
                type(value) not in (int, float) or not isfinite(value) for value in velocity
            ):
                raise ValueError("invalid predictive velocity")
            if last is not None and (type(last) is not list or len(last) != dimension or any(
                type(value) not in (int, float) or not isfinite(value) for value in last
            )):
                raise ValueError("invalid predictive last observation")
            predictor = PredictiveRegion(
                dimension, error_threshold=float(error_threshold),
                velocity_learning_rate=float(velocity_rate),
            )
            predictor._last = None if last is None else tuple(float(value) for value in last)
            predictor._velocity = tuple(float(value) for value in velocity)
            predictor._last_dt = float(last_dt)
            predictor._updates = predictor_updates
            predictor.mean_error = float(mean_error)
            regions[key] = (field, predictor)
            if timestamp is not None:
                last_timestamps[key] = float(timestamp)

        self.time_constant = float(time_constant)
        self.attention = attention
        self.cce_bridge = bridge
        self._regions = regions
        self._last_timestamp = last_timestamps
        self.batches_processed = checkpoint["batches_processed"]
        self.events_processed = checkpoint["events_processed"]

    async def run(
        self,
        on_batch: Callable[[SensoryBatchResult], object] | None = None,
        *,
        batch_size: int = 16,
        max_wait: float = 0.01,
    ) -> None:
        """Continuously drain the subscription into bounded processing batches.

        The first event is awaited without polling. Subsequent events are
        collected until batch_size or max_wait is reached. A slow callback does
        not block producers because the subscription queue remains bounded.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_wait < 0.0:
            raise ValueError("max_wait must be >= 0")
        if self._running:
            raise RuntimeError("sensory consumer is already running")
        self._stopped = False
        self._running = True
        try:
            while not self._stopped:
                try:
                    first = await self.subscription.get()
                except BusClosedError:
                    return
                signals = [first]
                deadline = monotonic() + max_wait
                while len(signals) < batch_size and not self._stopped:
                    remaining = deadline - monotonic()
                    if remaining <= 0.0:
                        break
                    try:
                        signal = await asyncio.wait_for(
                            self.subscription.get(), timeout=remaining
                        )
                    except asyncio.TimeoutError:
                        break
                    except BusClosedError:
                        self._stopped = True
                        break
                    signals.append(signal)
                result = self.process_batch(signals)
                if on_batch is not None:
                    callback_result = on_batch(result)
                    if inspect.isawaitable(callback_result):
                        await callback_result
        finally:
            self._running = False

    async def stop(self) -> None:
        """Stop the consumer and wake it if it is waiting for the next event."""
        self._stopped = True
        await self.subscription.close()


__all__ = ["SensoryObservation", "SensoryRegionSnapshot", "SensoryBatchResult", "SensoryRuntime"]
