"""Event-driven orchestration for the continuous sensory substrate.

The runtime updates local predictive state for every observation, then applies
bounded attention to decide which events may be proposed to the CCE. It does
not invoke an LLM and never mutates CCE state directly.
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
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
        self._stopped = False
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

    async def stop(self) -> None:
        """Stop the consumer and wake it if it is waiting for the next event."""
        self._stopped = True
        await self.subscription.close()


__all__ = ["SensoryObservation", "SensoryRegionSnapshot", "SensoryBatchResult", "SensoryRuntime"]
