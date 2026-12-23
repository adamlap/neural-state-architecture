"""Composable operating runtime for NSA's continuous sensory substrate.

This is a lifecycle and integration boundary, not a second cognitive scheduler.
It composes the canonical sensory event bus/runtime with either the legacy
PersistentCognitiveState adapter or a canonical CCE feedback writer. The model
remains optional and is never invoked by this runtime.
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from time import monotonic
from typing import Callable, Sequence

from nsa.runtime.cce_governed_feedback import GovernedCognitiveFeedback
from nsa.runtime.cce_persistent_state import CognitiveStateSnapshot, PersistentCognitiveState
from nsa.runtime.canonical_feedback import CanonicalCognitiveFeedback, CanonicalCognitiveSnapshot
from nsa.sensory.attention import SalienceCompetition
from nsa.sensory.bus import BackpressurePolicy, NeuralEventBus
from nsa.sensory.cce_bridge import SensoryCCEProposalBridge
from nsa.sensory.runtime import SensoryBatchResult, SensoryRuntime
from nsa.sensory.signals import NeuralSignal


class RuntimeLifecycle(str, Enum):
    """One-way lifecycle for an operating-runtime instance."""

    READY = "ready"
    RUNNING = "running"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class OperatingRuntimeStep:
    """Observable result of one deterministic or asynchronous runtime batch."""

    sensory: SensoryBatchResult
    feedback: tuple[object, ...]
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class OperatingRuntimeMetrics:
    """Small, stable telemetry contract for the future harness UI/API."""

    lifecycle: RuntimeLifecycle
    published_events: int
    accepted_publications: int
    dropped_events: int
    processed_events: int
    processed_batches: int
    selected_events: int
    proposals_applied: int
    last_batch_seconds: float
    elapsed_seconds: float
    last_error: str | None


class NSAOperatingRuntime:
    """Own the lifecycle and composition of NSA's event-driven substrate.

    The runtime deliberately reuses existing components:
    - NeuralEventBus supplies bounded event fan-out and backpressure.
    - SensoryRuntime performs local prediction, trailing-field updates and
      attention selection for every incoming event.
    - GovernedCognitiveFeedback preserves the legacy persistent-state path.
    - CanonicalCognitiveFeedback commits selected proposals through the
      CanonicalCCERuntime writer when configured.

    `step` provides deterministic manual execution for tests and experiments.
    `start`/ `publish` provide continuous asynchronous execution. An instance
    is single-use: after stop it cannot be restarted, which avoids ambiguous
    queue and state-reset semantics. No LLM is required or invoked.
    """

    def __init__(
        self,
        state: PersistentCognitiveState | None = None,
        *,
        canonical_feedback: CanonicalCognitiveFeedback | None = None,
        queue_capacity: int = 256,
        backpressure: BackpressurePolicy = BackpressurePolicy.DROP_OLDEST,
        attention_capacity: int = 8,
        feedback_max_norm: float = 0.25,
        time_constant: float = 0.5,
        batch_size: int = 16,
        max_wait: float = 0.01,
        feedback_dt: float = 0.1,
        on_step: Callable[[OperatingRuntimeStep], object] | None = None,
    ) -> None:
        if queue_capacity < 1 or batch_size < 1:
            raise ValueError("queue_capacity and batch_size must be >= 1")
        if attention_capacity < 1:
            raise ValueError("attention_capacity must be >= 1")
        if max_wait < 0.0 or feedback_dt < 0.0:
            raise ValueError("max_wait and feedback_dt must be >= 0")
        if (state is None) == (canonical_feedback is None):
            raise ValueError("provide exactly one of PersistentCognitiveState or canonical_feedback")
        self.state = state
        self.canonical_feedback = canonical_feedback
        dimension = state.dimension if state is not None else canonical_feedback.dimension
        self.bus = NeuralEventBus(default_capacity=queue_capacity)
        self.subscription = self.bus.subscribe(
            capacity=queue_capacity, policy=backpressure
        )
        self.bridge = SensoryCCEProposalBridge(dimension)
        self.feedback = GovernedCognitiveFeedback(state, max_norm=feedback_max_norm) if state is not None else None
        self.sensory = SensoryRuntime(
            self.subscription,
            attention=SalienceCompetition(capacity=attention_capacity),
            cce_bridge=self.bridge,
            time_constant=time_constant,
        )
        self.batch_size = int(batch_size)
        self.max_wait = float(max_wait)
        self.feedback_dt = float(feedback_dt)
        self.on_step = on_step
        self.lifecycle = RuntimeLifecycle.READY
        self._task: asyncio.Task[None] | None = None
        self._started_at: float | None = None
        self._last_batch_at: float | None = None
        self._last_batch_seconds = 0.0
        self._accepted_publications = 0
        self._selected_events = 0
        self._proposals_applied = 0
        self._last_error: str | None = None

    def publish(self, signal: NeuralSignal) -> int:
        """Publish one typed observation; returns the subscriber acceptance count."""
        if self.lifecycle is RuntimeLifecycle.STOPPED:
            raise RuntimeError("runtime has stopped")
        accepted = self.bus.publish(signal)
        self._accepted_publications += accepted
        return accepted

    def step(
        self, signals: Sequence[NeuralSignal], *, dt: float | None = None
    ) -> OperatingRuntimeStep:
        """Process a batch deterministically without starting background tasks."""
        if self.lifecycle is not RuntimeLifecycle.READY:
            raise RuntimeError("manual step is only available while runtime is ready")
        elapsed = self.feedback_dt if dt is None else float(dt)
        if elapsed < 0.0:
            raise ValueError("dt must be >= 0")
        result = self.sensory.process_batch(list(signals))
        return self._apply_result(result, elapsed)

    def start(self) -> asyncio.Task[None]:
        """Start the asynchronous event consumer; must be called in an event loop."""
        if self.lifecycle is not RuntimeLifecycle.READY:
            raise RuntimeError(f"cannot start runtime in {self.lifecycle.value} state")
        self.lifecycle = RuntimeLifecycle.RUNNING
        self._started_at = monotonic()
        self._last_batch_at = self._started_at
        self._task = asyncio.create_task(
            self.sensory.run(self._handle_batch, batch_size=self.batch_size, max_wait=self.max_wait),
            name="nsa-operating-runtime",
        )
        return self._task

    async def _handle_batch(self, result: SensoryBatchResult) -> None:
        now = monotonic()
        dt = max(0.0, now - (self._last_batch_at or now))
        self._last_batch_at = now
        step = self._apply_result(result, dt)
        if self.on_step is not None:
            callback_result = self.on_step(step)
            if inspect.isawaitable(callback_result):
                await callback_result

    def _apply_result(self, result: SensoryBatchResult, dt: float) -> OperatingRuntimeStep:
        if dt < 0.0:
            raise ValueError("dt must be >= 0")
        started = monotonic()
        if self.canonical_feedback is not None:
            feedback_results = self.canonical_feedback.apply_many(result.proposals, dt=dt)
        else:
            feedback_results = tuple(
                self.feedback.apply(proposal, dt=dt) for proposal in result.proposals
            )
        elapsed = monotonic() - started
        self._selected_events += sum(item.selected for item in result.attention)
        self._proposals_applied += sum(bool(getattr(item, "accepted", False)) for item in feedback_results)
        self._last_batch_seconds = elapsed
        return OperatingRuntimeStep(result, feedback_results, elapsed)

    async def stop(self) -> None:
        """Stop the consumer, close the event bus and make the instance terminal."""
        if self.lifecycle is RuntimeLifecycle.STOPPED:
            return
        try:
            if self.lifecycle is RuntimeLifecycle.READY:
                await self.subscription.close()
            else:
                await self.sensory.stop()
            self.bus.close()
            if self._task is not None:
                await self._task
        finally:
            self.bus.close()
            self.lifecycle = RuntimeLifecycle.STOPPED

    def checkpoint(self) -> dict:
        """Checkpoint a quiescent canonical sensory runtime without queued signals."""
        if self.lifecycle is not RuntimeLifecycle.READY:
            raise RuntimeError("operating runtime must be READY to checkpoint")
        if self.canonical_feedback is None:
            raise RuntimeError("coordinated checkpoints require the canonical CCE writer")
        if not self.subscription._state.queue.empty():
            raise RuntimeError("cannot checkpoint with pending sensory signals")
        return {
            "schema": "nsa.operating-runtime.checkpoint.v1",
            "sensory": self.sensory.checkpoint(),
            "batch_size": self.batch_size,
            "max_wait": self.max_wait,
            "feedback_dt": self.feedback_dt,
            "queue_capacity": self.subscription._state.queue.maxsize,
            "backpressure_policy": self.subscription._state.policy.value,
            "dropped_events": self.subscription.dropped_count,
            "accepted_publications": self._accepted_publications,
            "selected_events": self._selected_events,
            "proposals_applied": self._proposals_applied,
            "bus_published": self.bus.published,
            "bus_rejected": self.bus.rejected,
        }

    def restore_checkpoint(self, checkpoint: dict) -> None:
        """Restore operating and sensory counters after validating writer identity."""
        if self.lifecycle is not RuntimeLifecycle.READY:
            raise RuntimeError("operating runtime must be READY to restore")
        if self.canonical_feedback is None:
            raise RuntimeError("coordinated restore requires the canonical CCE writer")
        required = {
            "schema", "sensory", "batch_size", "max_wait", "feedback_dt",
            "queue_capacity", "backpressure_policy", "dropped_events",
            "accepted_publications", "selected_events", "proposals_applied",
            "bus_published", "bus_rejected",
        }
        if type(checkpoint) is not dict or set(checkpoint) != required:
            raise ValueError("invalid operating runtime checkpoint fields")
        if checkpoint["schema"] != "nsa.operating-runtime.checkpoint.v1":
            raise ValueError("unsupported operating runtime checkpoint schema")
        if type(checkpoint["batch_size"]) is not int or checkpoint["batch_size"] < 1:
            raise ValueError("invalid operating runtime batch_size")
        for name in ("max_wait", "feedback_dt"):
            value = checkpoint[name]
            if type(value) not in (int, float) or not isfinite(value) or value < 0.0:
                raise ValueError(f"invalid operating runtime {name}")
        for name in (
            "queue_capacity", "dropped_events", "accepted_publications",
            "selected_events", "proposals_applied", "bus_published", "bus_rejected",
        ):
            if type(checkpoint[name]) is not int or checkpoint[name] < 0:
                raise ValueError(f"invalid operating runtime {name}")
        if checkpoint["queue_capacity"] != self.subscription._state.queue.maxsize:
            raise ValueError("operating runtime queue capacity mismatch")
        if checkpoint["backpressure_policy"] != self.subscription._state.policy.value:
            raise ValueError("operating runtime backpressure policy mismatch")
        bridge = checkpoint["sensory"].get("bridge") if type(checkpoint["sensory"]) is dict else None
        if type(bridge) is not dict or bridge.get("dimension") != self.canonical_feedback.dimension:
            raise ValueError("canonical cognitive dimension does not match sensory checkpoint")
        # SensoryRuntime validates into temporary state before replacing its live regions.
        self.sensory.restore_checkpoint(checkpoint["sensory"])
        self.bridge = self.sensory.cce_bridge
        self.batch_size = checkpoint["batch_size"]
        self.max_wait = float(checkpoint["max_wait"])
        self.feedback_dt = float(checkpoint["feedback_dt"])
        self.subscription._state.dropped = checkpoint["dropped_events"]
        self._accepted_publications = checkpoint["accepted_publications"]
        self._selected_events = checkpoint["selected_events"]
        self._proposals_applied = checkpoint["proposals_applied"]
        self.bus.published = checkpoint["bus_published"]
        self.bus.rejected = checkpoint["bus_rejected"]

    def region_snapshots(self):
        """Return detached telemetry for each active source/modality region."""
        return self.sensory.region_snapshots()

    def snapshot(self) -> CognitiveStateSnapshot | CanonicalCognitiveSnapshot:
        """Return a detached snapshot from the active canonical cognitive-state owner."""
        if self.canonical_feedback is not None:
            return self.canonical_feedback.snapshot()
        return self.state.snapshot()

    def metrics(self) -> OperatingRuntimeMetrics:
        """Return an immutable metrics snapshot suitable for API serialization."""
        elapsed = (
            max(0.0, monotonic() - self._started_at)
            if self._started_at is not None
            else 0.0
        )
        return OperatingRuntimeMetrics(
            lifecycle=self.lifecycle,
            published_events=self.bus.published,
            accepted_publications=self._accepted_publications,
            dropped_events=self.subscription.dropped_count,
            processed_events=self.sensory.events_processed,
            processed_batches=self.sensory.batches_processed,
            selected_events=self._selected_events,
            proposals_applied=self._proposals_applied,
            last_batch_seconds=self._last_batch_seconds,
            elapsed_seconds=elapsed,
            last_error=self._last_error,
        )


__all__ = [
    "RuntimeLifecycle",
    "OperatingRuntimeStep",
    "OperatingRuntimeMetrics",
    "NSAOperatingRuntime",
]
