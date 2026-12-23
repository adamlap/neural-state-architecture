"""Canonical writer adapter for bounded sensory cognitive feedback.

Unlike the legacy PersistentCognitiveState path, this adapter commits every
accepted proposal through CanonicalCCERuntime. Optimistic step guards prevent
a proposal computed from a stale snapshot from overwriting a newer transition.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, sqrt
from typing import Any, Sequence

from nsa.cce.canonical_runtime import CanonicalCCERuntime, ConcurrentTransitionError, TickInput
from nsa.core.state import CognitiveStateUpdate
from nsa.runtime.cce_governed_feedback import CognitiveFeedbackProposal


@dataclass(frozen=True, slots=True)
class CanonicalFeedbackResult:
    accepted: bool
    clipped_norm: float
    revision_before: int
    revision_after: int
    receipt: Any
    reason: str
    queued: bool = False
    intake_id: str | None = None


@dataclass(frozen=True, slots=True)
class CanonicalCognitiveSnapshot:
    working: tuple[float, ...]
    self_state: tuple[float, ...]
    goal: tuple[float, ...]
    uncertainty: float
    elapsed_seconds: float
    update_count: int
    revision: int


class CanonicalCognitiveFeedback:
    """Apply sensory proposals as revision-guarded canonical CCE transactions."""

    def __init__(
        self,
        runtime: CanonicalCCERuntime,
        dimension: int,
        *,
        max_norm: float = 0.25,
        learning_rate: float = 0.5,
        decay: float = 0.15,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        if not isfinite(max_norm) or max_norm <= 0.0:
            raise ValueError("max_norm must be finite and > 0")
        if not isfinite(learning_rate) or learning_rate < 0.0:
            raise ValueError("learning_rate must be finite and >= 0")
        if not isfinite(decay) or not 0.0 <= decay <= 1.0:
            raise ValueError("decay must be finite and in [0, 1]")
        self.runtime = runtime
        self.dimension = int(dimension)
        self.max_norm = float(max_norm)
        self.learning_rate = float(learning_rate)
        self.decay = float(decay)
        existing = runtime.state.cognitive.dimension
        if existing not in (0, self.dimension):
            raise ValueError("canonical cognitive dimension does not match adapter")

    @property
    def revision(self) -> int:
        return int(self.runtime.state.step)

    def snapshot(self) -> CanonicalCognitiveSnapshot:
        state = self.runtime.state
        channels = state.cognitive
        zeros = tuple(0.0 for _ in range(self.dimension))
        if channels.dimension not in (0, self.dimension):
            raise RuntimeError("canonical cognitive dimension changed unexpectedly")
        return CanonicalCognitiveSnapshot(
            working=channels.working or zeros,
            self_state=channels.self_state or zeros,
            goal=channels.goal or zeros,
            uncertainty=channels.uncertainty,
            elapsed_seconds=channels.elapsed_seconds,
            update_count=channels.update_count,
            revision=state.step,
        )

    def apply(self, proposal: CognitiveFeedbackProposal, *, dt: float) -> CanonicalFeedbackResult:
        if not isfinite(float(dt)) or float(dt) < 0.0:
            raise ValueError("dt must be finite and >= 0")
        if not isfinite(float(proposal.confidence)) or not 0.0 <= float(proposal.confidence) <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        if not isinstance(proposal.source, str) or not proposal.source.strip():
            raise ValueError("source must be non-empty")
        if len(proposal.working_delta) != self.dimension:
            raise ValueError("working_delta dimension does not match canonical cognitive state")
        goal_values = proposal.goal_delta or tuple(0.0 for _ in range(self.dimension))
        if len(goal_values) != self.dimension:
            raise ValueError("goal_delta dimension does not match canonical cognitive state")
        requested = tuple(float(v) * float(proposal.confidence) for v in tuple(proposal.working_delta) + tuple(goal_values))
        if any(not isfinite(v) for v in requested):
            raise ValueError("cognitive feedback values must be finite")
        norm = sqrt(sum(value * value for value in requested))
        scale = min(1.0, self.max_norm / norm) if norm > 0.0 else 1.0
        bounded = tuple(value * scale for value in requested)
        clipped_norm = sqrt(sum(value * value for value in bounded))

        current = self.runtime.state
        channels = current.cognitive
        if channels.dimension not in (0, self.dimension):
            raise ValueError("canonical cognitive dimension does not match proposal")
        update = CognitiveStateUpdate(
            mode="delta",
            working_delta=bounded[:self.dimension],
            goal_delta=bounded[self.dimension:],
            elapsed_seconds=float(dt),
            source=proposal.source,
            expected_step=current.step,
            learning_rate=self.learning_rate,
            decay=self.decay,
        )
        tick = TickInput(
            cognitive_update=update,
            action_id="sensory_feedback",
            reason="bounded selected sensory feedback",
            provenance_source=proposal.source,
        )
        def enqueue_delta() -> CanonicalFeedbackResult:
            # Delta semantics make rebasing explicit and safe: the canonical
            # writer applies the bounded delta to the then-current channels.
            queued_tick = replace(
                tick,
                cognitive_update=replace(update, expected_step=None),
            )
            try:
                intake_id = self.runtime.submit(queued_tick)
            except OverflowError:
                return CanonicalFeedbackResult(
                    accepted=False,
                    clipped_norm=clipped_norm,
                    revision_before=current.step,
                    revision_after=current.step,
                    receipt=None,
                    reason="rejected: canonical CCE intake queue is full",
                )
            return CanonicalFeedbackResult(
                accepted=False,
                clipped_norm=clipped_norm,
                revision_before=current.step,
                revision_after=current.step,
                receipt=None,
                reason="queued: canonical CCE writer is busy or has pending intake",
                queued=True,
                intake_id=intake_id,
            )

        if self.runtime.pending_count:
            return enqueue_delta()
        try:
            tx = self.runtime.tick(tick)
        except ConcurrentTransitionError:
            return enqueue_delta()
        return CanonicalFeedbackResult(
            accepted=bool(tx.receipt.committed),
            clipped_norm=clipped_norm,
            revision_before=current.step,
            revision_after=tx.state.step,
            receipt=tx.receipt,
            reason=tx.receipt.reason,
        )

    def apply_many(
        self, proposals: Sequence[CognitiveFeedbackProposal], *, dt: float,
    ) -> tuple[CanonicalFeedbackResult, ...]:
        return tuple(self.apply(proposal, dt=dt) for proposal in proposals)


__all__ = ["CanonicalCognitiveFeedback", "CanonicalCognitiveSnapshot", "CanonicalFeedbackResult"]
