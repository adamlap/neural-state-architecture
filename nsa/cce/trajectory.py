"""Append-only cognitive trajectory for observability and replay."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

from nsa.cce.events import CognitiveEvent, EventKind
from nsa.core.state import CanonicalState
from nsa.core.transition import TransitionReceipt, state_digest


@dataclass(frozen=True)
class TrajectoryRecord:
    step: int
    state_digest: str
    receipt: Optional[TransitionReceipt] = None
    events: Tuple[CognitiveEvent, ...] = ()


class CognitiveTrajectory:
    """In-memory append-only trajectory; persistence can consume its records."""

    def __init__(self, initial_state: CanonicalState) -> None:
        self._records: list[TrajectoryRecord] = [
            TrajectoryRecord(initial_state.step, state_digest(initial_state))
        ]

    @classmethod
    def from_records(cls, records: Iterable[TrajectoryRecord]) -> "CognitiveTrajectory":
        """Rebuild an immutable-record trajectory from verified journal records."""
        snapshot = tuple(records)
        if not snapshot:
            raise ValueError("cannot restore an empty cognitive trajectory")
        previous_step = -1
        for index, record in enumerate(snapshot):
            if not isinstance(record, TrajectoryRecord):
                raise TypeError(f"trajectory record {index} has an invalid type")
            if record.step < 0 or record.step < previous_step:
                raise ValueError(f"trajectory step ordering violated at record {index}")
            if (
                not isinstance(record.state_digest, str)
                or len(record.state_digest) != 64
                or any(ch not in "0123456789abcdef" for ch in record.state_digest)
            ):
                raise ValueError(f"invalid state digest at record {index}")
            previous_step = record.step
        trajectory = cls.__new__(cls)
        trajectory._records = list(snapshot)
        return trajectory

    @property
    def records(self) -> Tuple[TrajectoryRecord, ...]:
        return tuple(self._records)

    @property
    def latest(self) -> TrajectoryRecord:
        return self._records[-1]

    def append(
        self,
        state: CanonicalState,
        *,
        receipt: Optional[TransitionReceipt] = None,
        events: Iterable[CognitiveEvent] = (),
    ) -> TrajectoryRecord:
        record = TrajectoryRecord(state.step, state_digest(state), receipt, tuple(events))
        if record.step < self.latest.step:
            raise ValueError("trajectory step cannot move backwards")
        self._records.append(record)
        return record

    def events(self, kind: Optional[EventKind] = None) -> Tuple[CognitiveEvent, ...]:
        result = [event for record in self._records for event in record.events]
        if kind is not None:
            result = [event for event in result if event.kind == kind]
        return tuple(result)

    def replay_digests(self) -> Tuple[str, ...]:
        return tuple(record.state_digest for record in self._records)

    def clear_after(self, step: int) -> None:
        if step < 0:
            raise ValueError("step must be non-negative")
        self._records = [record for record in self._records if record.step <= step]
        if not self._records:
            raise ValueError("cannot clear the entire trajectory")


__all__ = ["CognitiveTrajectory", "TrajectoryRecord"]
