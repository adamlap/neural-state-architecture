"""Bounded temporal cross-modal association baseline."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt

from nsa.sensory.signals import NeuralSignal


@dataclass(frozen=True, slots=True)
class AssociationUpdate:
    left_source: str
    right_source: str
    left_modality: str
    right_modality: str
    similarity: float
    strength: float
    observations: int
    temporal_gap: float


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    # Compare overlapping prefixes so heterogeneous encoders can be associated
    # without pretending their coordinate systems are identical.
    size = min(len(left), len(right))
    a, b = left[:size], right[:size]
    na = sqrt(sum(value * value for value in a))
    nb = sqrt(sum(value * value for value in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb)))


class TemporalAssociator:
    """Learns which sources co-occur within a bounded temporal window.

    Association strength is an EMA of non-negative representation similarity.
    This is an exploratory baseline: true cross-modal alignment requires learned
    encoders or a task-defined shared space and is not inferred by this class.
    """

    def __init__(self, *, window_seconds: float = 0.5, learning_rate: float = 0.2,
                 max_pending: int = 128, max_associations: int = 512):
        if (
            not isfinite(window_seconds)
            or not isfinite(learning_rate)
            or window_seconds < 0
            or not 0.0 < learning_rate <= 1.0
        ):
            raise ValueError("invalid temporal window or learning rate")
        if max_pending < 1 or max_associations < 1:
            raise ValueError("capacities must be >= 1")
        self.window_seconds = float(window_seconds)
        self.learning_rate = float(learning_rate)
        self.max_pending = int(max_pending)
        self.max_associations = int(max_associations)
        self._recent: list[NeuralSignal] = []
        self._strengths: dict[tuple[str, str], tuple[float, int]] = {}

    def observe(self, signal: NeuralSignal) -> tuple[AssociationUpdate, ...]:
        self._recent = [
            item for item in self._recent
            if 0.0 <= signal.timestamp - item.timestamp <= self.window_seconds
        ]
        updates: list[AssociationUpdate] = []
        for previous in self._recent:
            if previous.source == signal.source or previous.modality == signal.modality:
                continue
            left, right = sorted((previous.source, signal.source))
            key = (left, right)
            similarity = max(0.0, _cosine(previous.values, signal.values))
            old_strength, count = self._strengths.get(key, (0.0, 0))
            strength = (1.0 - self.learning_rate) * old_strength + self.learning_rate * similarity
            count += 1
            if key not in self._strengths and len(self._strengths) >= self.max_associations:
                weakest = min(self._strengths, key=lambda candidate: self._strengths[candidate][0])
                del self._strengths[weakest]
            self._strengths[key] = (strength, count)
            updates.append(AssociationUpdate(
                left_source=left,
                right_source=right,
                left_modality=previous.modality.value if previous.source == left else signal.modality.value,
                right_modality=signal.modality.value if signal.source == right else previous.modality.value,
                similarity=similarity,
                strength=strength,
                observations=count,
                temporal_gap=abs(signal.timestamp - previous.timestamp),
            ))
        self._recent.append(signal)
        if len(self._recent) > self.max_pending:
            self._recent = self._recent[-self.max_pending:]
        return tuple(updates)

    def strength(self, source_a: str, source_b: str) -> float:
        key = tuple(sorted((source_a, source_b)))
        return self._strengths.get(key, (0.0, 0))[0]

    @property
    def association_count(self) -> int:
        return len(self._strengths)

    def reset(self) -> None:
        self._recent.clear()
        self._strengths.clear()
