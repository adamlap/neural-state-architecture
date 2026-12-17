"""Objective-grounded progress and stagnation detection for persistent cognition.

Progress signals must come from an application-owned evaluator, not from the
language model's claims about its own progress. This module diagnoses a run and
suggests a strategy change; it never executes actions or changes permissions.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Iterable


@dataclass(frozen=True, slots=True)
class ProgressSignal:
    """Externally evaluated evidence about one completed cognitive cycle.

    Evidence and resolved-hypothesis counts are deltas for this cycle, not
    cumulative totals. Uncertainty values, when supplied, are normalized.
    """

    cycle: int
    evidence_added: int = 0
    hypotheses_resolved: int = 0
    uncertainty_before: float | None = None
    uncertainty_after: float | None = None
    novelty: float = 0.0
    strategy: str = "default"
    strategy_reward: float | None = None
    strategy_cost: float = 0.0

    def __post_init__(self) -> None:
        if self.cycle < 1:
            raise ValueError("cycle must be >= 1")
        if self.evidence_added < 0 or self.hypotheses_resolved < 0:
            raise ValueError("progress deltas must be non-negative")
        if not isfinite(self.novelty) or not 0.0 <= self.novelty <= 1.0:
            raise ValueError("novelty must be finite and in [0, 1]")
        if not self.strategy.strip():
            raise ValueError("strategy must be non-empty")
        if self.strategy_reward is not None and (
            not isfinite(self.strategy_reward) or not 0.0 <= self.strategy_reward <= 1.0
        ):
            raise ValueError("strategy_reward must be finite and in [0, 1]")
        if not isfinite(self.strategy_cost) or not 0.0 <= self.strategy_cost <= 1.0:
            raise ValueError("strategy_cost must be finite and in [0, 1]")
        for value in (self.uncertainty_before, self.uncertainty_after):
            if value is not None and (not isfinite(value) or not 0.0 <= value <= 1.0):
                raise ValueError("uncertainty values must be finite and in [0, 1]")
        if (self.uncertainty_before is None) != (self.uncertainty_after is None):
            raise ValueError("uncertainty_before and uncertainty_after must be supplied together")

    @property
    def uncertainty_reduction(self) -> float:
        if self.uncertainty_before is None or self.uncertainty_after is None:
            return 0.0
        return max(0.0, self.uncertainty_before - self.uncertainty_after)

    @property
    def made_progress(self) -> bool:
        return bool(
            self.evidence_added
            or self.hypotheses_resolved
            or self.uncertainty_reduction > 0.0
        )


@dataclass(frozen=True, slots=True)
class ProgressAssessment:
    """A bounded diagnosis and non-binding next-strategy suggestion."""

    cycle: int
    progress_made: bool
    stalled: bool
    stagnant_cycles: int
    repeated_strategy: bool
    suggested_strategy: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class ProgressMonitorSnapshot:
    """Portable monitor state; applications can persist it with goal checkpoints."""

    schema_version: int
    signals: tuple[ProgressSignal, ...]


class PersistentProgressMonitor:
    """Detect repeated non-progress and recommend a different approach.

    A trusted evaluator supplies objective-specific deltas. A strategy
    suggestion is advisory metadata for the next cognitive cycle.
    """

    def __init__(
        self,
        *,
        patience: int = 4,
        history_limit: int = 32,
        strategies: Iterable[str] = (),
        min_uncertainty_reduction: float = 0.01,
    ) -> None:
        if patience < 2:
            raise ValueError("patience must be >= 2")
        if history_limit < patience:
            raise ValueError("history_limit must be >= patience")
        if not isfinite(min_uncertainty_reduction) or min_uncertainty_reduction < 0:
            raise ValueError("min_uncertainty_reduction must be finite and >= 0")
        choices = tuple(dict.fromkeys(item.strip() for item in strategies))
        if any(not item for item in choices):
            raise ValueError("strategies must contain non-empty names")
        self.patience = int(patience)
        self.history_limit = int(history_limit)
        self.strategies = choices
        self.min_uncertainty_reduction = float(min_uncertainty_reduction)
        self._signals: deque[ProgressSignal] = deque(maxlen=self.history_limit)

    @property
    def signals(self) -> tuple[ProgressSignal, ...]:
        return tuple(self._signals)

    def snapshot(self) -> ProgressMonitorSnapshot:
        return ProgressMonitorSnapshot(1, self.signals)

    def restore(self, snapshot: ProgressMonitorSnapshot) -> None:
        if snapshot.schema_version != 1:
            raise ValueError("unsupported progress-monitor snapshot schema")
        if len(snapshot.signals) > self.history_limit:
            raise ValueError("snapshot exceeds configured history_limit")
        cycles = [signal.cycle for signal in snapshot.signals]
        if cycles != sorted(set(cycles)):
            raise ValueError("snapshot cycles must be strictly increasing")
        self._signals = deque(snapshot.signals, maxlen=self.history_limit)

    def record(self, signal: ProgressSignal) -> ProgressAssessment:
        if self._signals and signal.cycle <= self._signals[-1].cycle:
            raise ValueError("progress signals must have strictly increasing cycles")
        self._signals.append(signal)
        window = tuple(self._signals)[-self.patience:]
        stagnant = 0
        for item in reversed(window):
            if item.evidence_added or item.hypotheses_resolved:
                break
            if item.uncertainty_reduction >= self.min_uncertainty_reduction:
                break
            stagnant += 1
        stalled = len(window) == self.patience and stagnant == self.patience
        repeated = (
            len(window) == self.patience
            and len({item.strategy for item in window}) == 1
        )
        suggestion = self._suggest_strategy(window[-1].strategy) if stalled or repeated else None
        if stalled and repeated:
            reason = "no objective progress across the patience window; same strategy repeated"
        elif stalled:
            reason = "no objective progress across the patience window"
        elif repeated:
            reason = "same strategy repeated across the patience window"
        elif signal.made_progress:
            reason = "objective progress observed"
        else:
            reason = "insufficient history to diagnose stagnation"
        return ProgressAssessment(
            cycle=signal.cycle,
            progress_made=signal.made_progress,
            stalled=stalled,
            stagnant_cycles=stagnant,
            repeated_strategy=repeated,
            suggested_strategy=suggestion,
            reason=reason,
        )

    def _suggest_strategy(self, current: str) -> str | None:
        if len(self.strategies) < 2:
            return None
        try:
            index = self.strategies.index(current)
        except ValueError:
            return self.strategies[0]
        return self.strategies[(index + 1) % len(self.strategies)]


__all__ = [
    "ProgressSignal", "ProgressAssessment", "ProgressMonitorSnapshot",
    "PersistentProgressMonitor",
]
