"""Episodic temporal prediction from recurring cognitive-state trajectories.

The model remembers short state histories together with their observed futures.
At inference it retrieves similar histories and reuses their futures, preserving
multiple plausible continuations instead of forcing every situation into one
global transition map. It is deterministic, bounded and standard-library only.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, sqrt
from typing import Iterable, Sequence

from nsa.cognition.geometric_dynamics import _finite_vector


Vector = Sequence[float]
StateSequence = Sequence[Vector]


@dataclass(frozen=True, slots=True)
class TrajectoryCandidate:
    state: tuple[float, ...]
    distance: float
    weight: float


@dataclass(frozen=True, slots=True)
class TemporalPrediction:
    prediction: tuple[float, ...]
    candidates: tuple[TrajectoryCandidate, ...]
    nearest_distance: float
    confidence: float
    used_fallback: bool
    horizon: int


@dataclass(frozen=True, slots=True)
class TrajectoryFit:
    episodes: int
    patterns: int
    discarded_episodes: int


@dataclass(frozen=True, slots=True)
class PredictionError:
    rmse: float
    normalized_error: float


@dataclass(frozen=True, slots=True)
class _Pattern:
    history: tuple[tuple[float, ...], ...]
    future: tuple[tuple[float, ...], ...]


class TemporalTrajectoryMemory:
    """Bounded episodic memory for matching recent state trajectories.

    Each training episode contributes sliding history/future patterns. At
    prediction time, nearest histories vote for a future state. Distant or
    unfamiliar histories use a persistence fallback. This is retrieval-based
    sequence learning, not a recurrent neural network or causal model.
    """

    def __init__(
        self,
        state_dimension: int,
        *,
        history_window: int = 3,
        max_horizon: int = 3,
        max_patterns: int = 20_000,
        max_distance: float = 1.0,
        neighbours: int = 5,
    ) -> None:
        if state_dimension <= 0 or history_window <= 0 or max_horizon <= 0:
            raise ValueError("state_dimension, history_window and max_horizon must be positive")
        if max_patterns <= 0 or neighbours <= 0:
            raise ValueError("max_patterns and neighbours must be positive")
        if not isfinite(max_distance) or max_distance <= 0:
            raise ValueError("max_distance must be finite and positive")
        self.state_dimension = int(state_dimension)
        self.history_window = int(history_window)
        self.max_horizon = int(max_horizon)
        self.max_patterns = int(max_patterns)
        self.max_distance = float(max_distance)
        self.neighbours = int(neighbours)
        self._patterns: list[_Pattern] = []

    @property
    def pattern_count(self) -> int:
        return len(self._patterns)

    @property
    def trained(self) -> bool:
        return bool(self._patterns)

    def fit(self, episodes: Iterable[StateSequence]) -> TrajectoryFit:
        patterns: list[_Pattern] = []
        accepted = 0
        discarded = 0
        for episode in episodes:
            states = tuple(_finite_vector(state, self.state_dimension) for state in episode)
            if len(states) < self.history_window + self.max_horizon:
                discarded += 1
                continue
            accepted += 1
            last_start = len(states) - self.max_horizon
            for target in range(self.history_window, last_start + 1):
                history = states[target - self.history_window:target]
                future = states[target:target + self.max_horizon]
                patterns.append(_Pattern(history, future))
        if not patterns:
            raise ValueError("no episode contains enough states for the configured windows")
        # Keep the most recent patterns when memory is capped.
        self._patterns = patterns[-self.max_patterns:]
        return TrajectoryFit(accepted, len(self._patterns), discarded)

    def predict(self, history: StateSequence, *, horizon: int = 1) -> TemporalPrediction:
        if horizon <= 0 or horizon > self.max_horizon:
            raise ValueError(f"horizon must be between 1 and {self.max_horizon}")
        states = tuple(_finite_vector(state, self.state_dimension) for state in history)
        if len(states) < self.history_window:
            raise ValueError(f"at least {self.history_window} history states are required")
        query = states[-self.history_window:]
        fallback = states[-1]
        if not self._patterns:
            return TemporalPrediction(fallback, (), float("inf"), 0.0, True, horizon)

        ranked = sorted(
            ((self._distance(query, pattern.history), pattern) for pattern in self._patterns),
            key=lambda item: item[0],
        )
        nearest_distance = ranked[0][0]
        if nearest_distance > self.max_distance:
            return TemporalPrediction(
                fallback, (), nearest_distance, 0.0, True, horizon,
            )

        selected = ranked[:self.neighbours]
        raw_weights = [1.0 / (distance + 1e-6) for distance, _ in selected]
        total_weight = sum(raw_weights)
        weights = [weight / total_weight for weight in raw_weights]
        futures = [pattern.future[horizon - 1] for _, pattern in selected]
        prediction = tuple(
            sum(weight * future[index] for weight, future in zip(weights, futures, strict=True))
            for index in range(self.state_dimension)
        )
        spread = sqrt(sum(
            weight * sum((value - prediction[index]) ** 2 for index, value in enumerate(future))
            for weight, future in zip(weights, futures, strict=True)
        ) / self.state_dimension)
        mean_distance = sum(
            weight * distance for weight, (distance, _) in zip(weights, selected, strict=True)
        )
        confidence = exp(-mean_distance) / (1.0 + spread)
        candidates = tuple(
            TrajectoryCandidate(future, distance, weight)
            for (distance, _), future, weight in zip(selected, futures, weights, strict=True)
        )
        return TemporalPrediction(
            prediction, candidates, nearest_distance, confidence, False, horizon,
        )

    @staticmethod
    def measure_error(prediction: Vector, actual: Vector) -> PredictionError:
        predicted = _finite_vector(prediction)
        observed = _finite_vector(actual, len(predicted))
        mse = sum((left - right) ** 2 for left, right in zip(predicted, observed, strict=True))
        rmse = sqrt(mse / len(predicted))
        scale = sqrt(sum(value * value for value in observed) / len(observed))
        return PredictionError(rmse, rmse / max(scale, 1e-8))

    @staticmethod
    def _distance(
        left: StateSequence,
        right: StateSequence,
    ) -> float:
        squared = [
            (a - b) ** 2
            for left_state, right_state in zip(left, right, strict=True)
            for a, b in zip(left_state, right_state, strict=True)
        ]
        return sqrt(sum(squared) / len(squared))


__all__ = [
    "TrajectoryCandidate",
    "TemporalPrediction",
    "TrajectoryFit",
    "PredictionError",
    "TemporalTrajectoryMemory",
]
