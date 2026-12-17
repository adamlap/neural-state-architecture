"""Geometric, outcome-driven strategy selection for persistent cognition.

This selector learns which named strategies tend to work in similar cognitive
contexts. It is intentionally small, deterministic and model-independent.
It recommends; it never executes tools or grants permissions.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from typing import Iterable, Sequence


@dataclass(frozen=True, slots=True)
class StrategyExperience:
    context: tuple[float, ...]
    strategy: str
    reward: float
    cost: float


@dataclass(frozen=True, slots=True)
class StrategyScore:
    strategy: str
    score: float
    expected_reward: float
    expected_cost: float
    confidence: float
    evidence_weight: float


@dataclass(frozen=True, slots=True)
class StrategyRecommendation:
    strategy: str
    score: float
    confidence: float
    evidence_weight: float
    alternatives: tuple[StrategyScore, ...]


@dataclass(frozen=True, slots=True)
class StrategySelectorSnapshot:
    schema_version: int
    experiences: tuple[StrategyExperience, ...]


def _vector(values: Sequence[float]) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or any(not isfinite(value) for value in result):
        raise ValueError("context must be a non-empty finite vector")
    return result


def _unit(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not isfinite(number):
        return default
    return max(0.0, min(1.0, number))


def _ratio(value: object, scale: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return _unit(number / scale)


def encode_runtime_context(state: object, step: object = None) -> tuple[float, ...]:
    """Default bounded, dimension-stable geometric encoding of runtime condition.

    Applications can override this with task-specific latent coordinates.
    The vector intentionally describes the cognitive situation, not the
    generated text or a model's self-reported reward.
    """
    calibration = getattr(state, "prediction_calibration", None)
    self_model = getattr(state, "self_model", None)
    workspace = getattr(state, "workspace", None)
    recent_error = getattr(calibration, "recent_error", None)
    reliability = getattr(calibration, "reliability", None)
    if recent_error is None:
        error_feature = 0.0
    else:
        try:
            error_number = abs(float(recent_error))
            error_feature = _unit(error_number / (1.0 + error_number))
        except (TypeError, ValueError):
            error_feature = 0.0
    return (
        _unit(getattr(state, "uncertainty", 1.0), 1.0),
        _unit(getattr(state, "model_confidence", 0.0)),
        _unit(reliability),
        error_feature,
        _ratio(len(getattr(state, "observations", ())), 128),
        _ratio(len(getattr(state, "beliefs", ())), 512),
        _ratio(len(getattr(state, "predictions", ())), 256),
        _ratio(len(getattr(state, "information_needs", ())), 128),
        _ratio(len(getattr(state, "goals", ())), 128),
        _ratio(len(getattr(state, "memory", ())), 512),
        _ratio(len(getattr(workspace, "selected_signal_ids", ())), 16),
        _unit(getattr(self_model, "confidence", 0.0)),
        _unit(getattr(self_model, "uncertainty", 1.0), 1.0),
        _ratio(getattr(state, "cycle_count", 0), 256),
    )


class GeometricStrategySelector:
    """Choose strategies using locally similar contexts and observed outcomes.

    Each experience associates a compact application-defined cognitive context
    with a strategy and externally evaluated reward/cost. Nearby experiences
    contribute more strongly through an exponential distance kernel.

    A modest exploration bonus prevents the selector from permanently locking
    onto the first strategy that happened to work. All policy parameters and
    the bounded experience history are explicit and checkpointable.
    """

    def __init__(
        self,
        strategies: Iterable[str],
        *,
        history_limit: int = 512,
        temperature: float = 0.25,
        prior_strength: float = 2.0,
        prior_reward: float = 0.5,
        exploration: float = 0.15,
        cost_weight: float = 0.2,
    ) -> None:
        names = tuple(dict.fromkeys(item.strip() for item in strategies))
        if len(names) < 2 or any(not item for item in names):
            raise ValueError("at least two non-empty unique strategies are required")
        if history_limit < 1:
            raise ValueError("history_limit must be positive")
        if not isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not isfinite(prior_strength) or prior_strength <= 0:
            raise ValueError("prior_strength must be finite and positive")
        if not isfinite(prior_reward) or not 0 <= prior_reward <= 1:
            raise ValueError("prior_reward must be in [0, 1]")
        if not isfinite(exploration) or exploration < 0:
            raise ValueError("exploration must be finite and non-negative")
        if not isfinite(cost_weight) or cost_weight < 0:
            raise ValueError("cost_weight must be finite and non-negative")
        self.strategies = names
        self.history_limit = int(history_limit)
        self.temperature = float(temperature)
        self.prior_strength = float(prior_strength)
        self.prior_reward = float(prior_reward)
        self.exploration = float(exploration)
        self.cost_weight = float(cost_weight)
        self._experiences: list[StrategyExperience] = []

    @property
    def experiences(self) -> tuple[StrategyExperience, ...]:
        return tuple(self._experiences)

    def record_outcome(
        self,
        context: Sequence[float],
        strategy: str,
        *,
        reward: float,
        cost: float = 0.0,
    ) -> None:
        if strategy not in self.strategies:
            raise ValueError(f"unknown strategy: {strategy}")
        vector = _vector(context)
        if not isfinite(reward) or not 0.0 <= reward <= 1.0:
            raise ValueError("reward must be finite and in [0, 1]")
        if not isfinite(cost) or not 0.0 <= cost <= 1.0:
            raise ValueError("cost must be finite and in [0, 1]")
        if self._experiences and len(vector) != len(self._experiences[0].context):
            raise ValueError("context vector dimension changed")
        self._experiences.append(StrategyExperience(vector, strategy, float(reward), float(cost)))
        if len(self._experiences) > self.history_limit:
            del self._experiences[:len(self._experiences) - self.history_limit]

    def recommend(self, context: Sequence[float]) -> StrategyRecommendation:
        query = _vector(context)
        if self._experiences and len(query) != len(self._experiences[0].context):
            raise ValueError("context vector dimension changed")

        distances = [
            (self._distance(query, item.context), item)
            for item in self._experiences
        ]
        total_mass = sum(exp(-distance / self.temperature) for distance, _ in distances)
        ranked: list[StrategyScore] = []
        for strategy in self.strategies:
            relevant = [
                (exp(-distance / self.temperature), item)
                for distance, item in distances if item.strategy == strategy
            ]
            mass = sum(weight for weight, _ in relevant)
            reward_sum = sum(weight * item.reward for weight, item in relevant)
            cost_sum = sum(weight * item.cost for weight, item in relevant)
            expected_reward = (
                self.prior_strength * self.prior_reward + reward_sum
            ) / (self.prior_strength + mass)
            expected_cost = cost_sum / mass if mass > 0 else 0.0
            confidence = mass / (mass + self.prior_strength)
            exploration_bonus = self.exploration * sqrt(
                log(1.0 + total_mass) / (1.0 + mass)
            )
            score = expected_reward + exploration_bonus - self.cost_weight * expected_cost
            ranked.append(StrategyScore(
                strategy, score, expected_reward, expected_cost, confidence, mass,
            ))

        ranked.sort(key=lambda item: (-item.score, self.strategies.index(item.strategy)))
        best = ranked[0]
        return StrategyRecommendation(
            best.strategy, best.score, best.confidence, best.evidence_weight,
            tuple(ranked[1:]),
        )

    def snapshot(self) -> StrategySelectorSnapshot:
        return StrategySelectorSnapshot(1, self.experiences)

    def restore(self, snapshot: StrategySelectorSnapshot) -> None:
        if snapshot.schema_version != 1:
            raise ValueError("unsupported strategy-selector snapshot schema")
        if len(snapshot.experiences) > self.history_limit:
            raise ValueError("snapshot exceeds configured history_limit")
        dimension: int | None = None
        for item in snapshot.experiences:
            if item.strategy not in self.strategies:
                raise ValueError(f"snapshot contains unknown strategy: {item.strategy}")
            vector = _vector(item.context)
            if dimension is None:
                dimension = len(vector)
            elif len(vector) != dimension:
                raise ValueError("snapshot context vector dimensions are inconsistent")
            if not isfinite(item.reward) or not 0 <= item.reward <= 1:
                raise ValueError("snapshot reward must be in [0, 1]")
            if not isfinite(item.cost) or not 0 <= item.cost <= 1:
                raise ValueError("snapshot cost must be in [0, 1]")
        self._experiences = list(snapshot.experiences)

    @staticmethod
    def _distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
        if len(left) != len(right):
            raise ValueError("context vector dimension changed")
        return sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)) / len(left))


__all__ = [
    "StrategyExperience", "StrategyScore", "StrategyRecommendation",
    "StrategySelectorSnapshot", "GeometricStrategySelector", "encode_runtime_context",
]
