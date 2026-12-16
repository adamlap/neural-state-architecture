"""Context-routed local dynamics for recurring NSA state transitions.

A small mixture of affine experts. Context selects a previously observed
transition regime; unknown contexts fall back to persistence rather than
extrapolating an unrelated expert.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Iterable, Sequence

from nsa.cognition.geometric_dynamics import (
    DynamicsFit,
    LearnedGeometricDynamics,
    Transition,
    Vector,
    _finite_vector,
)


@dataclass(frozen=True, slots=True)
class ContextualTransition:
    context: Vector
    before: Vector
    after: Vector


@dataclass(frozen=True, slots=True)
class ContextualDynamicsFit:
    regimes: int
    examples: int
    expert_fits: tuple[DynamicsFit, ...]


@dataclass(frozen=True, slots=True)
class DynamicsRoute:
    prediction: tuple[float, ...]
    regime_id: int | None
    context_distance: float
    confidence: float
    used_fallback: bool


@dataclass(slots=True)
class _Regime:
    centroid: tuple[float, ...]
    count: int
    model: LearnedGeometricDynamics


class ContextualGeometricDynamics:
    """Route transitions to local affine models using explicit context vectors.

    Regimes are formed by deterministic online clustering of training contexts.
    At inference, the nearest regime is used only inside max_context_distance.
    Outside that radius the model returns the unchanged state (persistence
    fallback), making unfamiliar-context behaviour conservative and visible.
    Context dimensions/scales must be stable across training and inference.
    """

    def __init__(
        self,
        state_dimension: int,
        context_dimension: int,
        *,
        max_context_distance: float = 0.35,
        learning_rate: float = 0.03,
        l2: float = 0.0,
    ) -> None:
        if state_dimension <= 0 or context_dimension <= 0:
            raise ValueError("state and context dimensions must be positive")
        if not isfinite(max_context_distance) or max_context_distance <= 0:
            raise ValueError("max_context_distance must be finite and positive")
        self.state_dimension = int(state_dimension)
        self.context_dimension = int(context_dimension)
        self.max_context_distance = float(max_context_distance)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self._regimes: list[_Regime] = []

    @property
    def regime_count(self) -> int:
        return len(self._regimes)

    @property
    def trained(self) -> bool:
        return bool(self._regimes)

    def fit(
        self,
        examples: Iterable[ContextualTransition | tuple[Vector, Vector, Vector]],
        *,
        epochs: int = 300,
    ) -> ContextualDynamicsFit:
        rows = []
        for item in examples:
            if isinstance(item, ContextualTransition):
                context, before, after = item.context, item.before, item.after
            else:
                context, before, after = item
            rows.append((
                _finite_vector(context, self.context_dimension),
                _finite_vector(before, self.state_dimension),
                _finite_vector(after, self.state_dimension),
            ))
        if not rows:
            raise ValueError("at least one contextual transition is required")
        if epochs <= 0:
            raise ValueError("epochs must be positive")

        # Rebuild from the supplied dataset so repeated fit calls are reproducible.
        clusters: list[dict[str, object]] = []
        for context, before, after in rows:
            nearest_index = None
            nearest_distance = float("inf")
            for index, cluster in enumerate(clusters):
                centroid = cluster["centroid"]
                distance = self._distance(context, centroid)  # type: ignore[arg-type]
                if distance < nearest_distance:
                    nearest_index, nearest_distance = index, distance
            if nearest_index is None or nearest_distance > self.max_context_distance:
                clusters.append({"centroid": context, "contexts": [context], "pairs": [(before, after)]})
            else:
                cluster = clusters[nearest_index]
                contexts = cluster["contexts"]
                pairs = cluster["pairs"]
                assert isinstance(contexts, list) and isinstance(pairs, list)
                contexts.append(context)
                pairs.append((before, after))
                cluster["centroid"] = tuple(
                    sum(point[i] for point in contexts) / len(contexts)
                    for i in range(self.context_dimension)
                )

        self._regimes = []
        fits = []
        for cluster in clusters:
            pairs = cluster["pairs"]
            centroid = cluster["centroid"]
            assert isinstance(pairs, list) and isinstance(centroid, tuple)
            model = LearnedGeometricDynamics(
                self.state_dimension,
                learning_rate=self.learning_rate,
                l2=self.l2,
            )
            fits.append(model.fit(pairs, epochs=epochs))
            self._regimes.append(_Regime(centroid, len(pairs), model))
        return ContextualDynamicsFit(len(self._regimes), len(rows), tuple(fits))

    def route(self, context: Vector, state: Vector) -> DynamicsRoute:
        context_vector = _finite_vector(context, self.context_dimension)
        state_vector = _finite_vector(state, self.state_dimension)
        if not self._regimes:
            return DynamicsRoute(state_vector, None, float("inf"), 0.0, True)

        distances = [
            self._distance(context_vector, regime.centroid)
            for regime in self._regimes
        ]
        index = min(range(len(distances)), key=distances.__getitem__)
        distance = distances[index]
        if distance > self.max_context_distance:
            return DynamicsRoute(state_vector, None, distance, 0.0, True)

        confidence = max(0.0, 1.0 - distance / self.max_context_distance)
        prediction = self._regimes[index].model.predict(state_vector)
        return DynamicsRoute(prediction, index, distance, confidence, False)

    def predict(self, context: Vector, state: Vector) -> tuple[float, ...]:
        """Predict the next state; return persistence for an unknown context."""
        return self.route(context, state).prediction

    @staticmethod
    def _distance(left: Vector, right: Vector) -> float:
        return sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


__all__ = [
    "ContextualTransition",
    "ContextualDynamicsFit",
    "DynamicsRoute",
    "ContextualGeometricDynamics",
]
