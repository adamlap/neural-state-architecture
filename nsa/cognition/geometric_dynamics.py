"""Learned, low-cost dynamics over NSA cognitive representations.

This module learns how a state vector changes across observed transitions. It is
intentionally provider-neutral and uses only the Python standard library.
It does not infer permissions, verify facts, or mutate the source state.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Sequence


Vector = Sequence[float]
Transition = tuple[Vector, Vector]


def _finite_vector(values: Vector, dimension: int | None = None) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    if not vector or not all(isfinite(value) for value in vector):
        raise ValueError("state vectors must be non-empty and finite")
    if dimension is not None and len(vector) != dimension:
        raise ValueError(f"expected vector dimension {dimension}, got {len(vector)}")
    return vector


@dataclass(frozen=True, slots=True)
class DynamicsFit:
    examples: int
    epochs: int
    initial_mse: float
    final_mse: float


class LearnedGeometricDynamics:
    """A trainable affine transition map in a fixed representation space.

    The learned map is y = W x + b. Batch gradient descent makes the
    transition explicit, inspectable and ablatable. It is a deliberately
    modest first dynamics model, not a claim of a learned manifold or
    general-purpose reasoning.
    """

    def __init__(self, dimension: int, *, learning_rate: float = 0.03,
                 l2: float = 0.0) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not isfinite(l2) or l2 < 0:
            raise ValueError("l2 must be finite and non-negative")
        self.dimension = int(dimension)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self._weights = [[0.0] * dimension for _ in range(dimension)]
        self._bias = [0.0] * dimension
        self.examples_seen = 0

    @property
    def trained(self) -> bool:
        return self.examples_seen > 0

    def predict(self, state: Vector) -> tuple[float, ...]:
        vector = _finite_vector(state, self.dimension)
        return tuple(
            sum(weight * value for weight, value in zip(row, vector, strict=True)) + bias
            for row, bias in zip(self._weights, self._bias, strict=True)
        )

    def transform(self, state: Vector, *, residual: bool = False) -> tuple[float, ...]:
        """Apply learned dynamics; optionally add the prediction as a residual."""
        vector = _finite_vector(state, self.dimension)
        predicted = self.predict(vector)
        if residual:
            return tuple(value + delta for value, delta in zip(vector, predicted, strict=True))
        return predicted

    def mean_squared_error(self, transitions: Iterable[Transition]) -> float:
        pairs = self._validated(transitions)
        if not pairs:
            raise ValueError("at least one transition is required")
        total = 0.0
        for before, after in pairs:
            prediction = self.predict(before)
            total += sum((p - target) ** 2 for p, target in zip(prediction, after, strict=True))
        return total / (len(pairs) * self.dimension)

    def fit(self, transitions: Iterable[Transition], *, epochs: int = 200) -> DynamicsFit:
        pairs = self._validated(transitions)
        if not pairs:
            raise ValueError("at least one transition is required")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        initial = self.mean_squared_error(pairs)
        count = len(pairs)
        rate = self.learning_rate
        for _ in range(epochs):
            grad_w = [[0.0] * self.dimension for _ in range(self.dimension)]
            grad_b = [0.0] * self.dimension
            for before, after in pairs:
                prediction = self.predict(before)
                error = [p - target for p, target in zip(prediction, after, strict=True)]
                for output_index, delta in enumerate(error):
                    grad_b[output_index] += 2.0 * delta / self.dimension
                    for input_index, value in enumerate(before):
                        grad_w[output_index][input_index] += (
                            2.0 * delta * value / self.dimension
                        )
            scale = rate / count
            for output_index in range(self.dimension):
                self._bias[output_index] -= scale * grad_b[output_index]
                for input_index in range(self.dimension):
                    gradient = grad_w[output_index][input_index] / count
                    gradient += self.l2 * self._weights[output_index][input_index]
                    self._weights[output_index][input_index] -= rate * gradient
        self.examples_seen += count
        final = self.mean_squared_error(pairs)
        return DynamicsFit(count, epochs, initial, final)

    def ablate(self, mode: str) -> "LearnedGeometricDynamics":
        """Return a detached model for causal tests: zero or identity dynamics."""
        clone = LearnedGeometricDynamics(
            self.dimension, learning_rate=self.learning_rate, l2=self.l2,
        )
        if mode == "zero":
            pass
        elif mode == "identity":
            for index in range(self.dimension):
                clone._weights[index][index] = 1.0
        else:
            raise ValueError("mode must be 'zero' or 'identity'")
        return clone

    def _validated(self, transitions: Iterable[Transition]) -> tuple[tuple[tuple[float, ...], tuple[float, ...]], ...]:
        pairs = []
        for before, after in transitions:
            pairs.append((
                _finite_vector(before, self.dimension),
                _finite_vector(after, self.dimension),
            ))
        return tuple(pairs)


__all__ = ["DynamicsFit", "LearnedGeometricDynamics"]
