"""Lightweight stateful dynamics for continuous sensory streams.

These are CPU-friendly reference mechanisms, not claims of biological fidelity.
They use explicit time constants and deterministic numeric state.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, sqrt
from typing import Sequence


def _vector(values: Sequence[float]) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result:
        raise ValueError("vectors must not be empty")
    return result


@dataclass(frozen=True, slots=True)
class FieldSnapshot:
    values: tuple[float, ...]
    elapsed: float
    updates: int


class TrailingField:
    """Leaky multi-dimensional trace with continuous-time exponential decay.

    For elapsed time dt and time constant tau:
        state <- exp(-dt / tau) * state + (1 - exp(-dt / tau)) * input
    The field preserves recent history without retaining an event-by-event list.
    """

    def __init__(self, dimension: int, *, time_constant: float = 0.5):
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        if time_constant <= 0:
            raise ValueError("time_constant must be > 0")
        self.dimension = int(dimension)
        self.time_constant = float(time_constant)
        self._state = (0.0,) * self.dimension
        self._elapsed = 0.0
        self._updates = 0

    @property
    def state(self) -> tuple[float, ...]:
        return self._state

    def update(self, values: Sequence[float], *, dt: float) -> FieldSnapshot:
        incoming = _vector(values)
        if len(incoming) != self.dimension:
            raise ValueError("input dimension does not match field")
        if dt < 0:
            raise ValueError("dt must be >= 0")
        decay = exp(-float(dt) / self.time_constant)
        retain = 1.0 - decay
        self._state = tuple(
            decay * previous + retain * current
            for previous, current in zip(self._state, incoming)
        )
        self._elapsed += float(dt)
        self._updates += 1
        return self.snapshot()

    def snapshot(self) -> FieldSnapshot:
        return FieldSnapshot(self._state, self._elapsed, self._updates)

    def reset(self) -> None:
        self._state = (0.0,) * self.dimension
        self._elapsed = 0.0
        self._updates = 0


@dataclass(frozen=True, slots=True)
class PredictionResult:
    prediction: tuple[float, ...]
    observation: tuple[float, ...]
    error: float
    surprising: bool
    updates: int


class PredictiveRegion:
    """Constant-velocity predictor with an exponentially updated prediction error.

    This is deliberately a transparent baseline. It lets us test whether error-
    gated propagation helps before introducing learned predictors or spiking
    networks.
    """

    def __init__(
        self,
        dimension: int,
        *,
        error_threshold: float = 0.25,
        velocity_learning_rate: float = 0.2,
    ):
        if dimension < 1 or error_threshold < 0:
            raise ValueError("invalid dimension or error_threshold")
        if not 0.0 < velocity_learning_rate <= 1.0:
            raise ValueError("velocity_learning_rate must be in (0, 1]")
        self.dimension = int(dimension)
        self.error_threshold = float(error_threshold)
        self.velocity_learning_rate = float(velocity_learning_rate)
        self._last: tuple[float, ...] | None = None
        self._velocity = (0.0,) * self.dimension
        self._last_dt = 1.0
        self._updates = 0
        self.mean_error = 0.0

    @property
    def velocity(self) -> tuple[float, ...]:
        return self._velocity

    def predict(self, *, dt: float = 1.0) -> tuple[float, ...] | None:
        if self._last is None:
            return None
        return tuple(x + v * dt for x, v in zip(self._last, self._velocity))

    def observe(self, values: Sequence[float], *, dt: float = 1.0) -> PredictionResult:
        observed = _vector(values)
        if len(observed) != self.dimension:
            raise ValueError("input dimension does not match region")
        if dt <= 0:
            raise ValueError("dt must be > 0")
        predicted = self.predict(dt=dt)
        if predicted is None:
            predicted = observed
            error = 0.0
        else:
            error = sqrt(sum((a - b) ** 2 for a, b in zip(observed, predicted)) / self.dimension)
            measured_velocity = tuple(
                (current - previous) / dt
                for current, previous in zip(observed, self._last or observed)
            )
            rate = self.velocity_learning_rate
            self._velocity = tuple(
                (1.0 - rate) * old + rate * new
                for old, new in zip(self._velocity, measured_velocity)
            )
        self._last = observed
        self._last_dt = float(dt)
        self._updates += 1
        self.mean_error = 0.9 * self.mean_error + 0.1 * error
        return PredictionResult(
            prediction=predicted,
            observation=observed,
            error=error,
            surprising=error >= self.error_threshold,
            updates=self._updates,
        )
