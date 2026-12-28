"""Running averages of judgements: how things are overall, and lately."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping

RECENT_WEIGHT = 0.1  # how fast ``recent`` follows new judgements, once there are many
MAX_SIGNALS = 16


@dataclass(frozen=True, slots=True)
class Trend:
    """Two averages of one signal in [-1, 1]. Their difference shows its direction."""

    name: str
    count: int
    overall: float
    recent: float

    def __post_init__(self) -> None:
        if not self.name.strip() or self.count < 1:
            raise ValueError("a trend needs a name and at least one judgement")
        for value in (self.overall, self.recent):
            _check(value)

    @property
    def change(self) -> float:
        """Above zero when recent judgements are higher than usual."""
        return self.recent - self.overall


def _check(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or abs(value) > 1.0:
        raise ValueError("a judgement must be a number in [-1, 1]")
    return float(value)


def observe(trends: tuple[Trend, ...], judgements: Iterable[Mapping[str, float]]) -> tuple[Trend, ...]:
    """Fold judgements, oldest first, into ``trends``."""
    held = {trend.name: trend for trend in trends}
    for judgement in judgements:
        for name, value in judgement.items():
            value, old = _check(value), held.get(name)
            if old is None:
                if len(held) >= MAX_SIGNALS:
                    raise ValueError(f"at most {MAX_SIGNALS} signals can be tracked")
                held[name] = Trend(name, 1, value, value)
            else:
                count = old.count + 1
                # Faster at first; a slow start would lag behind ``overall`` and
                # report the opposite direction.
                weight = max(RECENT_WEIGHT, 2 / (count + 1))
                held[name] = Trend(
                    name, count,
                    old.overall + (value - old.overall) / count,
                    old.recent + weight * (value - old.recent),
                )
    return tuple(held.values())


__all__ = ["MAX_SIGNALS", "RECENT_WEIGHT", "Trend", "observe"]
