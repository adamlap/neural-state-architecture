"""Learned "A is usually followed by B" expectations, and noticing when B does not come.

Seasonal statistics say whether a state is normal for the hour; they cannot see that the door opening was not followed
by the hall light, or the heater switching on was not followed by the temperature rising. ``EventExpectations`` counts,
for each event, which others follow it within a window, compares that with how often they happen anyway, and keeps the
pairs that clearly belong together. When the first happens and the second does not, that is a missed expectation.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class MissedExpectation:
    cause: str
    expected: str
    at: float               # when ``cause`` happened
    probability: float      # how often ``expected`` has followed ``cause``
    bits: float             # surprise of its absence


class EventExpectations:
    def __init__(self, window: float, *, min_support: int = 8, min_probability: float = 0.8, min_lift: float = 3.0,
                 max_events: int = 200, max_pending: int = 256) -> None:
        if window <= 0 or min_support < 1 or not 0 < min_probability <= 1 or min_lift < 1:
            raise ValueError("window > 0, min_support >= 1, 0 < min_probability <= 1, min_lift >= 1")
        self.window, self.min_support, self.min_probability, self.min_lift = window, min_support, min_probability, min_lift
        self.max_events, self.max_pending = max_events, max_pending
        self._count: dict[str, int] = {}
        self._followed: dict[tuple[str, str], int] = {}
        self._first: float | None = None
        self._last: float = 0.0
        self._pending: deque[tuple[float, str, set[str]]] = deque()   # (time, cause, events seen since)

    def observe(self, name: str, at: float) -> list[MissedExpectation]:
        """Record an event; returns expectations that have just run out (also call ``due`` when nothing happens)."""
        if at < self._last:
            raise ValueError("events must arrive in time order")
        missed = self.due(at)
        for _, cause, seen in self._pending:
            if name != cause:
                seen.add(name)
        if name not in self._count and len(self._count) >= self.max_events:
            return missed
        self._count[name] = self._count.get(name, 0) + 1
        self._first = at if self._first is None else self._first
        self._last = at
        self._pending.append((at, name, set()))
        while len(self._pending) > self.max_pending:
            self._close(*self._pending.popleft(), now=None)
        return missed

    def due(self, now: float) -> list[MissedExpectation]:
        missed = []
        while self._pending and now - self._pending[0][0] > self.window:
            missed += self._close(*self._pending.popleft(), now=now)
        return missed

    def _close(self, at: float, cause: str, seen: set[str], now: float | None) -> list[MissedExpectation]:
        rules = self.expectations(cause)                 # judged on what was known before this occurrence
        for other in seen:
            self._followed[(cause, other)] = self._followed.get((cause, other), 0) + 1
        if now is None:
            return []
        return [MissedExpectation(cause, b, at, p, -math.log2(max(1.0 - p, 1e-6))) for b, p in rules.items() if b not in seen]

    def _base_rate(self, name: str) -> float:
        """Chance that ``name`` happens at least once in a random window of this length."""
        span = max(self._last - (self._last if self._first is None else self._first), self.window)
        return 1.0 - math.exp(-self._count.get(name, 0) * self.window / span)

    def expectations(self, cause: str) -> dict[str, float]:
        """Events that reliably follow ``cause``: name -> probability."""
        n = self._count.get(cause, 0)
        if n < self.min_support:
            return {}
        out = {}
        for (a, b), k in self._followed.items():
            if a != cause:
                continue
            p = k / n
            if p >= self.min_probability and p >= self.min_lift * self._base_rate(b):
                out[b] = round(p, 3)
        return out
