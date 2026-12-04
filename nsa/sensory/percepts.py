"""Habituation: a library of learned percepts, so understanding something once makes recognising it again free.

A percept is a prototype in a sparse feature space (a normalised bag of labels, or any ``{feature: weight}`` mapping) with a name that the *slow*
system (a language or vision model) supplied the first time. Matching is cosine similarity; a hit reuses the name without another slow call.
Prototypes drift toward what they match (exponential moving average) and the least recently seen percept is evicted when the library is full.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from typing import Any, Mapping, Optional


def normalize(vec: Mapping[str, float]) -> dict[str, float]:
    norm = sqrt(sum(v * v for v in vec.values()))
    return {k: v / norm for k, v in vec.items() if v} if norm > 1e-12 else {}


def cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())          # both inputs are L2-normalised


@dataclass
class Percept:
    id: int
    name: Any
    proto: dict[str, float]
    count: int = 1                  # times this percept was matched or created
    since_verified: int = 0         # matches since the slow system last confirmed the name
    last_seen: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


class PerceptLibrary:
    def __init__(self, threshold: float = 0.85, max_percepts: int = 256, learning_rate: float = 0.2) -> None:
        if not 0.0 < threshold <= 1.0 or max_percepts < 1 or not 0.0 < learning_rate <= 1.0:
            raise ValueError("invalid threshold, capacity or learning rate")
        self.threshold, self.max_percepts, self.learning_rate = threshold, max_percepts, learning_rate
        self.percepts: dict[int, Percept] = {}
        self._next = 0

    def match(self, vec: Mapping[str, float]) -> tuple[Optional[Percept], float]:
        """Best prototype and its similarity; the percept is ``None`` below the threshold."""
        v = normalize(vec)
        best, sim = None, 0.0
        for p in self.percepts.values():
            s = cosine(v, p.proto)
            if s > sim:
                best, sim = p, s
        return (best if best is not None and sim >= self.threshold else None), sim

    def add(self, vec: Mapping[str, float], name: Any, now: float = 0.0) -> Percept:
        if len(self.percepts) >= self.max_percepts:
            del self.percepts[min(self.percepts.values(), key=lambda p: p.last_seen).id]
        self._next += 1
        p = Percept(self._next, name, normalize(vec), last_seen=now)
        self.percepts[p.id] = p
        return p

    def reinforce(self, p: Percept, vec: Mapping[str, float], now: float = 0.0) -> None:
        keys = set(p.proto) | set(vec)
        v = normalize(vec)
        p.proto = normalize({k: (1 - self.learning_rate) * p.proto.get(k, 0.0) + self.learning_rate * v.get(k, 0.0) for k in keys})
        p.count += 1
        p.since_verified += 1
        p.last_seen = now

    def __len__(self) -> int:
        return len(self.percepts)
