"""Typed, modality-neutral signals for the continuous sensory substrate.

Signals carry numeric representations, not mandatory text/token payloads. Adapters
may attach opaque metadata, while the core remains independent of ML frameworks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from time import monotonic
from typing import Mapping


class Modality(str, Enum):
    VISION = "vision"
    AUDIO = "audio"
    TACTILE = "tactile"
    SPATIAL = "spatial"
    TEXT = "text"
    INTERNAL = "internal"


@dataclass(frozen=True, slots=True)
class NeuralSignal:
    """A timestamped continuous observation or internally generated signal."""

    source: str
    modality: Modality
    values: tuple[float, ...]
    timestamp: float = field(default_factory=monotonic)
    confidence: float = 1.0
    salience: float = 0.5
    sequence: int = 0
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("source must not be empty")
        if not self.values:
            raise ValueError("values must contain at least one dimension")
        if not isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if not 0.0 <= self.salience <= 1.0:
            raise ValueError("salience must be in [0, 1]")
        if not all(isfinite(float(value)) for value in self.values):
            raise ValueError("signal values must all be finite")
