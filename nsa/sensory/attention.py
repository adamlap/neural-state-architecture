"""Competitive salience selection for bounded global cognitive broadcasts."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

from nsa.sensory.signals import NeuralSignal


@dataclass(frozen=True, slots=True)
class AttentionCandidate:
    signal: NeuralSignal
    prediction_error: float = 0.0
    goal_relevance: float = 0.0
    novelty: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("prediction_error", self.prediction_error),
            ("goal_relevance", self.goal_relevance),
            ("novelty", self.novelty),
        ):
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")


@dataclass(frozen=True, slots=True)
class AttentionResult:
    candidate: AttentionCandidate
    score: float
    rank: int
    selected: bool


class SalienceCompetition:
    """Select a bounded number of sensory events for global broadcast.

    Local sensory regions remain free to process every event. This selector only
    decides which candidates receive scarce downstream/global processing.
    """

    def __init__(
        self,
        *,
        capacity: int = 4,
        salience_weight: float = 0.35,
        prediction_weight: float = 0.30,
        goal_weight: float = 0.25,
        novelty_weight: float = 0.10,
        reliability_weight: float = 0.0,
    ):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        weights = (salience_weight, prediction_weight, goal_weight, novelty_weight)
        if any(not isfinite(weight) or weight < 0.0 for weight in weights):
            raise ValueError("attention weights must be finite and >= 0")
        if sum(weights) <= 0.0:
            raise ValueError("at least one attention weight must be positive")
        total = sum(weights)
        self.capacity = int(capacity)
        if not isfinite(reliability_weight) or reliability_weight < 0.0:
            raise ValueError("reliability_weight must be finite and >= 0")
        self.weights = tuple(weight / total for weight in weights)
        self.reliability_weight = float(reliability_weight)
        self._source_reliability: dict[str, float] = {}

    def set_source_reliability(self, values: Mapping[str, float]) -> None:
        """Set runtime-derived source reliability used to focus uncertain regions."""
        normalized: dict[str, float] = {}
        for source, reliability in values.items():
            if not isinstance(source, str) or not source:
                raise ValueError("source reliability keys must be non-empty strings")
            if not isfinite(reliability) or not 0.0 <= reliability <= 1.0:
                raise ValueError("source reliability values must be finite and in [0, 1]")
            normalized[source] = float(reliability)
        self._source_reliability = normalized

    def score(self, candidate: AttentionCandidate) -> float:
        salience, prediction, goal, novelty = self.weights
        base_score = (
            salience * candidate.signal.salience
            + prediction * min(1.0, candidate.prediction_error)
            + goal * min(1.0, candidate.goal_relevance)
            + novelty * min(1.0, candidate.novelty)
        )
        reliability = self._source_reliability.get(candidate.signal.source)
        uncertainty_bonus = (
            self.reliability_weight * (1.0 - reliability) * candidate.signal.salience
            if reliability is not None else 0.0
        )
        return base_score + uncertainty_bonus

    def select(self, candidates: list[AttentionCandidate]) -> tuple[AttentionResult, ...]:
        scored = [(self.score(candidate), index, candidate)
                  for index, candidate in enumerate(candidates)]
        # Stable tie-break: preserve input order for equal salience.
        scored.sort(key=lambda item: (-item[0], item[1]))
        return tuple(
            AttentionResult(
                candidate=candidate,
                score=score,
                rank=rank,
                selected=rank <= self.capacity,
            )
            for rank, (score, _, candidate) in enumerate(scored, start=1)
        )

    def broadcast(self, candidates: list[AttentionCandidate]) -> tuple[AttentionCandidate, ...]:
        return tuple(
            result.candidate
            for result in self.select(candidates)
            if result.selected
        )
