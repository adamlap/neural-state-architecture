"""Small, provider-neutral decision heads for NSA cognition.

These heads turn already-computed signals into typed decisions without an
autoregressive text-generation step. They do not establish truth, calibrate
probabilities from data, mutate canonical state, or grant execution authority.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, isfinite, log
from typing import Mapping


def _finite_map(values: Mapping[str, float], *, name: str) -> dict[str, float]:
    if not values:
        raise ValueError(f"{name} must not be empty")
    result: dict[str, float] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{name} keys must be non-empty strings")
        number = float(value)
        if not isfinite(number):
            raise ValueError(f"{name} values must be finite")
        result[key] = number
    return result


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + exp(-min(value, 709.0)))
    exponential = exp(max(value, -709.0))
    return exponential / (1.0 + exponential)


@dataclass(frozen=True, slots=True)
class DecisionHeadResult:
    """A typed decision result; confidence is a score, not empirical calibration."""
    head: str
    decision: str
    score: float
    confidence: float | None = None
    probabilities: Mapping[str, float] = field(default_factory=dict)
    abstained: bool = False
    reason: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)


class ChoiceDecisionHead:
    """Select among named alternatives using logits and optional priors/geometry."""

    def __init__(self, *, temperature: float = 1.0, min_probability: float = 0.0,
                 min_margin: float = 0.0, geometry_weight: float = 0.0) -> None:
        if not isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        if not 0.0 <= min_probability <= 1.0:
            raise ValueError("min_probability must be in [0, 1]")
        if not 0.0 <= min_margin <= 1.0:
            raise ValueError("min_margin must be in [0, 1]")
        if not isfinite(geometry_weight):
            raise ValueError("geometry_weight must be finite")
        self.temperature = float(temperature)
        self.min_probability = float(min_probability)
        self.min_margin = float(min_margin)
        self.geometry_weight = float(geometry_weight)

    def decide(self, logits: Mapping[str, float], *,
               priors: Mapping[str, float] | None = None,
               geometry_scores: Mapping[str, float] | None = None) -> DecisionHeadResult:
        values = _finite_map(logits, name="logits")
        prior_values, geometry_values = dict(priors or {}), dict(geometry_scores or {})
        unknown = (set(prior_values) | set(geometry_values)) - set(values)
        if unknown:
            raise ValueError(f"prior/geometry keys are not choices: {sorted(unknown)}")
        for key, prior in prior_values.items():
            if not isfinite(float(prior)) or float(prior) <= 0.0:
                raise ValueError(f"prior for {key!r} must be finite and positive")
        for key, score in geometry_values.items():
            if not isfinite(float(score)):
                raise ValueError(f"geometry score for {key!r} must be finite")
        combined = {
            choice: (logit + log(float(prior_values.get(choice, 1.0)))
                     + self.geometry_weight * float(geometry_values.get(choice, 0.0)))
                    / self.temperature
            for choice, logit in values.items()
        }
        maximum = max(combined.values())
        exponentials = {key: exp(max(-709.0, value - maximum))
                        for key, value in combined.items()}
        denominator = sum(exponentials.values())
        probabilities = {key: value / denominator for key, value in exponentials.items()}
        ranked = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))
        selected, probability = ranked[0]
        margin = probability - (ranked[1][1] if len(ranked) > 1 else 0.0)
        abstained = probability < self.min_probability or margin < self.min_margin
        reason = ("top-choice probability is below min_probability"
                  if probability < self.min_probability else
                  "top-two probability margin is below min_margin" if abstained else "")
        return DecisionHeadResult(
            head="choice", decision="abstain" if abstained else selected,
            score=probability, confidence=probability, probabilities=probabilities,
            abstained=abstained, reason=reason,
            metadata={"selected": selected, "margin": margin,
                      "geometry_used": bool(geometry_values)},
        )


class VerifyDecisionHead:
    """Compare support and contradiction signals; abstain on weak evidence.

    support_probability is a monotonic decision score, not calibrated truth probability.
    """

    def __init__(self, *, temperature: float = 0.15, min_evidence: int = 1,
                 min_margin: float = 0.0) -> None:
        if not isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        if min_evidence < 1:
            raise ValueError("min_evidence must be at least one")
        if not isfinite(min_margin) or min_margin < 0.0:
            raise ValueError("min_margin must be finite and non-negative")
        self.temperature, self.min_evidence = float(temperature), int(min_evidence)
        self.min_margin = float(min_margin)

    def decide(self, *, support: float, contradiction: float,
               evidence_count: int) -> DecisionHeadResult:
        support, contradiction = float(support), float(contradiction)
        if not isfinite(support) or not isfinite(contradiction):
            raise ValueError("support and contradiction must be finite")
        if support < 0.0 or contradiction < 0.0:
            raise ValueError("support and contradiction must be non-negative")
        if evidence_count < 0:
            raise ValueError("evidence_count must be non-negative")
        difference = support - contradiction
        probability = _sigmoid(difference / self.temperature)
        insufficient, ambiguous = (evidence_count < self.min_evidence,
                                   difference == 0.0 or abs(difference) < self.min_margin)
        abstained = insufficient or ambiguous
        reason = ("insufficient evidence count" if insufficient else
                  "support/contradiction margin is too small" if ambiguous else "")
        decision = "abstain" if abstained else ("supported" if difference > 0 else "refuted")
        return DecisionHeadResult(
            head="verify", decision=decision, score=probability,
            confidence=max(probability, 1.0 - probability),
            probabilities={"supported": probability, "refuted": 1.0 - probability},
            abstained=abstained, reason=reason,
            metadata={"support": support, "contradiction": contradiction,
                      "difference": difference, "evidence_count": evidence_count,
                      "support_probability_is_calibrated": False},
        )


class ScoreDecisionHead:
    """Aggregate named [0, 1] signals into a transparent weighted score."""

    def __init__(self, weights: Mapping[str, float], *, threshold: float = 0.5) -> None:
        self.weights = _finite_map(weights, name="weights")
        if any(weight < 0.0 for weight in self.weights.values()):
            raise ValueError("weights must be non-negative")
        if sum(self.weights.values()) <= 0.0:
            raise ValueError("at least one weight must be positive")
        if not isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = float(threshold)

    def decide(self, signals: Mapping[str, float]) -> DecisionHeadResult:
        values = _finite_map(signals, name="signals")
        missing = set(self.weights) - set(values)
        if missing:
            raise ValueError(f"missing score signals: {sorted(missing)}")
        invalid = [key for key in self.weights if not 0.0 <= values[key] <= 1.0]
        if invalid:
            raise ValueError(f"score signals must be in [0, 1]: {invalid}")
        total = sum(self.weights.values())
        score = sum(self.weights[key] * values[key] for key in self.weights) / total
        return DecisionHeadResult(
            head="score", decision="pass" if score >= self.threshold else "fail",
            score=score,
            metadata={"signals": {key: values[key] for key in self.weights},
                      "weights": dict(self.weights), "threshold": self.threshold},
        )


__all__ = ["ChoiceDecisionHead", "DecisionHeadResult", "ScoreDecisionHead",
           "VerifyDecisionHead"]
