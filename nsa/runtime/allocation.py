"""Runtime-owned allocation of cognitive effort.

Before each cognitive cycle an allocator chooses how much reasoning to spend.
The runtime records that choice, what it cost and, once the environment resolves
the resulting predictions, how well it worked. Models can read this history but
cannot write it: a proposal has no field that reaches the ledger.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from math import exp, isfinite
from typing import Iterable, Protocol


class Depth(str, Enum):
    FAST = "fast"
    DEEP = "deep"


@dataclass(frozen=True, slots=True)
class StrategyPerformance:
    """Running cost and observed prediction error for one reasoning depth."""

    depth: Depth
    decisions: int = 0
    mean_cost_seconds: float | None = None
    resolved_count: int = 0
    recent_error: float | None = None
    actions_executed: int = 0
    actions_failed: int = 0

    def with_decision(self, cost_seconds: float, *, executed: bool, failed: bool) -> "StrategyPerformance":
        count = self.decisions + 1
        previous = self.mean_cost_seconds
        cost = cost_seconds if previous is None else previous + (cost_seconds - previous) / count
        return replace(
            self,
            decisions=count,
            mean_cost_seconds=cost,
            actions_executed=self.actions_executed + int(executed),
            actions_failed=self.actions_failed + int(failed),
        )

    def with_error(self, error: float, *, alpha: float = 0.2) -> "StrategyPerformance":
        previous = self.recent_error
        recent = error if previous is None else alpha * error + (1.0 - alpha) * previous
        return replace(self, resolved_count=self.resolved_count + 1, recent_error=recent)


@dataclass(frozen=True, slots=True)
class AllocationInputs:
    """Everything an allocator may base a decision on."""

    uncertainty: float
    need_urgency: float
    decision_count: int
    fast: StrategyPerformance
    deep: StrategyPerformance
    # 0.0 or 1.0 when two fast samples were compared; None when not probed.
    disagreement: float | None = None
    # Outcomes of earlier fast steps whose two samples agreed.
    agreed: StrategyPerformance | None = None
    previous_unsupported: bool = False
    # The model's confidence in its fast answer; None when it was not asked first.
    fast_confidence: float | None = None


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """One ledger entry: the choice, why it was made and what followed."""

    decision_id: str
    depth: Depth
    reason: str
    uncertainty: float
    need_urgency: float
    cost_seconds: float
    proposed_urgency: float = 0.0
    prediction_ids: tuple[str, ...] = ()
    errors: tuple[float, ...] = ()
    action_executed: bool = False
    action_error: str | None = None
    retrieved_memory_ids: tuple[str, ...] = ()
    sought_question: str | None = None
    disagreement: float | None = None
    supported: bool | None = None


class CognitiveAllocator(Protocol):
    def decide(self, inputs: AllocationInputs) -> tuple[Depth, str]:
        """Return the depth to use and a short auditable reason."""
        ...


class FixedDepthAllocator:
    """Always choose one depth; the baseline an adaptive policy must beat."""

    def __init__(self, depth: Depth) -> None:
        self.depth = Depth(depth)

    def decide(self, inputs: AllocationInputs) -> tuple[Depth, str]:
        return self.depth, "fixed"


class AdaptiveDepthAllocator:
    """Deterministic fast/deep policy.

    An urgent information need, or a previous answer rejected for lack of
    evidence, always gets deep reasoning. Otherwise, if fast
    samples were compared for this step, disagreement means deep and agreement
    means fast, unless agreed answers have recently been wrong more than
    ``max_agreed_error`` of the time, which also means deep. Without that probe, once both depths have enough resolved
    predictions their recent errors decide, and before that current uncertainty
    decides. Every ``explore_interval``-th decision
    takes the other depth so that neither one stops being measured.

    Errors of the two depths come from different situations, so the comparison
    is a heuristic, not a controlled measurement. ``error_tolerance`` is in the
    same domain-dependent units as the reported prediction errors.
    """

    def __init__(
        self,
        *,
        uncertainty_threshold: float = 0.5,
        urgency_threshold: float = 0.7,
        error_tolerance: float = 0.05,
        min_samples: int = 5,
        explore_interval: int | None = 10,
        max_agreed_error: float = 0.25,
    ) -> None:
        for name, value in (
            ("uncertainty_threshold", uncertainty_threshold),
            ("urgency_threshold", urgency_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not isfinite(error_tolerance) or error_tolerance < 0.0:
            raise ValueError("error_tolerance must be finite and >= 0")
        if min_samples < 1:
            raise ValueError("min_samples must be >= 1")
        if explore_interval is not None and explore_interval < 2:
            raise ValueError("explore_interval must be None or >= 2")
        if not isfinite(max_agreed_error) or max_agreed_error < 0.0:
            raise ValueError("max_agreed_error must be finite and >= 0")
        self.max_agreed_error = max_agreed_error
        self.uncertainty_threshold = uncertainty_threshold
        self.urgency_threshold = urgency_threshold
        self.error_tolerance = error_tolerance
        self.min_samples = min_samples
        self.explore_interval = explore_interval

    def decide(self, inputs: AllocationInputs) -> tuple[Depth, str]:
        if inputs.need_urgency >= self.urgency_threshold:
            return Depth.DEEP, "urgent information need"
        if inputs.previous_unsupported:
            return Depth.DEEP, "previous answer lacked evidence"

        fast, deep = inputs.fast, inputs.deep
        if inputs.disagreement is not None:
            agreed = inputs.agreed
            if inputs.disagreement > 0.0:
                depth, reason = Depth.DEEP, "fast samples disagree"
            elif (
                agreed is not None and agreed.resolved_count >= self.min_samples
                and agreed.recent_error > self.max_agreed_error
            ):
                depth, reason = Depth.DEEP, "agreed fast answers have been wrong"
            else:
                depth, reason = Depth.FAST, "fast samples agree"
        elif min(fast.resolved_count, deep.resolved_count) >= self.min_samples:
            if fast.recent_error <= deep.recent_error + self.error_tolerance:
                depth, reason = Depth.FAST, "deep has not reduced prediction error"
            else:
                depth, reason = Depth.DEEP, "fast has predicted worse"
        elif inputs.uncertainty >= self.uncertainty_threshold:
            depth, reason = Depth.DEEP, "high uncertainty"
        else:
            depth, reason = Depth.FAST, "low uncertainty"

        interval = self.explore_interval
        if interval is not None and inputs.decision_count % interval == interval - 1:
            other = Depth.FAST if depth is Depth.DEEP else Depth.DEEP
            return other, "exploration sample"
        return depth, reason


class ConfidenceAllocator:
    """Answer fast first, and think again when that answer was improbable.

    ``CognitiveProposal.confidence`` must be a measured probability, such as
    ``answer_probability``: models that are asked how sure they are say "certain"
    whether they are right or wrong. A model that reports none always gets deep
    reasoning. ``min_confidence`` depends on the model, so check it on your own cases.
    """

    asks_fast_first = True

    def __init__(self, min_confidence: float = 0.25) -> None:
        if not 0.0 < min_confidence <= 1.0:
            raise ValueError("min_confidence must be in (0, 1]")
        self.min_confidence = min_confidence

    def decide(self, inputs: AllocationInputs) -> tuple[Depth, str]:
        if inputs.previous_unsupported:
            return Depth.DEEP, "previous answer lacked evidence"
        if not inputs.fast_confidence:
            return Depth.DEEP, "fast answer has no confidence"
        if inputs.fast_confidence < self.min_confidence:
            return Depth.DEEP, "fast answer was improbable"
        return Depth.FAST, "fast answer was probable"


def answer_probability(tokens: Iterable[tuple[str, float]], start: int, end: int) -> float:
    """Probability of the text between ``start`` and ``end`` of a reply.

    ``tokens`` are the reply's ``(text, log probability)`` pairs in order, which most
    model servers can return.
    """
    total, position, found = 0.0, 0, False
    for text, logprob in tokens:
        first, position = position, position + len(text)
        if position > start and first < end:
            total, found = total + logprob, True
    return min(1.0, exp(total)) if found else 0.0


__all__ = [
    "AdaptiveDepthAllocator", "AllocationInputs", "CognitiveAllocator", "ConfidenceAllocator",
    "DecisionRecord", "Depth", "FixedDepthAllocator", "StrategyPerformance", "answer_probability",
]
