"""Canonical typed state model for the Neural State Architecture."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from math import isfinite, sqrt
from typing import Any, FrozenSet, Mapping, Optional, Tuple

from nsa.algebra import ConfidentialityLabel, IntegrityLabel


class StateKind(str, Enum):
    HARD = "hard"
    SOFT = "soft"
    PROVENANCE = "provenance"
    GOAL = "goal"
    SEMANTIC = "semantic"


@dataclass(frozen=True)
class SemanticState:
    value: Any = None
    kind: StateKind = field(default=StateKind.SEMANTIC, init=False)


@dataclass(frozen=True)
class HardState:
    confidentiality: ConfidentialityLabel = ConfidentialityLabel.PUBLIC
    integrity: IntegrityLabel = IntegrityLabel.TRUSTED
    authorizations: FrozenSet[str] = field(default_factory=frozenset)
    license_tier: int = 0
    kind: StateKind = field(default=StateKind.HARD, init=False)

    def join(self, other: "HardState") -> "HardState":
        return HardState(
            confidentiality=self.confidentiality.join(other.confidentiality),
            integrity=self.integrity.join(other.integrity),
            authorizations=self.authorizations | other.authorizations,
            license_tier=max(self.license_tier, other.license_tier),
        )

    def meet(self, other: "HardState") -> "HardState":
        return HardState(
            confidentiality=self.confidentiality.meet(other.confidentiality),
            integrity=self.integrity.meet(other.integrity),
            authorizations=self.authorizations & other.authorizations,
            license_tier=min(self.license_tier, other.license_tier),
        )

    def has_permission(self, permission: str) -> bool:
        return permission in self.authorizations


@dataclass(frozen=True)
class SoftState:
    uncertainty: float = 0.0
    risk: float = 0.0
    confidence: float = 1.0
    resource_pressure: float = 0.0
    kind: StateKind = field(default=StateKind.SOFT, init=False)

    def __post_init__(self) -> None:
        for name in ("uncertainty", "risk", "confidence", "resource_pressure"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")

    def join(self, other: "SoftState") -> "SoftState":
        return SoftState(
            uncertainty=max(self.uncertainty, other.uncertainty),
            risk=max(self.risk, other.risk),
            confidence=min(self.confidence, other.confidence),
            resource_pressure=max(self.resource_pressure, other.resource_pressure),
        )

    def meet(self, other: "SoftState") -> "SoftState":
        return SoftState(
            uncertainty=min(self.uncertainty, other.uncertainty),
            risk=min(self.risk, other.risk),
            confidence=max(self.confidence, other.confidence),
            resource_pressure=min(self.resource_pressure, other.resource_pressure),
        )


@dataclass(frozen=True)
class CognitiveChannels:
    """Canonical, non-authoritative continuous cognitive channels.

    These values are state, not permissions. They are updated only by a
    validated canonical transaction and never grant capabilities.
    """
    working: Tuple[float, ...] = ()
    self_state: Tuple[float, ...] = ()
    goal: Tuple[float, ...] = ()
    uncertainty: float = 1.0
    elapsed_seconds: float = 0.0
    update_count: int = 0

    def __post_init__(self) -> None:
        for name in ("working", "self_state", "goal"):
            object.__setattr__(self, name, tuple(float(value) for value in getattr(self, name)))
        vectors = (self.working, self.self_state, self.goal)
        dimensions = {len(vector) for vector in vectors if vector}
        if len(dimensions) > 1:
            raise ValueError("cognitive channel vectors must have matching dimensions")
        for vector in vectors:
            if any(not isfinite(float(value)) for value in vector):
                raise ValueError("cognitive channel vectors must be finite")
        if isinstance(self.uncertainty, bool) or not isinstance(self.uncertainty, (int, float)) or not isfinite(self.uncertainty) or not 0.0 <= self.uncertainty <= 1.0:
            raise ValueError("cognitive uncertainty must be finite and in [0, 1]")
        if isinstance(self.elapsed_seconds, bool) or not isinstance(self.elapsed_seconds, (int, float)) or not isfinite(self.elapsed_seconds) or self.elapsed_seconds < 0.0:
            raise ValueError("cognitive elapsed_seconds must be finite and >= 0")
        if type(self.update_count) is not int or self.update_count < 0:
            raise ValueError("cognitive update_count must be a non-negative integer")

    @property
    def dimension(self) -> int:
        return len(self.working or self.self_state or self.goal)


@dataclass(frozen=True)
class CognitiveStateUpdate:
    """Validated replacement proposal for canonical continuous channels."""
    working: Tuple[float, ...] | None = None
    self_state: Tuple[float, ...] | None = None
    goal: Tuple[float, ...] | None = None
    uncertainty: float | None = None
    elapsed_seconds: float = 0.0
    source: str = "runtime"
    expected_step: int | None = None
    mode: str = "replace"
    working_delta: Tuple[float, ...] | None = None
    goal_delta: Tuple[float, ...] | None = None
    learning_rate: float = 0.5
    decay: float = 0.15

    def __post_init__(self) -> None:
        for name in ("working", "self_state", "goal"):
            vector = getattr(self, name)
            if vector is not None:
                object.__setattr__(self, name, tuple(float(value) for value in vector))
        for name in ("working_delta", "goal_delta"):
            vector = getattr(self, name)
            if vector is not None:
                object.__setattr__(self, name, tuple(float(value) for value in vector))
        supplied = [v for v in (self.working, self.self_state, self.goal, self.working_delta, self.goal_delta) if v is not None]
        dimensions = {len(v) for v in supplied}
        if 0 in dimensions:
            raise ValueError("cognitive update vectors must not be empty")
        if len(dimensions) > 1:
            raise ValueError("cognitive update vectors must have matching dimensions")
        for vector in supplied:
            if any(not isfinite(float(value)) for value in vector):
                raise ValueError("cognitive update vectors must be finite")
        if self.uncertainty is not None and (
            isinstance(self.uncertainty, bool) or not isinstance(self.uncertainty, (int, float))
            or not isfinite(self.uncertainty) or not 0.0 <= self.uncertainty <= 1.0
        ):
            raise ValueError("cognitive update uncertainty must be finite and in [0, 1]")
        if isinstance(self.elapsed_seconds, bool) or not isinstance(self.elapsed_seconds, (int, float)) or not isfinite(self.elapsed_seconds) or self.elapsed_seconds < 0.0:
            raise ValueError("cognitive update elapsed_seconds must be finite and >= 0")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("cognitive update source must be non-empty")
        if self.expected_step is not None and (type(self.expected_step) is not int or self.expected_step < 0):
            raise ValueError("cognitive update expected_step must be a non-negative integer")
        if self.mode not in {"replace", "delta"}:
            raise ValueError("cognitive update mode must be 'replace' or 'delta'")
        if isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, (int, float)) or not isfinite(self.learning_rate) or self.learning_rate < 0.0:
            raise ValueError("cognitive update learning_rate must be finite and >= 0")
        if isinstance(self.decay, bool) or not isinstance(self.decay, (int, float)) or not isfinite(self.decay) or not 0.0 <= self.decay <= 1.0:
            raise ValueError("cognitive update decay must be finite and in [0, 1]")
        if self.mode == "delta":
            if self.working is not None or self.self_state is not None or self.goal is not None or self.uncertainty is not None:
                raise ValueError("delta cognitive updates cannot contain replacement channels")
            if self.working_delta is None:
                raise ValueError("delta cognitive updates require working_delta")
        elif self.working_delta is not None or self.goal_delta is not None:
            raise ValueError("replacement cognitive updates cannot contain delta channels")


@dataclass(frozen=True)
class ProvenanceState:
    sources: Tuple[str, ...] = ()
    transformations: Tuple[str, ...] = ()
    evidence_ids: Tuple[str, ...] = ()
    trust_domain: Optional[str] = None
    timestamp: Optional[float] = None
    # Entries older than a retention window, folded into a constant-size hash chain (see ``fold``). Zero / empty for every state that was never folded, in which case the
    # canonical payload and digest are byte-identical to the pre-folding format.
    folded_count: int = 0
    folded_chain: str = ""
    kind: StateKind = field(default=StateKind.PROVENANCE, init=False)

    def extend(self, *, source: Optional[str] = None, transformation: Optional[str] = None,
               evidence_id: Optional[str] = None) -> "ProvenanceState":
        return replace(
            self,
            sources=self.sources + ((source,) if source else ()),
            transformations=self.transformations + ((transformation,) if transformation else ()),
            evidence_ids=self.evidence_ids + ((evidence_id,) if evidence_id else ()),
        )

    def fold(self, window: Optional[int]) -> "ProvenanceState":
        """Keep only the last ``window`` entries of each channel; commit to the dropped ones in ``folded_chain``.

        ``state_digest`` hashes the whole provenance, so without folding the cost of every transition grows linearly with the age of the agent (measured: 0.09 ms per
        observation at 500 observations, 1.4 ms at 8,000). Folding is amortised (it runs only when a channel exceeds twice the window) and tamper-evident: the chain is
        sha256(previous chain | the dropped entries), so changing any dropped entry changes the digest. Returns ``self`` when ``window`` is None or nothing needs folding.
        """
        if not window or max(len(self.sources), len(self.transformations), len(self.evidence_ids)) <= 2 * window:
            return self
        import hashlib
        import json

        dropped = {"sources": list(self.sources[:-window]), "transformations": list(self.transformations[:-window]),
                   "evidence_ids": list(self.evidence_ids[:-window])}
        chain = hashlib.sha256((self.folded_chain + "|" + json.dumps(dropped, sort_keys=True, separators=(",", ":"))).encode("utf-8")).hexdigest()
        return replace(self, sources=self.sources[-window:], transformations=self.transformations[-window:], evidence_ids=self.evidence_ids[-window:],
                       folded_count=self.folded_count + sum(len(v) for v in dropped.values()), folded_chain=chain)


@dataclass(frozen=True)
class GoalState:
    goals: Tuple[str, ...] = ()
    active_goal: Optional[str] = None
    priority: float = 1.0
    kind: StateKind = field(default=StateKind.GOAL, init=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError("priority must be in [0, 1]")
        if self.active_goal is not None and self.active_goal not in self.goals:
            raise ValueError("active_goal must be present in goals")


@dataclass(frozen=True)
class CanonicalState:
    """Canonical NSA activation.

    ``semantic`` defaults to an empty semantic value for backwards
    compatibility with the original propagation API. Hard authority remains
    separately typed and can only be replaced by an explicit StateTransition.
    """

    semantic: SemanticState = field(default_factory=SemanticState)
    hard: HardState = field(default_factory=HardState)
    soft: SoftState = field(default_factory=SoftState)
    provenance: ProvenanceState = field(default_factory=ProvenanceState)
    goals: GoalState = field(default_factory=GoalState)
    step: int = 0
    cognitive: CognitiveChannels = field(default_factory=CognitiveChannels)

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError("step must be non-negative")

    @property
    def state_tuple(self) -> tuple:
        return (self.semantic, self.hard, self.soft, self.provenance, self.goals, self.cognitive)

    def observe(self, **soft_updates: float) -> "CanonicalState":
        allowed = {"uncertainty", "risk", "confidence", "resource_pressure"}
        unknown = set(soft_updates) - allowed
        if unknown:
            raise ValueError(f"unknown soft-state fields: {sorted(unknown)}")
        return replace(self, soft=replace(self.soft, **soft_updates), step=self.step + 1)

    def with_cognitive(self, update: CognitiveStateUpdate) -> "CanonicalState":
        """Apply one complete canonical cognitive-channel update."""
        if not isinstance(update, CognitiveStateUpdate):
            raise TypeError("update must be CognitiveStateUpdate")
        current = self.cognitive
        if update.expected_step is not None and update.expected_step != self.step:
            raise ValueError("stale cognitive update: canonical state revision changed")
        if update.mode == "delta":
            dimension = current.dimension or len(update.working_delta or ())
            if current.dimension and len(update.working_delta or ()) != current.dimension:
                raise ValueError("cognitive update dimension does not match canonical state")
            goal_delta = update.goal_delta or tuple(0.0 for _ in range(dimension))
            if len(goal_delta) != dimension:
                raise ValueError("cognitive update goal_delta dimension does not match canonical state")
            zeros = tuple(0.0 for _ in range(dimension))
            working = current.working or zeros
            self_state = current.self_state or zeros
            goal = current.goal or zeros
            alpha = min(1.0, update.learning_rate * update.elapsed_seconds)
            decay = min(1.0, update.decay * update.elapsed_seconds)
            observation = tuple(working[i] + update.working_delta[i] for i in range(dimension))
            next_working = tuple(working[i] + (observation[i] - working[i]) * alpha for i in range(dimension))
            goal_target = tuple(goal[i] + goal_delta[i] for i in range(dimension))
            next_goal = tuple(goal[i] + (goal_target[i] - goal[i]) * alpha for i in range(dimension))
            next_self = tuple(self_state[i] * (1.0 - decay) + next_working[i] * decay for i in range(dimension))
            mismatch = sqrt(sum((observation[i] - next_working[i]) ** 2 for i in range(dimension)))
            uncertainty = min(1.0, max(0.0, (1.0 - alpha) * current.uncertainty + alpha * min(1.0, mismatch)))
            target = CognitiveChannels(
                working=next_working, self_state=next_self, goal=next_goal,
                uncertainty=uncertainty,
                elapsed_seconds=current.elapsed_seconds + update.elapsed_seconds,
                update_count=current.update_count + 1,
            )
        else:
            supplied = [v for v in (update.working, update.self_state, update.goal) if v is not None]
            if supplied and current.dimension and len(supplied[0]) != current.dimension:
                raise ValueError("cognitive update dimension does not match canonical state")
            dimension = current.dimension or (len(supplied[0]) if supplied else 0)
            zeros = tuple(0.0 for _ in range(dimension))
            target = CognitiveChannels(
                working=tuple(update.working if update.working is not None else (current.working or zeros)),
                self_state=tuple(update.self_state if update.self_state is not None else (current.self_state or zeros)),
                goal=tuple(update.goal if update.goal is not None else (current.goal or zeros)),
                uncertainty=current.uncertainty if update.uncertainty is None else update.uncertainty,
                elapsed_seconds=current.elapsed_seconds + update.elapsed_seconds,
                update_count=current.update_count + 1,
            )
        return replace(self, cognitive=target, step=self.step + 1)

    def with_semantic(self, value: Any) -> "CanonicalState":
        return replace(self, semantic=SemanticState(value), step=self.step + 1)

    def with_goal(self, goal: GoalState) -> "CanonicalState":
        return replace(self, goals=goal, step=self.step + 1)

    def transition(self, transition: "StateTransition") -> "CanonicalState":
        if transition.source != self.hard:
            raise ValueError("transition source does not match current hard state")
        if not transition.authorized:
            raise PermissionError("hard-state transition is not authorized")
        return replace(self, hard=transition.target, step=self.step + 1)

    def summary(self) -> Mapping[str, Any]:
        return {
            "step": self.step,
            "confidentiality": self.hard.confidentiality.name,
            "integrity": self.hard.integrity.name,
            "authorizations": tuple(sorted(self.hard.authorizations)),
            "license_tier": self.hard.license_tier,
            "uncertainty": self.soft.uncertainty,
            "risk": self.soft.risk,
            "confidence": self.soft.confidence,
            "resource_pressure": self.soft.resource_pressure,
            "sources": self.provenance.sources,
            "active_goal": self.goals.active_goal,
            "cognitive_dimension": self.cognitive.dimension,
            "cognitive_updates": self.cognitive.update_count,
        }


@dataclass(frozen=True)
class StateTransition:
    source: HardState
    target: HardState
    authorized: bool = False
    capability_id: Optional[str] = None
    reason: Optional[str] = None

    def authorize(self, capability_id: str, reason: Optional[str] = None) -> "StateTransition":
        if not capability_id:
            raise ValueError("capability_id must be non-empty")
        return replace(self, authorized=True, capability_id=capability_id, reason=reason)


__all__ = ["CanonicalState", "CognitiveChannels", "CognitiveStateUpdate", "GoalState", "HardState", "ProvenanceState", "SemanticState", "SoftState", "StateKind", "StateTransition"]
