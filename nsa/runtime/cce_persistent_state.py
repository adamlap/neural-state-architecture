"""Persistent soft cognitive-state channels and composite trajectory for CCE experiments.

This module provides an explicit, continuously updateable *soft* state bundle.
It is not a consciousness implementation and has no NSA authority access.
Each channel persists across inference calls and evolves from observed inputs
using caller-supplied dynamics. Hard policy state is intentionally decoupled.

Formalized Composite State Trajectory (Phase D):
    X_t = (sigma_t, nu_t, m_t, c_t)
where:
    sigma_t : Hard security lattice state (Immutable reference monitor)
    nu_t    : Normative moral uncertainty state (Slower semantic update rate)
    m_t     : Working episodic memory
    c_t     : Continuous cognitive perturbation vectors (Fast 1Hz integration)
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Dict, Mapping, Optional, Tuple

import torch

from nsa.core.state import HardState
from nsa.normative.state import NormativeState


@dataclass(frozen=True)
class CognitiveStateSnapshot:
    """Immutable observation of persistent soft cognitive channels."""

    working: torch.Tensor
    self_state: torch.Tensor
    goal: torch.Tensor
    uncertainty: float
    elapsed_seconds: float
    update_count: int
    normative: Optional[NormativeState] = None


@dataclass(frozen=True)
class CognitiveStateCheckpoint:
    """Versioned, detached checkpoint of every state channel owned by the CCE state."""

    schema_version: int
    dimension: int
    decay: float
    learning_rate: float
    working: torch.Tensor
    self_state: torch.Tensor
    goal: torch.Tensor
    uncertainty: float
    elapsed_seconds: float
    update_count: int
    normative: NormativeState
    memory: Tuple[Tuple[str, float], ...]


@dataclass(frozen=True)
class CompositeContinuousState:
    """Mathematical state tuple X_t = (sigma_t, nu_t, m_t, c_t)."""

    sigma_h: HardState
    nu: NormativeState
    memory: Mapping[str, float]
    cognitive: CognitiveStateSnapshot

    def is_hard_invariant_preserved(self, original_sigma_h: HardState) -> bool:
        """Verify that soft state updates have not mutated or expanded hard authority."""
        # sigma_h must be identical to original hard state
        return self.sigma_h == original_sigma_h


class PersistentCognitiveState:
    """Persistent working/self/goal state with bounded numerical dynamics and normative integration."""

    def __init__(
        self,
        dimension: int,
        *,
        decay: float = 0.15,
        learning_rate: float = 0.5,
        initial_normative: Optional[NormativeState] = None,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        if not 0.0 <= decay <= 1.0:
            raise ValueError("decay must be in [0, 1]")
        if not isfinite(learning_rate) or learning_rate < 0.0:
            raise ValueError("learning_rate must be finite and >= 0")
        self._dimension = int(dimension)
        self._decay = float(decay)
        self._learning_rate = float(learning_rate)
        self._working = torch.zeros(dimension)
        self._self_state = torch.zeros(dimension)
        self._goal = torch.zeros(dimension)
        self._uncertainty = 1.0
        self._elapsed = 0.0
        self._updates = 0
        self._normative = initial_normative or NormativeState(values={"harm": 0.0, "sensitivity": 0.0}, confidence=1.0)
        self._memory: Dict[str, float] = {}

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def normative(self) -> NormativeState:
        return self._normative

    def set_normative(self, nu: NormativeState) -> None:
        """Update slower semantic normative state channel."""
        self._normative = nu

    def update_memory(self, key: str, value: float) -> None:
        """Update episodic working memory channel with a finite scalar."""
        number = float(value)
        if not isinstance(key, str) or not key:
            raise ValueError("memory key must be a non-empty string")
        if not isfinite(number):
            raise ValueError("memory value must be finite")
        self._memory[key] = number

    def snapshot(self) -> CognitiveStateSnapshot:
        return CognitiveStateSnapshot(
            working=self._working.detach().clone(),
            self_state=self._self_state.detach().clone(),
            goal=self._goal.detach().clone(),
            uncertainty=float(self._uncertainty),
            elapsed_seconds=float(self._elapsed),
            update_count=self._updates,
            normative=self._normative,
        )

    def checkpoint(self) -> CognitiveStateCheckpoint:
        """Capture every owned channel in a detached, versioned checkpoint."""
        return CognitiveStateCheckpoint(
            schema_version=1,
            dimension=self._dimension,
            decay=self._decay,
            learning_rate=self._learning_rate,
            working=self._working.detach().clone(),
            self_state=self._self_state.detach().clone(),
            goal=self._goal.detach().clone(),
            uncertainty=float(self._uncertainty),
            elapsed_seconds=float(self._elapsed),
            update_count=int(self._updates),
            normative=NormativeState(
                values=dict(self._normative.values),
                confidence=self._normative.confidence,
                source=self._normative.source,
                metadata=self._normative.metadata,
            ),
            memory=tuple(sorted((str(key), float(value)) for key, value in self._memory.items())),
        )

    def restore_checkpoint(self, checkpoint: CognitiveStateCheckpoint) -> None:
        """Restore a complete checkpoint, validating it before changing live state."""
        if checkpoint.schema_version != 1:
            raise ValueError(f"unsupported cognitive-state checkpoint schema: {checkpoint.schema_version}")
        if checkpoint.dimension != self._dimension:
            raise ValueError(
                f"cannot restore dimension {checkpoint.dimension} state into dimension {self._dimension} state"
            )
        if (
            not isfinite(checkpoint.decay)
            or not 0.0 <= checkpoint.decay <= 1.0
            or not isfinite(checkpoint.learning_rate)
            or checkpoint.learning_rate < 0.0
        ):
            raise ValueError("checkpoint contains invalid dynamics configuration")
        if not isfinite(checkpoint.uncertainty) or not 0.0 <= checkpoint.uncertainty <= 1.0:
            raise ValueError("checkpoint uncertainty must be finite and in [0, 1]")
        if (
            not isfinite(checkpoint.elapsed_seconds)
            or checkpoint.elapsed_seconds < 0.0
            or checkpoint.update_count < 0
        ):
            raise ValueError("checkpoint counters must be finite and non-negative")

        vectors = []
        for name in ("working", "self_state", "goal"):
            vector = getattr(checkpoint, name).detach().flatten().to(dtype=self._working.dtype)
            if vector.numel() != self._dimension or not torch.isfinite(vector).all():
                raise ValueError(f"checkpoint {name} must be a finite vector matching state dimension")
            vectors.append(vector.clone())

        memory: Dict[str, float] = {}
        for key, value in checkpoint.memory:
            number = float(value)
            if (
                not isinstance(key, str)
                or not key
                or key in memory
                or not isfinite(number)
            ):
                raise ValueError("checkpoint memory must contain non-empty unique keys and finite values")
            memory[key] = number

        normative = NormativeState(
            values=dict(checkpoint.normative.values),
            confidence=checkpoint.normative.confidence,
            source=checkpoint.normative.source,
            metadata=checkpoint.normative.metadata,
        )

        # Commit only after every field has passed validation.
        self._decay = float(checkpoint.decay)
        self._learning_rate = float(checkpoint.learning_rate)
        self._working, self._self_state, self._goal = vectors
        self._uncertainty = float(checkpoint.uncertainty)
        self._elapsed = float(checkpoint.elapsed_seconds)
        self._updates = int(checkpoint.update_count)
        self._normative = normative
        self._memory = memory

    def restore_from(self, other: "PersistentCognitiveState") -> None:
        """Replace every owned channel in place while preserving this object's identity."""
        if other.dimension != self._dimension:
            raise ValueError(
                f"cannot restore dimension {other.dimension} state into dimension {self._dimension} state"
            )
        self.restore_checkpoint(other.checkpoint())

    def composite_state(self, sigma_h: HardState) -> CompositeContinuousState:
        """Form explicit composite tuple X_t = (sigma_t, nu_t, m_t, c_t)."""
        return CompositeContinuousState(
            sigma_h=sigma_h,
            nu=self._normative,
            memory=dict(self._memory),
            cognitive=self.snapshot(),
        )

    def observe(
        self,
        observation: torch.Tensor,
        *,
        dt: float,
        target: Optional[torch.Tensor] = None,
    ) -> CognitiveStateSnapshot:
        """Advance persistent state from a real elapsed interval."""
        if not isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be finite and >= 0")
        obs = observation.detach().flatten().to(dtype=self._working.dtype)
        if obs.numel() != self._dimension:
            raise ValueError("observation dimension does not match state")
        if not torch.isfinite(obs).all():
            raise ValueError("observation must be finite")
        goal = self._goal if target is None else target.detach().flatten().to(dtype=self._goal.dtype)
        if goal.numel() != self._dimension:
            raise ValueError("target dimension does not match state")
        if not torch.isfinite(goal).all():
            raise ValueError("target must be finite")

        alpha = min(1.0, self._learning_rate * float(dt))
        decay = min(1.0, self._decay * float(dt))
        self._working = self._working + (obs - self._working) * alpha
        self._self_state = self._self_state * max(0.0, 1.0 - decay) + self._working * decay
        self._goal = self._goal + (goal - self._goal) * alpha
        mismatch = float(torch.linalg.vector_norm(obs - self._working).item())
        self._uncertainty = min(1.0, max(0.0, (1.0 - alpha) * self._uncertainty + alpha * min(1.0, mismatch)))
        self._elapsed += float(dt)
        self._updates += 1
        return self.snapshot()


__all__ = [
    "CognitiveStateSnapshot",
    "CognitiveStateCheckpoint",
    "CompositeContinuousState",
    "PersistentCognitiveState",
]
