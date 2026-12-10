"""Versioned contracts for cross-layer cognitive state and evidence.

These records complement the existing NeuralSignal, SensoryRegionSnapshot and
CognitiveFeedbackProposal types. They do not replace modality-specific payloads
or grant authority: predictions and memory entries remain evidence/proposals.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite


def _finite_vector(values: tuple[float, ...], name: str) -> None:
    if not values:
        raise ValueError(f"{name} must not be empty")
    if not all(isfinite(float(value)) for value in values):
        raise ValueError(f"{name} must contain only finite values")


class MemoryKind(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROTOTYPE = "prototype"


class MemoryValidation(str, Enum):
    PROVISIONAL = "provisional"
    VERIFIED = "verified"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """A time-bounded prediction emitted by a named region/model version."""

    prediction_id: str
    region_id: str
    model_version: str
    created_at: float
    horizon_seconds: float
    values: tuple[float, ...]
    confidence: float
    source_signal_id: str | None = None

    def __post_init__(self) -> None:
        if not self.prediction_id or not self.region_id or not self.model_version:
            raise ValueError("prediction identity, region and model version are required")
        if not isfinite(self.created_at) or not isfinite(self.horizon_seconds) or self.horizon_seconds <= 0:
            raise ValueError("prediction times must be finite and horizon_seconds must be > 0")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("prediction confidence must be in [0, 1]")
        _finite_vector(self.values, "prediction values")


@dataclass(frozen=True, slots=True)
class PredictionOutcome:
    """Observed result linked to a prediction; error is recorded, not inferred as success."""

    prediction_id: str
    observed_at: float
    values: tuple[float, ...]
    error: float
    resolved: bool = True

    def __post_init__(self) -> None:
        if not self.prediction_id:
            raise ValueError("prediction_id is required")
        if not isfinite(self.observed_at) or not isfinite(self.error) or self.error < 0:
            raise ValueError("outcome time and non-negative error must be finite")
        _finite_vector(self.values, "outcome values")


@dataclass(frozen=True, slots=True)
class WorkspaceSnapshot:
    """Bounded cross-region working set; selected ids refer to immutable observations."""

    revision: int
    updated_at: float
    active_task: str | None = None
    selected_signal_ids: tuple[str, ...] = ()
    expires_at: float | None = None

    def __post_init__(self) -> None:
        if self.revision < 0 or not isfinite(self.updated_at):
            raise ValueError("workspace revision and update time are invalid")
        if any(not item for item in self.selected_signal_ids):
            raise ValueError("selected signal ids must be non-empty")
        if len(set(self.selected_signal_ids)) != len(self.selected_signal_ids):
            raise ValueError("workspace signal ids must be unique")
        if self.expires_at is not None and (
            not isfinite(self.expires_at) or self.expires_at < self.updated_at
        ):
            raise ValueError("workspace expiry must be finite and no earlier than update time")


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """Evidence-linked memory item with explicit provisional/verified/rejected status."""

    record_id: str
    kind: MemoryKind
    content: str
    source: str
    confidence: float
    validation: MemoryValidation
    created_at: float
    evidence_ids: tuple[str, ...] = ()
    representation: tuple[float, ...] = ()
    expires_at: float | None = None

    def __post_init__(self) -> None:
        if not self.record_id or not self.source or not self.content:
            raise ValueError("memory record id, source and content are required")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("memory confidence must be in [0, 1]")
        if not isfinite(self.created_at):
            raise ValueError("memory created_at must be finite")
        if self.expires_at is not None and (
            not isfinite(self.expires_at) or self.expires_at < self.created_at
        ):
            raise ValueError("memory expiry must be finite and no earlier than creation")
        if any(not item for item in self.evidence_ids):
            raise ValueError("evidence ids must be non-empty")
        if self.representation:
            _finite_vector(self.representation, "memory representation")


__all__ = [
    "MemoryKind",
    "MemoryValidation",
    "PredictionRecord",
    "PredictionOutcome",
    "WorkspaceSnapshot",
    "MemoryRecord",
]
