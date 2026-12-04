"""Explicit, proposal-only bridge from selected sensory events into CCE feedback.

The bridge never mutates cognitive state or bypasses governance. It turns a
selected feature vector into a bounded proposal; callers must pass that
proposal through GovernedCognitiveFeedback before any state transition.
"""
from __future__ import annotations

import hashlib
from math import sqrt

from nsa.runtime.cce_governed_feedback import CognitiveFeedbackProposal
from nsa.sensory.attention import AttentionResult


def _bucket(source: str, modality: str, index: int, dimension: int) -> tuple[int, float]:
    digest = hashlib.sha256(f"{source}:{modality}:{index}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % dimension
    sign = 1.0 if digest[4] & 1 else -1.0
    return bucket, sign


class SensoryCCEProposalBridge:
    """Project attended sensory features into a typed, non-authoritative CCE proposal.

    The projection is a deterministic signed hash projection, not a learned
    semantic embedding. Selection is mandatory and the result remains subject
    to the existing CCE governed-feedback budget and validation.
    """

    def __init__(self, dimension: int, *, confidence_scale: float = 1.0) -> None:
        if dimension < 1:
            raise ValueError("dimension must be >= 1")
        if not 0.0 <= confidence_scale <= 1.0:
            raise ValueError("confidence_scale must be in [0, 1]")
        self.dimension = int(dimension)
        self.confidence_scale = float(confidence_scale)

    def propose(self, result: AttentionResult) -> CognitiveFeedbackProposal:
        if not result.selected:
            raise ValueError("only selected attention candidates may reach the CCE bridge")
        signal = result.candidate.signal
        projected = [0.0] * self.dimension
        for index, value in enumerate(signal.values):
            bucket, sign = _bucket(
                signal.source, signal.modality.value, index, self.dimension
            )
            projected[bucket] += sign * value
        norm = sqrt(sum(value * value for value in projected))
        if norm > 1e-12:
            projected = [value / norm for value in projected]
        gain = signal.salience
        delta = tuple(max(-1.0, min(1.0, value * gain)) for value in projected)
        confidence = signal.confidence * self.confidence_scale
        return CognitiveFeedbackProposal(
            working_delta=delta,
            confidence=confidence,
            source=f"sensory:{signal.source}:{signal.modality.value}",
        )


__all__ = ["SensoryCCEProposalBridge"]
