"""Integrated cognitive runtime joining continuous sensation to model cognition.

This is the application-facing NSA runtime: every signal is processed by its
local sensory region, bounded attention selects global broadcasts, selected
events pass through governed CCE feedback, and the cognitive model receives the
full sensory evidence plus a detached persistent-state snapshot.

The neural model proposes cognition. NSA owns state transitions and action
governance. The integration does not turn model output into authority.
"""
from __future__ import annotations

import asyncio
from math import isfinite
from dataclasses import dataclass
from typing import Sequence

from nsa.runtime.operating_runtime import (
    NSAOperatingRuntime,
    OperatingRuntimeStep,
)
from nsa.runtime.unified_runtime import (
    CognitiveRuntimeStep,
    UnifiedCognitiveRuntime,
)
from nsa.sensory.signals import NeuralSignal


@dataclass(frozen=True, slots=True)
class IntegratedObservation:
    """One cognitive input containing raw local evidence and global selection."""

    sensory: OperatingRuntimeStep
    cce_state: object
    regions: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class IntegratedCognitiveStep:
    """Result of one complete sensation -> state -> cognition cycle."""

    sensory: OperatingRuntimeStep
    cognition: CognitiveRuntimeStep


class IntegratedCognitiveRuntime:
    """Join NSA's continuous sensory substrate and provider-neutral cognition.

    Unlike running the two runtimes independently, this coordinator guarantees
    that each cognitive step sees the just-processed sensory batch, the updated
    CCE soft-state snapshot and region-local temporal state. All sensory events
    remain visible to the model as evidence; attention/CCE selection is exposed
    separately so the model can distinguish local processing from global
    broadcast. External actions remain governed by UnifiedCognitiveRuntime.
    """

    def __init__(
        self,
        sensory: NSAOperatingRuntime,
        cognition: UnifiedCognitiveRuntime,
        *,
        predictive_attention_weight: float = 0.15,
    ) -> None:
        if not isfinite(predictive_attention_weight) or not 0.0 <= predictive_attention_weight <= 1.0:
            raise ValueError("predictive_attention_weight must be finite and in [0, 1]")
        self.sensory = sensory
        self.cognition = cognition
        self.predictive_attention_weight = float(predictive_attention_weight)
        self.sensory.sensory.attention.reliability_weight = self.predictive_attention_weight
        self._lock = asyncio.Lock()

    async def step(
        self,
        signals: Sequence[NeuralSignal],
        *,
        task: str | None = None,
        dt: float | None = None,
        system: str | None = None,
    ) -> IntegratedCognitiveStep:
        """Process incoming sensory signals, then run one cognitive cycle."""
        async with self._lock:
            self.sensory.sensory.attention.set_source_reliability(
                dict(self.cognition.state.self_model.regional_predictive_reliability)
            )
            sensory_step = self.sensory.step(signals, dt=dt)
            observation = IntegratedObservation(
                sensory=sensory_step,
                cce_state=self.sensory.snapshot(),
                regions=self.sensory.region_snapshots(),
            )
            cognitive_step = await self.cognition.step(
                task,
                observations=(observation,),
                system=system,
            )
            return IntegratedCognitiveStep(sensory_step, cognitive_step)

    def snapshot(self):
        """Return detached snapshots from both state owners."""
        return {
            "cognitive": self.cognition.state,
            "continuous": self.sensory.snapshot(),
            "regions": self.sensory.region_snapshots(),
        }


__all__ = [
    "IntegratedObservation",
    "IntegratedCognitiveStep",
    "IntegratedCognitiveRuntime",
]
