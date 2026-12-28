"""Provider-neutral cognitive model contracts.

LLMs and other learned systems are proposal engines. They may suggest belief,
prediction, information-seeking, goal, and action changes, but they never own
canonical state or execute effects. The CCE remains the authority boundary.
"""
from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cognition.latent_state import LatentState


@dataclass(frozen=True)
class InformationNeedProposal:
    """A model's request for evidence, expressed without granting authority."""

    question: str
    expected_information_gain: float = 0.0
    urgency: float = 0.0
    preferred_capabilities: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.question.strip():
            raise ValueError("question must be non-empty")
        if not 0.0 <= self.expected_information_gain <= 1.0:
            raise ValueError("expected_information_gain must be in [0, 1]")
        if not 0.0 <= self.urgency <= 1.0:
            raise ValueError("urgency must be in [0, 1]")


@dataclass(frozen=True)
class CognitiveProposal:
    """Complete model proposal consumed by the governed CCE layer."""

    belief_updates: tuple[Mapping[str, Any], ...] = ()
    predictions: tuple[Prediction, ...] = ()
    prediction_errors: tuple[Mapping[str, Any], ...] = ()
    information_needs: tuple[InformationNeedProposal, ...] = ()
    goal_updates: tuple[Mapping[str, Any], ...] = ()
    action_candidates: tuple[ActionCandidate, ...] = ()
    rationale: str = ""
    confidence: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # The next latent state, replacing ``context.state.latent``. None keeps it.
    latent: LatentState | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if self.latent is not None and type(self.latent) is not LatentState:
            raise TypeError("latent must be LatentState")

    @property
    def has_action(self) -> bool:
        return bool(self.action_candidates)

    @property
    def has_information_need(self) -> bool:
        return bool(self.information_needs)


@dataclass(frozen=True)
class CognitiveContext:
    """Provider-neutral context presented to a cognitive model."""

    state: Any
    observations: Sequence[Any] = ()
    tools: Sequence[Any] = ()
    system: str | None = None
    task: str = "cognition"
    metadata: Mapping[str, Any] = field(default_factory=dict)


class CognitiveModel(Protocol):
    """Interface implemented by OpenAI, Gemini, local and future providers."""

    async def propose(self, context: CognitiveContext) -> CognitiveProposal:
        """Return a proposal; never mutate canonical state or execute effects."""
        ...


class ActionChoiceModel:
    """Adapt a text backend to a fixed menu of application-defined actions.

    Only the task and menu labels go to the backend. Labels are public; payloads,
    observations and tool results stay local. Selection never grants permission.
    """

    def __init__(self, backend: Any, choices: Mapping[str, ActionCandidate]) -> None:
        if not choices or any(not label.strip() for label in choices):
            raise ValueError("provide at least one choice and nonempty labels")
        self._backend = backend
        self._choices = copy.deepcopy(tuple(choices.items()))

    async def propose(self, context: CognitiveContext) -> CognitiveProposal:
        options = {str(index): label for index, (label, _) in enumerate(self._choices, 1)}
        prompt = (
            "Select one option for the task. Return only its numeric ID, or 0 if none fits.\n"
            + json.dumps({"task": context.task, "options": options}, ensure_ascii=False)
        )
        reply = await asyncio.to_thread(self._backend.generate, prompt)
        key = reply.strip() if isinstance(reply, str) else ""
        if key not in options:
            return CognitiveProposal()
        action = self._choices[int(key) - 1][1]
        return CognitiveProposal(action_candidates=(copy.deepcopy(action),))


__all__ = [
    "ActionChoiceModel",
    "CognitiveContext",
    "CognitiveModel",
    "CognitiveProposal",
    "InformationNeedProposal",
]
