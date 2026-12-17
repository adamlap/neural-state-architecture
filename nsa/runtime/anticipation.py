"""Anticipatory control for the cognitive runtime.

Connects temporal trajectory forecasts to divergence monitoring, information
seeking and reasoning-effort allocation. The controller only emits diagnostics
and evidence requests; it never grants permissions or executes actions.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Sequence

from nsa.cognition.model import InformationNeedProposal
from nsa.cognition.temporal_trajectory import TemporalTrajectoryMemory
from nsa.cognition.geometric_dynamics import _finite_vector


@dataclass(frozen=True, slots=True)
class AnticipationState:
    """Serializable state required to continue anticipation across runtime cycles."""

    history: tuple[tuple[float, ...], ...] = ()
    episodes: tuple[tuple[str, tuple[tuple[float, ...], ...]], ...] = ()
    episode_key: str | None = None
    pending_prediction: tuple[float, ...] | None = None
    pending_confidence: float = 0.0
    resolved_predictions: int = 0
    last_prediction_error: float | None = None
    last_divergence_score: float = 0.0


@dataclass(frozen=True, slots=True)
class AnticipationAssessment:
    """Forecast and the feedback signal derived from the previously observed cycle."""

    forecast: tuple[float, ...] | None = None
    longer_forecast: tuple[float, ...] | None = None
    alternatives: tuple[tuple[float, ...], ...] = ()
    confidence: float = 0.0
    prediction_error: float | None = None
    divergence_score: float = 0.0
    anomalous: bool = False
    novel_trajectory: bool = False
    nearest_distance: float | None = None
    used_fallback: bool = True
    recommended_depth: str = "fast"
    information_need: InformationNeedProposal | None = None

    def to_context(self) -> dict[str, Any]:
        return {
            "forecast": self.forecast,
            "longer_forecast": self.longer_forecast,
            "alternatives": self.alternatives,
            "confidence": self.confidence,
            "prediction_error": self.prediction_error,
            "divergence_score": self.divergence_score,
            "anomalous": self.anomalous,
            "novel_trajectory": self.novel_trajectory,
            "nearest_distance": self.nearest_distance,
            "used_fallback": self.used_fallback,
            "recommended_depth": self.recommended_depth,
            "information_need": (
                {
                    "question": self.information_need.question,
                    "expected_information_gain": self.information_need.expected_information_gain,
                    "urgency": self.information_need.urgency,
                }
                if self.information_need is not None else None
            ),
        }


StateEncoder = Callable[[Any], Sequence[float]]


def encode_runtime_state(state: Any) -> tuple[float, ...]:
    """Compact, deterministic feature vector for the runtime's cognitive condition.

    Applications with richer latent-state vectors should supply their own encoder.
    Every default feature is bounded and dimension-stable across runtime cycles.
    """
    calibration = getattr(state, "prediction_calibration", None)
    self_model = getattr(state, "self_model", None)
    workspace = getattr(state, "workspace", None)
    recent_error = getattr(calibration, "recent_error", None)
    reliability = getattr(calibration, "reliability", None)
    selected = len(getattr(workspace, "selected_signal_ids", ()))
    return (
        _unit(getattr(state, "uncertainty", 1.0)),
        _unit(getattr(state, "model_confidence", 0.0)),
        _unit(reliability or 0.0),
        _unit(_unit(recent_error / (1.0 + abs(recent_error))) if recent_error is not None else 0.0),
        _ratio(len(getattr(state, "observations", ())), 128),
        _ratio(len(getattr(state, "beliefs", ())), 512),
        _ratio(len(getattr(state, "predictions", ())), 256),
        _ratio(len(getattr(state, "information_needs", ())), 128),
        _ratio(len(getattr(state, "goals", ())), 128),
        _ratio(len(getattr(state, "memory", ())), 512),
        _ratio(selected, 16),
        _unit(getattr(self_model, "confidence", 0.0)),
        _unit(getattr(self_model, "uncertainty", 1.0)),
        _ratio(getattr(state, "cycle_count", 0), 256),
    )


def _unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _ratio(value: int, scale: int) -> float:
    return _unit(float(value) / scale)


class AnticipatoryController:
    """Predict recurring cognitive trajectories and turn surprises into feedback.

    The state encoder is deliberately injectable: default runtime features work
    out of the box, while an application can supply its own compact cognitive
    representation. A bounded history is stored in AnticipationState so callers
    can checkpoint and restore it with the rest of the runtime.
    """

    def __init__(
        self,
        *,
        state_encoder: StateEncoder = encode_runtime_state,
        history_window: int = 3,
        max_horizon: int = 2,
        max_history: int = 64,
        max_episodes: int = 8,
        max_patterns: int = 2_000,
        minimum_patterns: int = 3,
        neighbours: int = 3,
        max_distance: float = 0.35,
        divergence_threshold: float = 0.2,
        minimum_confidence: float = 0.15,
        information_capabilities: tuple[str, ...] = (),
    ) -> None:
        if history_window < 1 or max_horizon < 1:
            raise ValueError("history_window and max_horizon must be positive")
        if max_history < history_window + max_horizon:
            raise ValueError("max_history must fit one complete history and future window")
        if max_episodes < 1 or max_patterns < 1 or minimum_patterns < 1 or neighbours < 1:
            raise ValueError("max_episodes, max_patterns, minimum_patterns and neighbours must be positive")
        if not isfinite(max_distance) or max_distance <= 0:
            raise ValueError("max_distance must be finite and positive")
        if not isfinite(divergence_threshold) or divergence_threshold <= 0:
            raise ValueError("divergence_threshold must be finite and positive")
        if not 0.0 <= minimum_confidence <= 1.0:
            raise ValueError("minimum_confidence must be in [0, 1]")
        self.state_encoder = state_encoder
        self.history_window = int(history_window)
        self.max_horizon = int(max_horizon)
        self.max_history = int(max_history)
        self.max_episodes = int(max_episodes)
        self.max_patterns = int(max_patterns)
        self.minimum_patterns = int(minimum_patterns)
        self.neighbours = int(neighbours)
        self.max_distance = float(max_distance)
        self.divergence_threshold = float(divergence_threshold)
        self.minimum_confidence = float(minimum_confidence)
        self.information_capabilities = tuple(information_capabilities)
        self._dimension: int | None = None

    def assess(
        self,
        runtime_state: Any,
        prior: AnticipationState | None = None,
    ) -> tuple[AnticipationState, AnticipationAssessment]:
        """Resolve the previous forecast against this state, then forecast ahead."""
        previous = prior or AnticipationState()
        vector = _finite_vector(self.state_encoder(runtime_state), self._dimension)
        if self._dimension is None:
            self._dimension = len(vector)

        episode_key = " ".join(str(getattr(runtime_state, "active_task", "")).split()).casefold()
        completed_episodes = previous.episodes
        history_before = previous.history
        pending_prediction = previous.pending_prediction
        pending_confidence = previous.pending_confidence
        task_changed = previous.episode_key is not None and previous.episode_key != episode_key

        error = None
        divergence = 0.0
        anomalous = False
        resolved = previous.resolved_predictions
        if task_changed:
            # A deliberate task switch is a context boundary, not a surprise.
            if len(history_before) >= self.history_window + self.max_horizon:
                completed_episodes = (
                    completed_episodes + ((previous.episode_key or "", history_before),)
                )[-self.max_episodes:]
            history_before = ()
            pending_prediction = None
            pending_confidence = 0.0
        elif pending_prediction is not None and pending_confidence >= self.minimum_confidence:
            if len(pending_prediction) != len(vector):
                raise ValueError("pending forecast dimension does not match encoded runtime state")
            squared = sum(
                (expected - observed) ** 2
                for expected, observed in zip(pending_prediction, vector, strict=True)
            )
            error = (squared / len(vector)) ** 0.5
            divergence = _unit(error / self.divergence_threshold)
            anomalous = error >= self.divergence_threshold
            resolved += 1

        history = (history_before + (vector,))[-self.max_history:]
        forecast = None
        longer_forecast = None
        alternatives: tuple[tuple[float, ...], ...] = ()
        confidence = 0.0
        nearest_distance = None
        novel_trajectory = False
        used_fallback = True

        if len(history) >= self.history_window + self.max_horizon:
            memory = TemporalTrajectoryMemory(
                len(vector),
                history_window=self.history_window,
                max_horizon=self.max_horizon,
                max_patterns=self.max_patterns,
                max_distance=self.max_distance,
                neighbours=self.neighbours,
            )
            same_task_episodes = tuple(
                states for key, states in completed_episodes if key == episode_key
            )
            memory.fit(same_task_episodes + (history,))
            result = memory.predict(history, horizon=1)
            nearest_distance = result.nearest_distance
            if result.used_fallback:
                # A distant history is a novelty signal only after the local
                # episode has enough examples to establish a baseline.
                if memory.pattern_count >= self.minimum_patterns and isfinite(nearest_distance):
                    novel_trajectory = True
                    novelty_score = _unit(nearest_distance / (2.0 * self.max_distance))
                    divergence = max(divergence, novelty_score)
                    anomalous = True
            else:
                forecast = result.prediction
                confidence = result.confidence
                used_fallback = False
                alternatives = tuple(candidate.state for candidate in result.candidates)
                if self.max_horizon >= 2:
                    second = memory.predict(history, horizon=2)
                    if not second.used_fallback:
                        longer_forecast = second.prediction

        need = None
        if anomalous:
            urgency = _unit(0.7 + 0.3 * divergence)
            need = InformationNeedProposal(
                question="Investigate an unexpected change in NSA's cognitive trajectory.",
                expected_information_gain=divergence,
                urgency=urgency,
                preferred_capabilities=self.information_capabilities,
                metadata={
                    "source": "anticipatory_monitor",
                    "trigger": "novel_trajectory" if novel_trajectory else "prediction_divergence",
                    "prediction_error": error,
                    "nearest_distance": nearest_distance,
                },
            )

        last_prediction_error = previous.last_prediction_error
        if task_changed:
            last_prediction_error = None
        elif error is not None:
            last_prediction_error = error

        assessment = AnticipationAssessment(
            forecast=forecast,
            longer_forecast=longer_forecast,
            alternatives=alternatives,
            confidence=confidence,
            prediction_error=error,
            divergence_score=divergence,
            anomalous=anomalous,
            novel_trajectory=novel_trajectory,
            nearest_distance=nearest_distance,
            used_fallback=used_fallback,
            recommended_depth="deep" if anomalous else "fast",
            information_need=need,
        )
        next_state = AnticipationState(
            history=history,
            episodes=completed_episodes,
            episode_key=episode_key,
            pending_prediction=forecast if confidence >= self.minimum_confidence else None,
            pending_confidence=confidence,
            resolved_predictions=resolved,
            last_prediction_error=last_prediction_error,
            last_divergence_score=divergence,
        )
        return next_state, assessment


__all__ = [
    "AnticipationAssessment",
    "AnticipationState",
    "AnticipatoryController",
    "encode_runtime_state",
]
