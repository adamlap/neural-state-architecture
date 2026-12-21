"""Controlled evaluation of anticipatory trajectory monitoring.

Run with: python -m experiments.anticipatory_cognition_benchmark
The benchmark is synthetic and diagnostic; it is not evidence of general
reasoning ability. It measures forecast coverage/error and surprise-triggered
resource escalation under recurring patterns and a regime switch.
"""
from __future__ import annotations

import json
from math import sqrt

from nsa.runtime.anticipation import AnticipationState, AnticipatoryController
from nsa.runtime.allocation import (
    AdaptiveDepthAllocator,
    AllocationInputs,
    Depth,
    StrategyPerformance,
)


def make_episode(length: int = 48, *, switch_at: int | None = None) -> list[tuple[float, float]]:
    """A repeating four-phase trajectory with an optional context/regime switch."""
    states = []
    for index in range(length):
        regime = 0.0 if switch_at is None or index < switch_at else 1.0
        states.append((float(index % 4), regime))
    return states


def evaluate() -> dict[str, float | int]:
    controller = AnticipatoryController(
        state_encoder=lambda value: value,
        history_window=2,
        max_horizon=1,
        max_history=128,
        max_patterns=2_000,
        neighbours=1,
        max_distance=0.15,
        divergence_threshold=0.25,
        minimum_confidence=0.1,
    )
    state = AnticipationState()
    allocator = AdaptiveDepthAllocator(
        uncertainty_threshold=0.25,
        urgency_threshold=0.7,
        explore_interval=None,
    )
    fast = StrategyPerformance(Depth.FAST)
    deep = StrategyPerformance(Depth.DEEP)
    forecast_squared = 0.0
    persistence_squared = 0.0
    forecast_count = 0
    anomaly_count = 0
    deep_count = 0
    anomaly_indices = []
    novelty_alerts = 0
    switch_at = 32
    episode = make_episode(64, switch_at=switch_at)

    for index, observed in enumerate(episode):
        state, assessment = controller.assess(observed, state)
        if assessment.prediction_error is not None:
            forecast_count += 1
            forecast_squared += assessment.prediction_error ** 2
            # The persistence forecast is the previous observed state.
            previous = episode[index - 1]
            persistence_squared += sum(
                (expected - actual) ** 2
                for expected, actual in zip(previous, observed, strict=True)
            ) / len(observed)
        if assessment.anomalous:
            anomaly_count += 1
            anomaly_indices.append(index)
        novelty_alerts += int(assessment.novel_trajectory)

        inputs = AllocationInputs(
            uncertainty=assessment.divergence_score,
            need_urgency=(0.7 + 0.3 * assessment.divergence_score) if assessment.anomalous else 0.0,
            decision_count=index,
            fast=fast,
            deep=deep,
        )
        depth, _ = allocator.decide(inputs)
        deep_count += int(depth is Depth.DEEP)

    true_positive = int(switch_at in anomaly_indices)
    false_positive = sum(index != switch_at for index in anomaly_indices)
    false_negative = 1 - true_positive

    return {
        "observed_states": len(episode),
        "resolved_forecasts": forecast_count,
        "anomalies_detected": anomaly_count,
        "novelty_alerts": novelty_alerts,
        "switch_anomalies_detected": true_positive,
        "anomaly_precision": true_positive / max(1, true_positive + false_positive),
        "anomaly_recall": true_positive / max(1, true_positive + false_negative),
        "false_positive_anomalies": false_positive,
        "deep_reasoning_selections": deep_count,
        "anticipation_rmse": sqrt(forecast_squared / max(1, forecast_count)),
        "persistence_rmse_on_same_steps": sqrt(persistence_squared / max(1, forecast_count)),
        "forecast_coverage": forecast_count / max(1, len(episode) - 1),
        "deep_selection_rate": deep_count / len(episode),
    }


def main() -> None:
    print(json.dumps(evaluate(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
