"""Synthetic sanity benchmark for context-dependent strategy learning.

Run with: python -m experiments.persistent_strategy_benchmark
This verifies local strategy preference learning against a fixed-strategy
baseline. It is not evidence of real-world reasoning performance.
"""
from __future__ import annotations

import json

from nsa.runtime.persistent_strategy import GeometricStrategySelector


def evaluate() -> dict[str, float | int | list[str]]:
    selector = GeometricStrategySelector(
        ("retrieve", "experiment"),
        temperature=0.2,
        prior_strength=1.0,
        prior_reward=0.5,
        exploration=0.0,
        cost_weight=0.0,
    )
    # Two distinct regions of cognitive state space have different best
    # strategies. Training and evaluation contexts are deliberately distinct.
    training = (
        ((0.10,), "retrieve", 0.95),
        ((0.20,), "retrieve", 0.90),
        ((0.10,), "experiment", 0.10),
        ((0.20,), "experiment", 0.15),
        ((0.80,), "retrieve", 0.10),
        ((0.90,), "retrieve", 0.15),
        ((0.80,), "experiment", 0.95),
        ((0.90,), "experiment", 0.90),
    )
    for context, strategy, reward in training:
        selector.record_outcome(context, strategy, reward=reward)

    cases = (((0.05,), "retrieve"), ((0.95,), "experiment"))
    recommendations = [
        selector.recommend(context).strategy for context, _ in cases
    ]
    expected = [strategy for _, strategy in cases]
    learned_accuracy = sum(
        actual == target for actual, target in zip(recommendations, expected, strict=True)
    ) / len(cases)
    fixed_baseline = "retrieve"
    baseline_accuracy = sum(
        fixed_baseline == target for target in expected
    ) / len(cases)
    return {
        "training_experiences": len(training),
        "evaluation_cases": len(cases),
        "recommendations": recommendations,
        "learned_accuracy": learned_accuracy,
        "fixed_retrieve_baseline_accuracy": baseline_accuracy,
    }


def main() -> None:
    print(json.dumps(evaluate(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
