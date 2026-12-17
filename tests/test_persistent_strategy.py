from __future__ import annotations

import pytest

from nsa.runtime.persistent_strategy import (
    GeometricStrategySelector,
    StrategyExperience,
    StrategySelectorSnapshot,
)


def test_strategy_selection_uses_geometric_context_similarity() -> None:
    selector = GeometricStrategySelector(
        ("retrieve", "experiment"), exploration=0.0, cost_weight=0.0,
    )
    for _ in range(4):
        selector.record_outcome((0.0, 0.0), "retrieve", reward=1.0)
        selector.record_outcome((1.0, 1.0), "experiment", reward=1.0)

    near_retrieval = selector.recommend((0.02, 0.01))
    near_experiment = selector.recommend((0.98, 0.99))
    assert near_retrieval.strategy == "retrieve"
    assert near_experiment.strategy == "experiment"
    assert near_retrieval.confidence > 0.5


def test_bad_outcomes_and_costs_reduce_strategy_score() -> None:
    selector = GeometricStrategySelector(
        ("cheap", "expensive"), exploration=0.0, cost_weight=0.8,
    )
    selector.record_outcome((0.5,), "cheap", reward=0.8, cost=0.0)
    selector.record_outcome((0.5,), "expensive", reward=0.8, cost=1.0)
    assert selector.recommend((0.5,)).strategy == "cheap"


def test_unseen_strategy_remains_available_for_exploration() -> None:
    selector = GeometricStrategySelector(
        ("known", "new"), exploration=0.5, prior_reward=0.1,
    )
    for _ in range(8):
        selector.record_outcome((0.0,), "known", reward=0.2)
    result = selector.recommend((0.0,))
    assert result.strategy == "new"
    assert {result.strategy, *(item.strategy for item in result.alternatives)} == {
        "known", "new",
    }


def test_snapshot_round_trip_preserves_contextual_preferences() -> None:
    selector = GeometricStrategySelector(("a", "b"), exploration=0.0)
    selector.record_outcome((0.0, 1.0), "a", reward=0.9)
    selector.record_outcome((1.0, 0.0), "b", reward=0.9)
    snapshot = selector.snapshot()

    restored = GeometricStrategySelector(("a", "b"), exploration=0.0)
    restored.restore(snapshot)
    assert restored.recommend((0.0, 1.0)).strategy == "a"
    assert restored.recommend((1.0, 0.0)).strategy == "b"


def test_snapshot_rejects_unknown_strategies_and_bad_dimensions() -> None:
    selector = GeometricStrategySelector(("a", "b"))
    bad = StrategySelectorSnapshot(1, ())
    selector.restore(bad)
    with pytest.raises(ValueError, match="unknown strategy"):
        selector.restore(StrategySelectorSnapshot(1, (
            # A corrupted persisted record must not silently enter policy state.
            StrategyExperience((0.0,), "unknown", 1.0, 0.0),
        )))


def test_invalid_context_and_outcome_are_rejected() -> None:
    selector = GeometricStrategySelector(("a", "b"))
    with pytest.raises(ValueError):
        selector.record_outcome((), "a", reward=0.5)
    with pytest.raises(ValueError):
        selector.record_outcome((0.0,), "a", reward=1.1)
    selector.record_outcome((0.0,), "a", reward=0.5)
    with pytest.raises(ValueError, match="dimension"):
        selector.recommend((0.0, 1.0))


def test_default_runtime_encoder_is_bounded_and_dimension_stable():
    from nsa.runtime.persistent_strategy import encode_runtime_context
    from nsa.runtime.unified_runtime import CognitiveRuntimeState

    first = encode_runtime_context(CognitiveRuntimeState())
    second = encode_runtime_context(CognitiveRuntimeState(
        cycle_count=12, uncertainty=0.25, model_confidence=0.75,
    ))
    assert len(first) == len(second) == 14
    assert all(0.0 <= value <= 1.0 for value in first + second)


def test_contextual_strategy_benchmark_beats_fixed_strategy_baseline():
    from experiments.persistent_strategy_benchmark import evaluate

    metrics = evaluate()
    assert metrics["learned_accuracy"] == 1.0
    assert metrics["fixed_retrieve_baseline_accuracy"] == 0.5
    assert metrics["recommendations"] == ["retrieve", "experiment"]
