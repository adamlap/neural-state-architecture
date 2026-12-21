import pytest

from nsa.cognition.temporal_trajectory import TemporalTrajectoryMemory


def episodes():
    # Two recurring trajectories pass through different state histories.
    return [
        [(0.0,), (1.0,), (2.0,), (3.0,), (4.0,), (5.0,)],
        [(10.0,), (9.0,), (8.0,), (7.0,), (6.0,), (5.0,)],
    ]


def test_retrieves_the_matching_multi_step_trajectory():
    memory = TemporalTrajectoryMemory(
        1, history_window=2, max_horizon=2, max_distance=0.1, neighbours=1,
    )
    report = memory.fit(episodes())

    forward = memory.predict([(0.0,), (1.0,)], horizon=2)
    reverse = memory.predict([(10.0,), (9.0,)], horizon=2)

    assert report.episodes == 2
    assert forward.prediction == pytest.approx((3.0,))
    assert reverse.prediction == pytest.approx((7.0,))
    assert not forward.used_fallback
    assert forward.confidence > 0.99
    assert len(forward.candidates) == 1


def test_unfamiliar_trajectory_uses_persistence_fallback():
    memory = TemporalTrajectoryMemory(
        1, history_window=2, max_horizon=2, max_distance=0.1,
    )
    memory.fit(episodes())

    result = memory.predict([(100.0,), (101.0,)], horizon=1)

    assert result.used_fallback
    assert result.prediction == (101.0,)
    assert result.confidence == 0.0
    assert result.candidates == ()


def test_prediction_error_measures_divergence():
    error = TemporalTrajectoryMemory.measure_error((3.0, 4.0), (0.0, 0.0))
    assert error.rmse == pytest.approx((12.5) ** 0.5)
    assert error.normalized_error > error.rmse


def test_memory_is_bounded_and_short_episodes_are_reported():
    memory = TemporalTrajectoryMemory(
        1, history_window=2, max_horizon=2, max_patterns=2,
    )
    report = memory.fit([
        [(1.0,), (2.0,)],  # too short
        [(0.0,), (1.0,), (2.0,), (3.0,), (4.0,), (5.0,)],
    ])
    assert report.episodes == 1
    assert report.discarded_episodes == 1
    assert memory.pattern_count == 2


def test_validates_history_horizon_and_dimensions():
    memory = TemporalTrajectoryMemory(2, history_window=2, max_horizon=2)
    with pytest.raises(ValueError, match="no episode"):
        memory.fit([[(0.0, 0.0), (1.0, 1.0)]])
    memory.fit([[(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]])
    with pytest.raises(ValueError, match="history"):
        memory.predict([(1.0, 1.0)])
    with pytest.raises(ValueError, match="horizon"):
        memory.predict([(0.0, 0.0), (1.0, 1.0)], horizon=3)
    with pytest.raises(ValueError, match="dimension"):
        memory.predict([(0.0,), (1.0,)])
