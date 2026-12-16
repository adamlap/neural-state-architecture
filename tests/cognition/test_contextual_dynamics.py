import pytest

from nsa.cognition.contextual_dynamics import (
    ContextualGeometricDynamics,
    ContextualTransition,
)


def examples():
    # Identical state inputs evolve differently under two explicit contexts.
    states = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    rows = []
    for before in states:
        rows.append(ContextualTransition((1.0, 0.0), before, (before[1], before[0])))
        rows.append(ContextualTransition((0.0, 1.0), before, (-before[0], -before[1])))
    return rows


def test_context_selects_the_correct_local_transition_regime():
    model = ContextualGeometricDynamics(
        2, 2, max_context_distance=0.2, learning_rate=0.04,
    )
    report = model.fit(examples(), epochs=1200)

    assert report.regimes == 2
    assert report.examples == 8
    first = model.route((1.0, 0.0), (0.4, 0.7))
    second = model.route((0.0, 1.0), (0.4, 0.7))

    assert first.regime_id != second.regime_id
    assert first.prediction == pytest.approx((0.7, 0.4), abs=0.04)
    assert second.prediction == pytest.approx((-0.4, -0.7), abs=0.04)
    assert not first.used_fallback
    assert first.confidence == pytest.approx(1.0)


def test_unknown_context_uses_persistence_instead_of_wrong_expert():
    model = ContextualGeometricDynamics(2, 2, max_context_distance=0.2, learning_rate=0.04)
    model.fit(examples(), epochs=1200)
    state = (0.4, 0.7)

    route = model.route((0.5, 0.5), state)

    assert route.used_fallback
    assert route.regime_id is None
    assert route.prediction == state
    assert route.confidence == 0.0


def test_untrained_model_is_a_safe_persistence_fallback():
    model = ContextualGeometricDynamics(2, 2)
    route = model.route((1.0, 0.0), (0.2, 0.8))

    assert route.used_fallback
    assert route.prediction == (0.2, 0.8)


def test_contextual_model_validates_dimensions_and_empty_training():
    model = ContextualGeometricDynamics(2, 2)
    with pytest.raises(ValueError, match="at least one"):
        model.fit([])
    with pytest.raises(ValueError, match="dimension"):
        model.route((1.0,), (0.0, 0.0))
    with pytest.raises(ValueError, match="dimension"):
        model.fit([((1.0, 0.0), (1.0,), (0.0, 0.0))])


def test_fit_rebuilds_regimes_from_dataset():
    model = ContextualGeometricDynamics(2, 2, max_context_distance=0.2)
    first = model.fit(examples(), epochs=20)
    second = model.fit(examples(), epochs=20)

    assert first.regimes == second.regimes == 2
    assert model.regime_count == 2
