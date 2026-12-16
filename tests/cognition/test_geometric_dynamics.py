import pytest

from nsa.cognition.geometric_dynamics import LearnedGeometricDynamics


def transitions():
    # A stable, non-trivial rotation-like mapping with a translation.
    return [
        ((1.0, 0.0), (0.0, 1.0)),
        ((0.0, 1.0), (-1.0, 1.0)),
        ((-1.0, 0.0), (0.0, -1.0)),
        ((0.0, -1.0), (1.0, -1.0)),
        ((1.0, 1.0), (-1.0, 2.0)),
        ((-1.0, 1.0), (-1.0, 0.0)),
    ]


def test_learns_a_transition_and_generalises_to_held_out_state():
    model = LearnedGeometricDynamics(2, learning_rate=0.04)
    report = model.fit(transitions(), epochs=1200)

    assert report.final_mse < report.initial_mse * 0.01
    prediction = model.predict((0.5, 0.5))
    assert prediction == pytest.approx((-0.5, 1.5), abs=0.03)
    assert model.examples_seen == len(transitions())


def test_learned_transform_is_causally_active_and_ablatable():
    model = LearnedGeometricDynamics(2, learning_rate=0.04)
    model.fit(transitions(), epochs=1200)
    state = (0.5, 0.5)

    learned = model.transform(state)
    bypassed = state
    zeroed = model.ablate("zero").transform(state)

    assert learned != pytest.approx(bypassed)
    assert learned != pytest.approx(zeroed)
    assert zeroed == (0.0, 0.0)


def test_residual_mode_preserves_input_and_adds_predicted_delta():
    model = LearnedGeometricDynamics(2)
    model.fit([((1.0, 0.0), (0.0, 1.0))], epochs=100)
    state = (1.0, 0.0)
    transformed = model.transform(state, residual=True)
    predicted = model.predict(state)
    assert transformed == pytest.approx(tuple(a + b for a, b in zip(state, predicted)))


def test_rejects_bad_dimensions_non_finite_values_and_invalid_training():
    model = LearnedGeometricDynamics(2)
    with pytest.raises(ValueError, match="dimension"):
        model.predict((1.0,))
    with pytest.raises(ValueError, match="finite"):
        model.predict((float("nan"), 0.0))
    with pytest.raises(ValueError, match="at least one"):
        model.fit([])
    with pytest.raises(ValueError, match="positive"):
        model.fit(transitions(), epochs=0)


def test_zero_and_identity_ablations_are_independent():
    model = LearnedGeometricDynamics(2)
    zero = model.ablate("zero")
    identity = model.ablate("identity")
    assert zero.transform((2.0, 3.0)) == (0.0, 0.0)
    assert identity.transform((2.0, 3.0)) == (2.0, 3.0)
    with pytest.raises(ValueError, match="mode"):
        model.ablate("noise")
