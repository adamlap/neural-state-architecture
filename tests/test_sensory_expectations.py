import math
from datetime import datetime

import pytest

from nsa.sensory.expectation import EventExpectations
from nsa.sensory.seasonal import SeasonalBaseline, time_bin


def test_the_same_state_is_ordinary_at_one_hour_and_surprising_at_another():
    b = SeasonalBaseline()
    for _ in range(60):
        b.observe("light", "on", 21)
        b.observe("light", "off", 4)
    assert b.surprise("light", "on", 21) < 0.5 < 3.0 < b.surprise("light", "on", 4)
    assert b.surprise("light", "on", 20) < 0.5                    # an hour early is still the usual time
    assert b.expected("light", 4)[0] == "off"


def test_numbers_are_scored_against_the_hour_and_an_empty_hour_borrows_the_overall_picture():
    b = SeasonalBaseline()
    for i in range(200):
        b.observe("temp", 17.0 + (i % 3) * 0.1, 3)
        b.observe("temp", 25.0 + (i % 3) * 0.1, 15)
    assert b.surprise("temp", 17.1, 3) < 1.0 and b.surprise("temp", 25.0, 3) > 10
    assert math.isclose(b.expected("temp", 9), 21.05, abs_tol=0.1)
    with pytest.raises(TypeError):
        b.observe("temp", "on", 3)


def test_time_bins():
    assert time_bin(datetime(2026, 1, 5, 23, 59)) == 23
    assert time_bin(datetime(2026, 1, 6, 0, 30), per_day=48, weekly=True) == 48 + 1


def test_a_reliable_follower_is_learned_and_its_absence_noticed():
    ex = EventExpectations(window=5, min_support=5)
    t = 0.0
    for _ in range(10):
        ex.observe("door", t)
        ex.observe("hall", t + 1)
        ex.observe("kettle", t + 50)
        t += 100
    assert ex.expectations("door") == {"hall": 1.0}
    ex.observe("door", t)
    missed = ex.due(t + 6)
    assert [(m.cause, m.expected) for m in missed] == [("door", "hall")] and missed[0].bits > 3


def test_something_that_happens_all_the_time_is_not_an_expectation():
    ex = EventExpectations(window=5, min_support=5)
    for i in range(200):
        ex.observe("tick", float(i))
        if i % 20 == 0:
            ex.observe("door", i + 0.5)
    assert "tick" not in ex.expectations("door")


def test_numpy_parts():
    np = pytest.importorskip("numpy")
    from nsa.sensory.attribution import attribute
    from nsa.sensory.situation import SituationSpace

    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, 960), rng.integers(0, 2, 960)
    never = np.zeros(960)
    base, parts = attribute(100 + 50 * a + 500 * b + rng.normal(0, 5, 960), {"a": a, "b": b, "never": never}, resamples=20)
    got = {p.name: p for p in parts}
    assert abs(base - 100) < 5 and abs(got["a"].weight - 50) < 5 and abs(got["b"].weight - 500) < 5
    assert got["a"].confident and not got["never"].confident

    rows = [[i % 2, (i % 2) * 2 + 0.01 * i, 0] for i in range(50)]
    space = SituationSpace(2).fit(["x", "y", "z"], rows, list(range(50)))
    nearest = space.similar([1, 2.3, 0], k=3, exclude_near=1.5)
    assert len(nearest) == 3 and all(int(t) % 2 == 1 for t, _ in nearest)


def test_the_package_needs_no_torch_for_these():
    import nsa.sensory as sensory

    assert sensory.SeasonalBaseline is SeasonalBaseline and "SensoryRuntime" in sensory.__all__


def test_what_was_learned_survives_a_round_trip_through_json():
    import json

    b = SeasonalBaseline(period=24)
    for i in range(50):
        b.observe("light", "on" if i % 2 else "off", 21)
        b.observe("temp", 20.0 + i % 3, 21)
    again = SeasonalBaseline(period=24)
    again.load_state(json.loads(json.dumps(b.state())))
    for stream, value in (("light", "on"), ("temp", 25.0)):
        assert math.isclose(again.surprise(stream, value, 21), b.surprise(stream, value, 21))
