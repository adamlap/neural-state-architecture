import copy

import pytest

from nsa.sensory.percepts import PerceptLibrary
from nsa.server.context import TimescaleContext
from nsa.server.assistant import ThoughtTrigger
from nsa.server.expectations import ExpectationBook
from nsa.server.presence import Presence
from nsa.server.system1 import System1


def test_presence_snapshot_round_trips_confirmed_and_tentative_state():
    source = Presence(appear_after=4.0, leave_after=8.0, veto_limit=30.0)
    source.observe("person appeared", 10.0)
    assert source.poll(12.0) == []
    source.observe("cat appeared", 15.0)
    source.poll(16.0)
    snapshot = source.snapshot()

    restored = Presence()
    restored.restore(snapshot)
    assert restored.snapshot() == snapshot
    assert restored.poll(18.0) == []
    assert restored.poll(19.0) == [("cat", "appeared", 15.0)]
    assert restored.present(20.0) == [("person", 10.0), ("cat", 5.0)]


def test_timescale_snapshot_round_trips_bounded_activity_history():
    source = TimescaleContext()
    source.observe({"t": 1.0, "label": "movement", "source": "camera"})
    source.observe({"t": 2.0, "label": "person appeared", "source": "camera", "discrete": True})
    source.observe({"t": 3.0, "label": "still scene", "source": "camera"})
    snapshot = source.snapshot()

    restored = TimescaleContext()
    restored.restore(snapshot)
    assert restored.snapshot() == snapshot
    assert restored.summary(20.0) == source.summary(20.0)


def test_expectation_snapshot_preserves_tentative_event_and_deadline():
    source = ExpectationBook(lambda: 100.0, confirm=2.5)
    assert source.add("person appeared within 30 seconds")["accepted"]
    source.on_event("person appeared", "", 101.0)
    snapshot = source.snapshot()

    restored = ExpectationBook(lambda: 100.0)
    restored.restore(snapshot)
    assert restored.snapshot() == snapshot
    settled = restored.tick(103.5)
    assert len(settled) == 1
    assert settled[0]["status"] == "met"


def test_percept_library_snapshot_preserves_prototype_learning():
    source = PerceptLibrary(threshold=0.7, max_percepts=8, learning_rate=0.3)
    percept = source.add({"wave": 1.0, "left": 0.2}, "waving", now=10.0)
    source.reinforce(percept, {"wave": 0.8, "left": 0.4}, now=12.0)
    snapshot = source.snapshot()

    restored = PerceptLibrary()
    restored.restore(snapshot)
    assert restored.snapshot() == snapshot
    match, similarity = restored.match({"wave": 1.0, "left": 0.2})
    assert match is not None and match.name == "waving"
    assert similarity > 0.99


def test_system1_snapshot_preserves_learned_prototypes_and_counters():
    source = System1(margin=0.4, max_learned=5)
    source.learn({"wave": 1.0, "local": 0.2}, "A familiar wave.", "model", name="wave_seen")
    source.decisions = 4
    source.abstentions = 2
    snapshot = source.snapshot()

    restored = System1()
    restored.restore(snapshot)
    assert restored.snapshot() == snapshot
    assert restored.stats() == source.stats()



def test_thought_trigger_snapshot_preserves_leak_and_refractory_state():
    source = ThoughtTrigger(threshold=1.0, half_life=4.0, min_interval=10.0)
    assert not source.drive(0.75, 10.0)
    source.hold(25.0)
    snapshot = source.snapshot()

    restored = ThoughtTrigger()
    restored.restore(snapshot)
    assert restored.snapshot() == snapshot
    assert restored.level(14.0) == pytest.approx(0.375)
    assert restored.drive(0.3, 14.0) is False




@pytest.mark.parametrize(
    "factory,mutator",
    [
        (Presence, lambda value: value.update({"schema": "unknown"})),
        (TimescaleContext, lambda value: value.update({"active": [True]})),
        (lambda: ExpectationBook(lambda: 0.0), lambda value: value.update({"next_id": -1})),
        (PerceptLibrary, lambda value: value.update({"percepts": [{"id": 1}]})),
        (System1, lambda value: value.update({"protos": []})),
        (ThoughtTrigger, lambda value: value.update({"threshold": 0.0})),
    ],
)
def test_invalid_snapshot_restore_is_atomic(factory, mutator):
    instance = factory()
    before = instance.snapshot()
    invalid = copy.deepcopy(before)
    mutator(invalid)

    with pytest.raises((TypeError, ValueError)):
        instance.restore(invalid)

    assert instance.snapshot() == before
