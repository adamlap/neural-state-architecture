"""A runtime left running must not fill its journal, or slow down, while nothing happens."""
from dataclasses import replace

import pytest

import nsa.cce.canonical_runtime as canonical_module
from nsa import EchoBackend, NSARuntime, RuntimeConfig
from nsa.cce import TrajectoryJournal
from nsa.cce.canonical_runtime import CanonicalCCERuntime, TickInput
from nsa.core.state import CanonicalState


def _runtime(path, **kwargs):
    return NSARuntime(EchoBackend(), config=RuntimeConfig(continuous_enabled=True, cognitive_enabled=True),
                      journal=TrajectoryJournal(path), **kwargs)


def test_idle_heartbeats_are_not_journaled_but_still_run(tmp_path):
    runtime = _runtime(tmp_path / "t.jsonl")
    runtime.observe("reading", source="sensor", confidence=0.8)
    state, cycle = runtime.state, runtime.cognitive_state.cycle
    for _ in range(5):
        assert runtime.continuous_tick()
    assert runtime.state == state
    assert len(TrajectoryJournal(tmp_path / "t.jsonl").records()) == 2
    assert runtime.continuous_status().tick_count == 5
    assert runtime.cognitive_state.cycle == cycle + 5


def test_a_heartbeat_that_changes_state_is_journaled(tmp_path):
    def cooling(state):
        return replace(state, soft=replace(state.soft, risk=max(0.0, state.soft.risk - 0.1)))

    initial = CanonicalState()
    initial = replace(initial, soft=replace(initial.soft, risk=0.2))
    runtime = _runtime(tmp_path / "t.jsonl", state=initial, continuous_transition=cooling)
    for _ in range(6):
        runtime.continuous_tick()
    assert runtime.state.soft.risk == 0.0
    assert len(TrajectoryJournal(tmp_path / "t.jsonl").records()) == 3


def test_history_resumes_after_idle_heartbeats(tmp_path):
    runtime = _runtime(tmp_path / "t.jsonl")
    for value in range(3):
        runtime.observe(value, source="sensor")
        runtime.continuous_tick()
    restarted = _runtime(tmp_path / "t.jsonl")
    restarted.restore_latest()
    assert restarted.state == runtime.state


def test_trajectory_reads_copy_each_record_once(monkeypatch):
    copied = []
    original = canonical_module._snapshot_record
    monkeypatch.setattr(canonical_module, "_snapshot_record", lambda r: copied.append(r.step) or original(r))
    runtime = CanonicalCCERuntime(CanonicalState())
    for value in range(4):
        runtime.tick(TickInput(semantic_update={"value": value}))
        early = runtime.trajectory
    assert copied == [0, 1, 2, 3, 4]
    runtime.tick(TickInput(semantic_update={"value": 9}))
    assert len(early.records) == 5 and len(runtime.trajectory.records) == 6


def test_trajectory_view_is_read_only_and_follows_a_restore():
    runtime = CanonicalCCERuntime(CanonicalState())
    runtime.tick(TickInput(observation={"value": 1}))
    event = next(e for e in runtime.trajectory.events() if e.payload)
    with pytest.raises(TypeError):
        event.payload["value"] = 2
    runtime.restore_state(replace(CanonicalState(), step=7))
    assert [r.step for r in runtime.trajectory.records] == [7]
    runtime.tick(TickInput(semantic_update={"a": 1}))
    assert [r.step for r in runtime.trajectory.records] == [7, 8]
