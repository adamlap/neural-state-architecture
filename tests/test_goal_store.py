import json
import os
import stat
import subprocess
import sys
from dataclasses import replace

import pytest

from nsa.cognition.interfaces import Prediction
from nsa.cognition.model import InformationNeedProposal
from nsa.runtime.allocation import DecisionRecord, Depth
from nsa.runtime.anticipation import AnticipationAssessment, AnticipationState
from nsa.runtime.goal_store import GoalStore
from nsa.runtime.persistent_cognition import PersistentGoal, PersistentGoalCheckpoint
from nsa.runtime.persistent_progress import (
    ProgressAssessment,
    ProgressMonitorSnapshot,
    ProgressSignal,
)
from nsa.runtime.persistent_strategy import (
    StrategyExperience,
    StrategyRecommendation,
    StrategyScore,
    StrategySelectorSnapshot,
)
from nsa.runtime.state_contracts import (
    MemoryKind,
    MemoryRecord,
    MemoryValidation,
    WorkspaceSnapshot,
)
from nsa.runtime.unified_runtime import CognitiveRuntimeState


@pytest.fixture
def checkpoint():
    return PersistentGoalCheckpoint(1, PersistentGoal("g1", "check"), "ready", 0, 0, 1.0, 1.0, 0)


def test_initial_pair(tmp_path, checkpoint):
    store = GoalStore(tmp_path / "goal.json")
    state = CognitiveRuntimeState()
    store.save(checkpoint, state)
    assert store.load() == (checkpoint, state, None)
    governance = {"data": [{"$type": "ordinary data", "values": (1, True, None)}]}
    store.save(checkpoint, state, governance=governance)
    assert store.load() == (checkpoint, state, governance)


def test_fresh_process(tmp_path, checkpoint):
    checkpoint = replace(
        checkpoint, status="paused", total_cycles=1, last_revision=1, principal_id="local",
        progress_snapshot=ProgressMonitorSnapshot(1, (ProgressSignal(1, evidence_added=1),)),
        progress_assessment=ProgressAssessment(1, True, False, 0, False, None, "evidence"),
        strategy_snapshot=StrategySelectorSnapshot(1, (StrategyExperience((0.1,), "read", 1., 0.),)),
        strategy_recommendation=StrategyRecommendation(
            "read", 1., 0.8, 1., (StrategyScore("read", 1., 1., 0., 0.8, 1.),)
        ),
    )
    memory = MemoryRecord(
        "m1", MemoryKind.EPISODIC, "observed", "sensor", 0.8, MemoryValidation.PROVISIONAL, 1.0
    )
    need = InformationNeedProposal("What changed?")
    state = CognitiveRuntimeState(
        revision=1, active_task="check", cycle_count=1, memory=(memory,),
        workspace=WorkspaceSnapshot(1, 1.0, "check"), information_needs=(need,),
        predictions=(Prediction({"reading": [1, 2]}, metadata={"source": "sensor"}),),
        anticipation_state=AnticipationState(history=((0.1,),), pending_prediction=(0.2,)),
        anticipation=AnticipationAssessment(forecast=(0.2,), information_need=need),
        decisions=(DecisionRecord("d1", Depth.FAST, "baseline", 0.1, 0.2, 0.3),),
        decision_count=1,
    )
    governance = {"memory": [memory]}
    source, target = tmp_path / "first.json", tmp_path / "second.json"
    GoalStore(source).save(checkpoint, state, governance=governance)
    script = """
import sys
from nsa.runtime.goal_store import GoalStore
from nsa.runtime.state_contracts import MemoryKind
from nsa.runtime.allocation import Depth

checkpoint, state, governance = GoalStore(sys.argv[1]).load()
assert governance['memory'][0].kind is MemoryKind.EPISODIC
assert state.decisions[0].depth is Depth.FAST
assert state.anticipation.forecast == state.anticipation_state.pending_prediction
assert checkpoint.strategy_snapshot.experiences[0].context == (0.1,)
GoalStore(sys.argv[2]).save(checkpoint, state, governance=governance)
"""
    subprocess.run([sys.executable, "-B", "-c", script, source, target], check=True, timeout=30)
    assert GoalStore(target).load() == (checkpoint, state, governance)


@pytest.mark.parametrize("bad", [object(), lambda: None, b"bytes", {1: 2}, float("inf"), float("nan")])
def test_unsupported_data_preserves_previous_generation(tmp_path, checkpoint, bad):
    store = GoalStore(tmp_path / "goal.json")
    state = CognitiveRuntimeState()
    store.save(checkpoint, state)
    with pytest.raises(ValueError):
        store.save(checkpoint, state, governance={"nested": [bad]})
    assert store.load() == (checkpoint, state, None)


@pytest.mark.parametrize("change", [
    {"schema_version": 2}, {"last_revision": 1}, {"total_cycles": True},
    {"total_cycles": 1, "status": "paused"}, {"progress_snapshot": ProgressMonitorSnapshot(2, ())},
    {"strategy_snapshot": StrategySelectorSnapshot(2, ())},
])
def test_reject_invalid_pair(tmp_path, checkpoint, change):
    with pytest.raises(ValueError):
        GoalStore(tmp_path / "goal.json").save(replace(checkpoint, **change), CognitiveRuntimeState())


@pytest.mark.parametrize("path, bad", [
    ("version", True), ("version", 2), ("goal_id", "other"), ("extra", None),
    ("checkpoint.type", "os.system"), ("checkpoint.data.schema_version", 3),
    ("state.data.revision", 1), ("state.data.uncertainty", float("-inf")),
    ("state.data.memory.data", ["untyped"]), ("state.data.workspace.data.extra", 0),
    ("state.data.fast_performance.data.depth", "fast"), ("governance", []),
])
def test_reject_corrupt_file(tmp_path, checkpoint, path, bad):
    file = tmp_path / "goal.json"
    store = GoalStore(file)
    store.save(checkpoint, CognitiveRuntimeState())
    document = json.loads(file.read_text())
    *parents, key = path.split(".")
    node = document
    for parent in parents:
        node = node[parent]
    node[key] = bad
    file.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        store.load()


@pytest.mark.parametrize("operation", ["fsync", "replace"])
def test_atomic_private_replace(tmp_path, checkpoint, monkeypatch, operation):
    file = tmp_path / "goal.json"
    file.write_text("old")
    store = GoalStore(file)
    state = CognitiveRuntimeState()
    store.save(checkpoint, state)
    if os.name == "posix":
        assert stat.S_IMODE(file.stat().st_mode) == 0o600

    def interrupt(source, target=None):
        if operation == "replace":
            assert os.path.dirname(source) == str(tmp_path)
            assert target == file
        raise OSError("interrupted")

    monkeypatch.setattr(os, operation, interrupt)
    with pytest.raises(OSError, match="interrupted"):
        store.save(checkpoint, state, governance={"new": True})
    assert set(tmp_path.iterdir()) == {file, store.lock_path}
    assert store.load() == (checkpoint, state, None)

def test_process_crash_before_replace_keeps_previous_generation_and_ignores_orphan(tmp_path, checkpoint):
    file = tmp_path / "goal.json"
    store = GoalStore(file)
    state = CognitiveRuntimeState()
    previous = {"generation": "previous"}
    store.save(checkpoint, state, governance=previous)

    script = """
import os, sys
from nsa.runtime.goal_store import GoalStore
path = sys.argv[1]
checkpoint, state, _ = GoalStore(path).load()
os.replace = lambda *_: os._exit(73)
GoalStore(path).save(checkpoint, state, governance={"generation": "next"})
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, str(file)], timeout=30)
    assert result.returncode == 73
    # The process died after the temporary file was flushed but before rename.
    # A leftover temporary file is harmless: recovery reads only the committed path.
    assert store.load() == (checkpoint, state, previous)
    assert file.read_text(encoding="utf-8")
    entries = set(tmp_path.iterdir())
    assert file in entries and store.lock_path in entries
    assert len(entries - {file, store.lock_path}) == 1
    store.save(checkpoint, state, governance={"generation": "after-crash"})
    assert store.load() == (checkpoint, state, {"generation": "after-crash"})


def test_process_crash_after_replace_recovers_complete_new_generation(tmp_path, checkpoint):
    file = tmp_path / "goal.json"
    store = GoalStore(file)
    state = CognitiveRuntimeState()
    store.save(checkpoint, state, governance={"generation": "previous"})

    script = """
import os, sys
from nsa.runtime.goal_store import GoalStore
path = sys.argv[1]
checkpoint, state, _ = GoalStore(path).load()
GoalStore._fsync_parent_directory = lambda self: os._exit(74)
GoalStore(path).save(checkpoint, state, governance={"generation": "next"})
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, str(file)], timeout=30)
    assert result.returncode == 74
    # Rename is atomic: the visible file is one complete generation, never a mix.
    assert store.load() == (checkpoint, state, {"generation": "next"})
    store.save(checkpoint, state, governance={"generation": "after-crash"})
    assert store.load() == (checkpoint, state, {"generation": "after-crash"})


def test_partial_temporary_write_preserves_previous_generation(tmp_path, checkpoint, monkeypatch):
    import nsa.runtime.goal_store as goal_store_module

    file = tmp_path / "goal.json"
    store = GoalStore(file)
    state = CognitiveRuntimeState()
    previous = {"generation": "previous"}
    store.save(checkpoint, state, governance=previous)
    real_named_temporary_file = goal_store_module.tempfile.NamedTemporaryFile

    class PartialWriter:
        def __init__(self, *args, **kwargs):
            self._stream = real_named_temporary_file(*args, **kwargs)

        @property
        def name(self):
            return self._stream.name

        def __enter__(self):
            self._stream.__enter__()
            return self

        def __exit__(self, *args):
            return self._stream.__exit__(*args)

        def write(self, payload):
            self._stream.write(payload[: max(1, len(payload) // 2)])
            raise OSError("simulated partial write")

        def flush(self):
            return self._stream.flush()

        def fileno(self):
            return self._stream.fileno()

    monkeypatch.setattr(goal_store_module.tempfile, "NamedTemporaryFile", PartialWriter)
    with pytest.raises(OSError, match="partial write"):
        store.save(checkpoint, state, governance={"generation": "next"})
    assert store.load() == (checkpoint, state, previous)
    assert set(tmp_path.iterdir()) == {file, store.lock_path}


def test_directory_fsync_failure_reports_uncertain_durability_after_atomic_replace(
    tmp_path, checkpoint, monkeypatch,
):
    file = tmp_path / "goal.json"
    store = GoalStore(file)
    state = CognitiveRuntimeState()
    store.save(checkpoint, state, governance={"generation": "previous"})

    def fail_directory_sync():
        raise OSError("directory metadata sync failed")

    monkeypatch.setattr(store, "_fsync_parent_directory", fail_directory_sync)
    with pytest.raises(OSError, match="directory metadata sync failed"):
        store.save(checkpoint, state, governance={"generation": "next"})
    # The new file is already atomically visible, but its power-loss durability
    # was not confirmed. Recovery must still decode a complete generation.
    assert store.load() == (checkpoint, state, {"generation": "next"})


def test_goal_store_rejects_concurrent_process_writer_and_recovers_lock_after_exit(
    tmp_path, checkpoint,
):
    import time

    file = tmp_path / "goal.json"
    store = GoalStore(file)
    state = CognitiveRuntimeState()
    store.save(checkpoint, state, governance={"generation": "initial"})
    ready = tmp_path / "writer-ready"

    script = """
import pathlib, sys, time
from nsa.runtime.goal_store import GoalStore
store = GoalStore(sys.argv[1])
with store._writer_lock():
    pathlib.Path(sys.argv[2]).write_text("locked")
    time.sleep(2)
"""
    process = subprocess.Popen([sys.executable, "-B", "-c", script, str(file), str(ready)])
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists(), "writer subprocess did not acquire its lock"
        with pytest.raises(RuntimeError, match="another process is writing"):
            store.save(checkpoint, state, governance={"generation": "contended"})
    finally:
        process.wait(timeout=10)
    # OS advisory locks are released by process death/exit; the persistent
    # sidecar inode is reused so there is no unlink/recreate race.
    store.save(checkpoint, state, governance={"generation": "after-exit"})
    assert store.load() == (checkpoint, state, {"generation": "after-exit"})


@pytest.mark.parametrize("stale_dimension", ["revision", "cycles"])
def test_stale_checkpoint_writer_cannot_replace_newer_generation(
    tmp_path, checkpoint, stale_dimension,
):
    from dataclasses import replace as dataclass_replace

    file = tmp_path / "goal.json"
    store = GoalStore(file)
    if stale_dimension == "revision":
        current_state = dataclass_replace(
            CognitiveRuntimeState(), revision=2, active_task="check", cycle_count=2,
        )
        current_checkpoint = dataclass_replace(
            checkpoint, status="paused", last_revision=2,
        )
        stale_state = CognitiveRuntimeState()
        stale_checkpoint = checkpoint
    else:
        current_state = dataclass_replace(
            CognitiveRuntimeState(), revision=1, active_task="check", cycle_count=1,
        )
        current_checkpoint = dataclass_replace(
            checkpoint, status="paused", total_cycles=2, last_revision=1,
        )
        stale_state = current_state
        stale_checkpoint = dataclass_replace(checkpoint, last_revision=1)

    store.save(current_checkpoint, current_state)
    with pytest.raises(ValueError, match="stale checkpoint generation"):
        store.save(stale_checkpoint, stale_state)
    assert store.load() == (current_checkpoint, current_state, None)


def test_save_reads_the_file_only_when_someone_else_wrote_it(tmp_path, checkpoint, monkeypatch):
    path = tmp_path / "goal.json"
    first, other = GoalStore(path), GoalStore(path)

    def save(store, cycles):
        state = CognitiveRuntimeState(revision=cycles, active_task="check")
        store.save(replace(checkpoint, total_cycles=cycles, last_revision=cycles), state)

    reads = []
    load = GoalStore.load
    monkeypatch.setattr(GoalStore, "load", lambda self: reads.append(self) or load(self))
    save(first, 1)
    save(first, 2)
    assert reads == []
    with pytest.raises(ValueError, match="stale"):
        save(first, 1)
    save(other, 5)
    with pytest.raises(ValueError, match="stale"):
        save(first, 3)
    assert reads == [other, first]
