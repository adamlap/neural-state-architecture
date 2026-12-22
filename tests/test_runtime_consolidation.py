import asyncio
import time
from dataclasses import replace

import pytest

from nsa import EchoBackend, NSA, RuntimeConfig
from nsa.cce.canonical_runtime import (
    CanonicalCCERuntime,
    ConcurrentTransitionError,
    PendingIntakeError,
    TickInput,
)
from nsa.cce.lifecycle import StateCheckpointStore
from nsa.cognition.interfaces import ActionCandidate
from nsa.core.state import CanonicalState
from nsa.core.transition import state_digest


def test_canonical_tick_updates_the_single_nsaruntime_state_view():
    agent = NSA(EchoBackend())
    agent.canonical_tick(TickInput(semantic_update={"canonical": "value"}))

    assert agent.state == agent.canonical_cce.state
    assert agent.cce.state == agent.state


def test_observation_and_continuous_tick_keep_the_canonical_state_coherent():
    observed = NSA(EchoBackend())
    observed.observe("sensor observation", source="sensor", confidence=0.75)
    assert observed.state == observed.canonical_cce.state == observed.cce.state

    continuous = NSA(EchoBackend(), config=RuntimeConfig(continuous_enabled=True))
    assert continuous.continuous_tick()
    assert continuous.state == continuous.canonical_cce.state == continuous.cce.state


def test_state_checkpoint_restores_canonical_cce_and_starts_a_new_trajectory(tmp_path):
    agent = NSA(
        EchoBackend(),
        checkpoint=StateCheckpointStore(tmp_path / "canonical-state.json"),
    )
    agent.canonical_tick(TickInput(semantic_update={"version": 1}))
    saved = agent.state
    agent.save()

    agent.canonical_tick(TickInput(semantic_update={"version": 2}))
    restored = agent.load_state()

    assert restored == saved
    assert agent.state == agent.canonical_cce.state == agent.cce.state == saved
    assert len(agent.cognitive_trajectory.records) == 1
    assert agent.cognitive_trajectory.latest.state_digest == state_digest(saved)


def test_canonical_runtime_restore_state_resets_both_engines_and_trajectory():
    runtime = CanonicalCCERuntime(CanonicalState())
    runtime.tick(TickInput(semantic_update={"before": True}))
    target = replace(CanonicalState(), step=7)

    restored = runtime.restore_state(target)

    assert restored == target
    assert runtime.state == target
    assert runtime.state == target
    assert runtime.state == target
    assert runtime.engine.state == target
    assert len(runtime.trajectory.records) == 1
    assert runtime.trajectory.latest.state_digest == state_digest(target)


def test_async_tick_rejects_overlapping_sync_tick_and_preserves_state():
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def execute(action, state):
            started.set()
            await release.wait()
            return "completed"

        runtime = CanonicalCCERuntime(CanonicalState())
        tick = TickInput(
            action_candidates=(ActionCandidate("slow-effect", expected_utility=1.0),)
        )
        pending = asyncio.create_task(runtime.tick_async(tick, executor=execute))
        await asyncio.wait_for(started.wait(), timeout=1.0)

        with pytest.raises(ConcurrentTransitionError):
            runtime.tick()

        release.set()
        result = await asyncio.wait_for(pending, timeout=1.0)

        assert result.executed
        assert runtime.state.step == 1
        assert runtime.state == runtime.engine.state
    asyncio.run(run())


def test_restore_is_rejected_while_async_effect_is_in_flight():
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def execute(action, state):
            started.set()
            await release.wait()
            return "completed"

        runtime = CanonicalCCERuntime(CanonicalState())
        runtime.journal = type(
            "Journal",
            (),
            {
                "latest_state": lambda self: CanonicalState(),
                "append": lambda self, *args, **kwargs: None,
            },
        )()
        tick = TickInput(
            action_candidates=(ActionCandidate("slow-effect", expected_utility=1.0),)
        )
        pending = asyncio.create_task(runtime.tick_async(tick, executor=execute))
        await asyncio.wait_for(started.wait(), timeout=1.0)

        with pytest.raises(ConcurrentTransitionError):
            runtime.restore_latest()

        release.set()
        await asyncio.wait_for(pending, timeout=1.0)
    asyncio.run(run())


def test_submitted_tick_during_effect_is_retained_for_next_commit():
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def execute(action, state):
            started.set()
            await release.wait()
            return "completed"

        runtime = CanonicalCCERuntime(CanonicalState())
        action_tick = TickInput(
            action_candidates=(ActionCandidate("slow-effect", expected_utility=1.0),)
        )
        pending = asyncio.create_task(runtime.tick_async(action_tick, executor=execute))
        await asyncio.wait_for(started.wait(), timeout=1.0)

        runtime.submit(TickInput(observation={"queued": "while effect runs"}))
        release.set()
        await asyncio.wait_for(pending, timeout=1.0)

        runtime.tick()
        assert runtime.state.step == 2
        assert any(
            event.payload.get("observation") == {"queued": "while effect runs"}
            for event in runtime.trajectory.events()
        )
    asyncio.run(run())


def test_checkpoint_refuses_to_ignore_pending_cce_intake(tmp_path):
    agent = NSA(
        EchoBackend(),
        checkpoint=StateCheckpointStore(tmp_path / "canonical-state.json"),
    )
    agent.canonical_cce.submit(TickInput(observation={"uncommitted": True}))

    with pytest.raises(RuntimeError, match="pending"):
        agent.save()


def test_cce_intake_queue_is_bounded():
    runtime = CanonicalCCERuntime(CanonicalState(), max_pending=1)
    runtime.submit(TickInput(observation="first"))

    assert runtime.pending_count == 1
    with pytest.raises(OverflowError, match="queue is full"):
        runtime.submit(TickInput(observation="second"))


def test_background_scheduler_commits_through_the_canonical_cce():
    agent = NSA(
        EchoBackend(),
        config=RuntimeConfig(
            continuous_enabled=True,
            continuous_interval_seconds=0.01,
        ),
    )
    assert agent.continuous_start()
    deadline = time.monotonic() + 2.0
    try:
        while agent.continuous_status().tick_count == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
    finally:
        agent.continuous_stop(timeout=1.0)

    assert agent.continuous_status().tick_count > 0
    assert agent.state == agent.canonical_cce.state == agent.cce.state


def test_restore_state_refuses_to_discard_pending_intake():
    runtime = CanonicalCCERuntime(CanonicalState())
    runtime.submit(TickInput(observation="queued"))

    with pytest.raises(PendingIntakeError, match="intake is pending"):
        runtime.restore_state(CanonicalState())

    assert runtime.pending_count == 1


def test_explicit_tick_cannot_jump_ahead_of_queued_intake():
    runtime = CanonicalCCERuntime(CanonicalState())
    runtime.submit(TickInput(observation="first"))

    with pytest.raises(PendingIntakeError, match="queued CCE intake"):
        runtime.tick(TickInput(observation="second"))

    assert runtime.pending_count == 1
    runtime.tick()
    assert runtime.state.step == 1


def test_failed_restore_does_not_change_public_agent_state(tmp_path):
    agent = NSA(
        EchoBackend(),
        checkpoint=StateCheckpointStore(tmp_path / "canonical-state.json"),
    )
    agent.canonical_tick(TickInput(semantic_update={"version": 1}))
    agent.save()
    current = agent.state
    agent.canonical_cce.submit(TickInput(observation="pending"))

    with pytest.raises(PendingIntakeError):
        agent.load_state()

    assert agent.state == current


def test_sync_and_async_adapters_share_one_event_sequence():
    runtime = CanonicalCCERuntime(CanonicalState())
    runtime.tick()
    asyncio.run(runtime.tick_async())
    runtime.tick()

    event_ids = [event.event_id for event in runtime.trajectory.events()]
    assert len(event_ids) == len(set(event_ids))
    assert runtime.sync_event_count == runtime.async_event_count


def test_nsaruntime_state_is_a_read_only_view_of_the_canonical_owner():
    agent = NSA(EchoBackend())
    assert agent.state is agent.canonical_cce.state

    with pytest.raises(AttributeError, match="read-only"):
        agent.state = CanonicalState()

    agent.observe("canonical observation", source="sensor", confidence=0.8)
    assert agent.state is agent.canonical_cce.state
    assert agent.state is agent.cce.state
    assert agent.state.step == 1


def test_step_does_not_queue_or_generate_when_canonical_writer_is_busy():
    class CountingBackend:
        model = "counting"

        def __init__(self):
            self.calls = 0

        def generate(self, prompt, *, state=None):
            self.calls += 1
            return "answer"

    backend = CountingBackend()
    agent = NSA(backend)
    assert agent.canonical_cce._operation_lock.acquire(blocking=False)
    try:
        with pytest.raises(ConcurrentTransitionError):
            agent.step("question while another transition is active")
        assert backend.calls == 0
        assert agent.pending_intake_count == 0
        assert agent.history == []
    finally:
        agent.canonical_cce._operation_lock.release()

    assert agent.state.step == 0


def test_stream_learner_outcome_updates_canonical_soft_state():
    class StreamLearner:
        uncertainty = 0.35

        def observe(self, _vector):
            return None

        def predict(self):
            return 0.0

        def learn(self, _outcome, *, enabled=True):
            self.uncertainty = 0.2 if enabled else 0.6

    agent = NSA(EchoBackend(), stream_learner=StreamLearner())
    agent.observe_signal([0.1, 0.2], outcome=1.0)

    assert agent.state is agent.canonical_cce.state
    assert agent.state.soft.uncertainty == pytest.approx(0.2)
    assert agent.state.soft.confidence == pytest.approx(0.8)


def test_canonical_runtime_reports_writer_gate_activity():
    runtime = CanonicalCCERuntime(CanonicalState())
    agent = NSA(EchoBackend())
    assert runtime.transition_in_progress is False
    assert agent.transition_in_progress is False

    runtime._operation_lock.acquire()
    try:
        assert runtime.transition_in_progress is True
    finally:
        runtime._operation_lock.release()

    agent.canonical_cce._operation_lock.acquire()
    try:
        assert agent.transition_in_progress is True
    finally:
        agent.canonical_cce._operation_lock.release()

    assert runtime.transition_in_progress is False
    assert agent.transition_in_progress is False


def test_system_one_tick_commits_only_through_the_canonical_state_owner():
    agent = NSA(EchoBackend(), config=RuntimeConfig(system_one_enabled=True))
    previous_step = agent.state.step

    agent.system_one_tick()

    assert agent.state is agent.canonical_cce.state
    assert agent.state.step == previous_step + 1


def test_system_one_tick_fails_before_proposal_when_writer_is_busy():
    agent = NSA(EchoBackend(), config=RuntimeConfig(system_one_enabled=True))
    agent.canonical_cce._operation_lock.acquire()
    try:
        with pytest.raises(ConcurrentTransitionError, match="canonical CCE is busy"):
            agent.system_one_tick()
        assert agent.pending_intake_count == 0
    finally:
        agent.canonical_cce._operation_lock.release()


def test_canonical_runtime_exposes_only_read_only_engine_views():
    runtime = CanonicalCCERuntime(CanonicalState())

    assert not hasattr(runtime, "transaction_engine")
    assert not hasattr(runtime, "async_transaction_engine")
    assert not hasattr(runtime.engine, "set_state")
    assert not hasattr(runtime.trajectory, "append")

    with pytest.raises(AttributeError, match="read-only"):
        runtime.engine.state = CanonicalState()

    with pytest.raises(AttributeError, match="read-only"):
        runtime.engine._runtime = None
