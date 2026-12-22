"""Canonical runtime integration tests for durable intake and recovery."""
from __future__ import annotations

import asyncio

import pytest

from nsa.agent import NSARuntime, RuntimeConfig
from nsa.cce.canonical_runtime import (
    CanonicalCCERuntime,
    PendingIntakeError,
    TickInput,
)
from nsa.cce.intake import DurableIntakeJournal
from nsa.cce.persistence import TrajectoryJournal
from nsa.cognition.interfaces import ActionCandidate
from nsa.core.state import CanonicalState


def _runtime(tmp_path, *, max_pending=16):
    trajectory = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    intake = DurableIntakeJournal(tmp_path / "intake.jsonl")
    runtime = CanonicalCCERuntime(
        CanonicalState(),
        journal=trajectory,
        intake_journal=intake,
        max_pending=max_pending,
    )
    return runtime, trajectory, intake


def _restart(tmp_path, *, max_pending=16):
    return CanonicalCCERuntime(
        CanonicalState(),
        journal=TrajectoryJournal(tmp_path / "trajectory.jsonl"),
        intake_journal=DurableIntakeJournal(tmp_path / "intake.jsonl"),
        max_pending=max_pending,
    )


@pytest.mark.parametrize("mode", ["queued", "restart", "sync", "async"])
def test_durable_execution_uses_accepted_snapshot(tmp_path, monkeypatch, mode):
    runtime, _, intake = _runtime(tmp_path)
    observation = {"nested": {"values": [7]}, "coords": (1, 2)}
    tick = TickInput(observation=observation)
    accept = intake.accept

    def accept_then_mutate(payload):
        intake_id = accept(payload)
        observation["nested"]["values"][0] = 99
        return intake_id

    monkeypatch.setattr(intake, "accept", accept_then_mutate)
    if mode in ("queued", "restart"):
        runtime.submit(tick)
        if mode == "restart":
            runtime = _restart(tmp_path)
            runtime.restore_latest()
    engine = runtime._async_transaction_engine if mode == "async" else runtime._transaction_engine
    method = "tick_async" if mode == "async" else "tick"
    execute = getattr(engine, method)
    seen = []

    def capture(**kwargs):
        seen.append(kwargs["observation"])
        return execute(**kwargs)

    monkeypatch.setattr(engine, method, capture)
    if mode == "async":
        asyncio.run(runtime.submit_and_tick_async(tick))
    elif mode == "sync":
        runtime.submit_and_tick(tick)
    else:
        runtime.tick()
    assert seen == [{"nested": {"values": [7]}, "coords": [1, 2]}]


def test_durable_submit_is_acknowledged_and_processed_only_after_trajectory_append(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(
        TickInput(
            observation={"source": "test", "nested": {"value": 7}},
            metadata={"request": "durable"},
        )
    )

    assert isinstance(intake_id, str)
    assert intake.status(intake_id) == "accepted"
    assert runtime.pending_count == 1

    result = runtime.tick()

    assert result.receipt.committed
    assert intake.status(intake_id) == "processed"
    assert runtime.pending_count == 0
    assert any(event.payload.get("intake_id") == intake_id for event in runtime.trajectory.events())


def test_restart_requires_restore_and_replays_accepted_inputs_in_fifo_order(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    first = runtime.submit(TickInput(observation={"n": 1}))
    second = runtime.submit(TickInput(observation={"n": 2}))

    restored_runtime = _restart(tmp_path)
    assert restored_runtime.recovery_required
    assert restored_runtime.pending_count == 2
    with pytest.raises(PendingIntakeError, match="restore_latest"):
        restored_runtime.tick()
    with pytest.raises(PendingIntakeError, match="restore_latest"):
        restored_runtime.submit(TickInput(observation={"n": 3}))

    assert restored_runtime.restore_latest() == runtime.state
    assert not restored_runtime.recovery_required
    assert restored_runtime.pending_count == 2

    restored_runtime.tick()
    restored_runtime.tick()

    processed = {
        event.payload.get("intake_id")
        for event in restored_runtime.trajectory.events()
        if event.payload.get("intake_id")
    }
    assert processed == {first, second}
    assert restored_runtime.intake_status(first) == "processed"
    assert restored_runtime.intake_status(second) == "processed"


def test_claimed_input_without_matching_trajectory_becomes_uncertain_not_pending(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(TickInput(observation={"will": "not execute"}))
    claimed = runtime._take_pending(None)

    assert claimed.intake_id == intake_id
    assert intake.status(intake_id) == "claimed"
    assert runtime.pending_count == 0

    recovered = _restart(tmp_path)
    recovered.restore_latest()

    assert recovered.uncertain_intake_ids == (intake_id,)
    assert recovered.pending_count == 0
    recovered_journal = DurableIntakeJournal(tmp_path / "intake.jsonl")
    with pytest.raises(ValueError, match="not processable"):
        recovered_journal.mark_processed(intake_id)

    recovered.resolve_uncertain_intake(intake_id, outcome="not_applied")
    assert recovered.pending_count == 1
    assert recovered.intake_status(intake_id) == "accepted"
    recovered.tick()
    assert recovered.intake_status(intake_id) == "processed"


def test_restart_reconciles_crash_after_trajectory_append_before_intake_terminal(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(TickInput(observation={"crash_window": True}))

    def simulate_crash(_intake_id, **_kwargs):
        raise OSError("simulated crash after trajectory append")

    intake.mark_processed = simulate_crash
    with pytest.raises(OSError, match="simulated crash"):
        runtime.tick()

    assert intake.status(intake_id) == "claimed"
    assert runtime.recovery_required
    with pytest.raises(PendingIntakeError, match="restore_latest"):
        runtime.submit(TickInput(observation={"blocked_after_error": True}))
    with pytest.raises(PendingIntakeError, match="restore_latest"):
        runtime.checkpoint_state()
    assert any(event.payload.get("intake_id") == intake_id for event in runtime.trajectory.events())

    recovered = _restart(tmp_path)
    recovered.restore_latest()

    assert recovered.intake_status(intake_id) == "processed"
    assert recovered.uncertain_intake_ids == ()
    assert recovered.pending_count == 0


def test_rejected_transition_is_still_correlated_and_terminally_processed(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(
        TickInput(
            observation={"invalid": True},
            soft_updates={"unknown_channel": 1.0},
        )
    )

    result = runtime.tick()

    assert not result.receipt.committed
    assert intake.status(intake_id) == "processed"
    rollback = [
        event for event in runtime.trajectory.events()
        if event.kind.value == "rollback" and event.payload.get("intake_id") == intake_id
    ]
    assert rollback


def test_async_explicit_tick_is_routed_through_durable_intake(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)

    result = asyncio.run(runtime.tick_async(TickInput(observation={"async": True})))

    assert result.receipt.committed
    assert len(intake.processed_ids) == 1
    intake_id = intake.processed_ids[0]
    assert any(event.payload.get("intake_id") == intake_id for event in runtime.trajectory.events())


def test_async_queue_drain_processes_preaccepted_durable_input(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(TickInput(observation={"async_queue": True}))

    result = asyncio.run(runtime.tick_async())

    assert result.receipt.committed
    assert intake.status(intake_id) == "processed"


def test_sync_explicit_tick_is_routed_through_durable_intake(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)

    result = runtime.tick(TickInput(observation={"sync": True}))

    assert result.receipt.committed
    assert len(intake.processed_ids) == 1
    intake_id = intake.processed_ids[0]
    assert any(event.payload.get("intake_id") == intake_id for event in runtime.trajectory.events())


def test_scheduler_drain_claims_and_processes_durable_input(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(TickInput(observation={"scheduler": True}))

    runtime._step(runtime.state)

    assert intake.status(intake_id) == "processed"
    assert runtime.pending_count == 0


def test_durable_payload_is_rejected_before_acceptance_when_not_json_safe(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)

    with pytest.raises(TypeError, match="non-JSON"):
        runtime.submit(TickInput(observation={"not_serializable": object()}))

    assert runtime.pending_count == 0
    assert intake.pending() == ()


def test_durable_queue_enforces_backpressure_before_acknowledgement(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path, max_pending=1)
    first = runtime.submit(TickInput(observation={"n": 1}))

    with pytest.raises(OverflowError, match="queue is full"):
        runtime.submit(TickInput(observation={"n": 2}))

    assert runtime.pending_count == 1
    assert [item[0] for item in intake.pending()] == [first]


def test_durable_runtime_requires_a_stateful_trajectory_journal(tmp_path):
    intake = DurableIntakeJournal(tmp_path / "intake.jsonl")
    with pytest.raises(ValueError, match="requires a trajectory journal"):
        CanonicalCCERuntime(CanonicalState(), intake_journal=intake)

    non_persistent = TrajectoryJournal(tmp_path / "no-state.jsonl", persist_state=False)
    with pytest.raises(ValueError, match="state snapshots"):
        CanonicalCCERuntime(
            CanonicalState(),
            journal=non_persistent,
            intake_journal=DurableIntakeJournal(tmp_path / "no-state-intake.jsonl"),
        )


def test_durable_tick_roundtrip_preserves_action_candidate_contract(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    candidate = ActionCandidate(
        action_id="safe_action",
        payload={"target": "local", "values": [1, 2]},
        expected_utility=0.75,
        risk=0.1,
        reversible=True,
        required_capabilities=("read", "write"),
    )
    intake_id = runtime.submit(
        TickInput(
            observation={"choose": True},
            action_candidates=(candidate,),
        )
    )

    recovered = _restart(tmp_path)
    assert recovered.restore_latest() == runtime.state
    queued = recovered._take_pending(None)

    assert queued.intake_id == intake_id
    assert queued.tick.action_candidates == (candidate,)



def test_public_nsaruntime_exposes_durable_submit_and_restore(tmp_path):
    class Backend:
        model = "test-backend"

        def generate(self, prompt, *, state=None):
            return "ok"

    trajectory_path = tmp_path / "agent-trajectory.jsonl"
    intake_path = tmp_path / "agent-intake.jsonl"
    runtime = NSARuntime(
        Backend(),
        config=RuntimeConfig(auto_tune=False),
        journal=TrajectoryJournal(trajectory_path),
        intake_journal=DurableIntakeJournal(intake_path),
    )
    intake_id = runtime.submit_tick(TickInput(observation={"public_api": True}))

    assert intake_id
    assert runtime.pending_intake_count == 1
    assert runtime.pending_intake_ids == (intake_id,)
    runtime.canonical_tick()
    assert runtime.intake_status(intake_id) == "processed"
    strict_result = runtime._submit_canonical(TickInput(observation={"strict": True}), require_commit=True)
    assert strict_result.receipt.committed

    restarted = NSARuntime(
        Backend(),
        config=RuntimeConfig(auto_tune=False),
        journal=TrajectoryJournal(trajectory_path),
        intake_journal=DurableIntakeJournal(intake_path),
    )
    assert restarted.intake_recovery_required
    with pytest.raises(PendingIntakeError, match="restore_latest"):
        restarted.submit_tick(TickInput(observation={"too_early": True}))
    with pytest.raises(PendingIntakeError, match="restore_latest"):
        restarted._canonical_cce.start()
    assert restarted.restore_latest() == runtime.state
    assert not restarted.intake_recovery_required
    assert restarted.pending_intake_count == 0
    assert restarted.uncertain_intake_ids == ()



def test_durable_runtime_requires_fsync_enabled_trajectory_journal(tmp_path):
    with pytest.raises(ValueError, match="fsync-enabled"):
        CanonicalCCERuntime(
            CanonicalState(),
            journal=TrajectoryJournal(tmp_path / "no-fsync.jsonl", fsync=False),
            intake_journal=DurableIntakeJournal(tmp_path / "no-fsync-intake.jsonl"),
        )


def test_trajectory_journal_creates_private_file_and_fsyncs(tmp_path):
    import os
    import stat

    path = tmp_path / "private-trajectory.jsonl"
    journal = TrajectoryJournal(path)
    CanonicalCCERuntime(CanonicalState(), journal=journal)

    assert journal.fsync is True
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600



def test_strict_durable_submit_and_tick_fails_without_queueing_when_busy(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    pending_id = runtime.submit(TickInput(observation={"queued": True}))

    with pytest.raises(PendingIntakeError, match="empty intake queue"):
        runtime.submit_and_tick(TickInput(observation={"strict": True}))

    assert runtime.pending_intake_ids == (pending_id,)
    assert intake.pending()[0][0] == pending_id

    runtime.tick()
    strict_id, result = runtime.submit_and_tick(TickInput(observation={"strict": True}))

    assert result.receipt.committed
    assert intake.status(strict_id) == "processed"
    assert runtime.pending_count == 0



def test_restore_fails_if_intake_says_processed_but_trajectory_receipt_is_missing(tmp_path):
    runtime, trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(TickInput(observation={"durable": "receipt"}))
    runtime.tick()
    assert intake.status(intake_id) == "processed"

    records = trajectory.path.read_text(encoding="utf-8").splitlines()
    assert len(records) >= 2
    trajectory.path.write_text(records[0] + "\n", encoding="utf-8")

    recovered = _restart(tmp_path)
    with pytest.raises(ValueError, match="processed IDs missing"):
        recovered.restore_latest()
    assert recovered.recovery_required


def test_operator_confirmed_applied_resolution_does_not_require_trajectory_event(tmp_path):
    runtime, _trajectory, _intake = _runtime(tmp_path)
    intake_id = runtime.submit(TickInput(observation={"effect": "ambiguous"}))
    runtime._take_pending(None)

    recovered = _restart(tmp_path)
    recovered.restore_latest()
    assert recovered.uncertain_intake_ids == (intake_id,)

    recovered.resolve_uncertain_intake(intake_id, outcome="applied")
    assert recovered.intake_status(intake_id) == "processed"

    restarted_again = _restart(tmp_path)
    restarted_again.restore_latest()
    assert restarted_again.intake_status(intake_id) == "processed"
    assert restarted_again.uncertain_intake_ids == ()



def test_restore_reconciles_trajectory_event_if_intake_tail_lost_claim_and_terminal_records(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(TickInput(observation={"cross_log_reconcile": True}))
    runtime.tick()
    assert intake.status(intake_id) == "processed"

    # Simulate a validly truncated intake log that retained acceptance but lost
    # the later claim/processed records; the CCE trajectory still has the receipt.
    intake_records = intake.path.read_text(encoding="utf-8").splitlines()
    intake.path.write_text(intake_records[0] + "\n", encoding="utf-8")

    recovered = _restart(tmp_path)
    recovered.restore_latest()

    assert recovered.intake_status(intake_id) == "processed"
    assert recovered.trajectory_processed_intake_ids == (intake_id,)
    assert recovered.pending_count == 0



def test_restore_fails_if_trajectory_has_intake_receipt_but_intake_log_was_lost(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(TickInput(observation={"receipt": "orphan"}))
    runtime.tick()
    assert intake.status(intake_id) == "processed"

    intake.path.write_text("", encoding="utf-8")
    recovered = _restart(tmp_path)

    with pytest.raises(ValueError, match="IDs missing from the intake journal"):
        recovered.restore_latest()
    assert recovered.recovery_required



def test_truncated_intake_tail_reconciliation_survives_a_second_restart(tmp_path):
    runtime, _trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(TickInput(observation={"recover_twice": True}))
    runtime.tick()

    # Retain only the durable acceptance. The trajectory proves the input ran.
    accepted_record = intake.path.read_text(encoding="utf-8").splitlines()[0]
    intake.path.write_text(accepted_record + "\n", encoding="utf-8")

    recovered = _restart(tmp_path)
    recovered.restore_latest()
    assert recovered.intake_status(intake_id) == "processed"
    assert recovered.trajectory_processed_intake_ids == (intake_id,)

    # Re-open from disk: accepted -> processed(trajectory) must be a valid
    # state-machine transition, not merely an in-memory reconciliation.
    reopened = _restart(tmp_path)
    reopened.restore_latest()
    assert reopened.intake_status(intake_id) == "processed"
    assert reopened.pending_count == 0
    assert reopened.uncertain_intake_ids == ()



def test_canonical_runtime_does_not_expose_mutable_intake_journal():
    runtime = CanonicalCCERuntime(CanonicalState())

    assert not hasattr(runtime, "intake_journal")
    assert runtime.intake_status("missing") is None
    assert runtime.inflight_intake_ids == ()
    assert runtime.uncertain_intake_ids == ()
    assert runtime.trajectory_processed_intake_ids == ()



def test_crash_after_state_commit_before_trajectory_append_becomes_uncertain(tmp_path):
    runtime, trajectory, intake = _runtime(tmp_path)
    intake_id = runtime.submit(TickInput(observation={"crash_window": "before-trajectory"}))

    def fail_before_append(*_args, **_kwargs):
        raise OSError("simulated trajectory append failure")

    trajectory.append = fail_before_append
    with pytest.raises(OSError, match="trajectory append failure"):
        runtime.tick()

    assert runtime.recovery_required
    assert intake.status(intake_id) == "claimed"
    assert runtime.state.step > 0

    recovered = _restart(tmp_path)
    recovered.restore_latest()

    assert recovered.state.step == 0
    assert recovered.intake_status(intake_id) == "uncertain"
    assert recovered.uncertain_intake_ids == (intake_id,)
    assert recovered.pending_count == 0



def test_canonical_runtime_does_not_expose_mutable_journal_writers():
    runtime = CanonicalCCERuntime(CanonicalState())

    assert not hasattr(runtime, "journal")
    assert not hasattr(runtime, "intake_journal")



def test_crash_during_external_effect_quarantines_claimed_intake(tmp_path):
    effects = []

    def interrupted_effect(_action, _state):
        effects.append("started")
        raise KeyboardInterrupt("simulated process interruption during effect")

    trajectory = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    intake = DurableIntakeJournal(tmp_path / "intake.jsonl")
    runtime = CanonicalCCERuntime(
        CanonicalState(),
        selector=lambda _state, candidates: candidates[0] if candidates else None,
        executor=interrupted_effect,
        journal=trajectory,
        intake_journal=intake,
    )
    candidate = ActionCandidate(action_id="external-effect", expected_utility=1.0)
    intake_id = runtime.submit(TickInput(action_candidates=(candidate,)))

    with pytest.raises(KeyboardInterrupt, match="process interruption"):
        runtime.tick()

    assert effects == ["started"]
    assert intake.status(intake_id) == "claimed"
    assert runtime.recovery_required

    recovered = _restart(tmp_path)
    recovered.restore_latest()
    assert recovered.intake_status(intake_id) == "uncertain"
    assert recovered.pending_count == 0


def test_provider_success_before_canonical_state_commit_is_uncertain_on_restart(tmp_path):
    effects = []

    def successful_effect(_action, _state):
        effects.append("provider-confirmed-success")
        return {"provider": "success"}

    trajectory = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    intake = DurableIntakeJournal(tmp_path / "intake.jsonl")
    runtime = CanonicalCCERuntime(
        CanonicalState(),
        selector=lambda _state, candidates: candidates[0] if candidates else None,
        executor=successful_effect,
        journal=trajectory,
        intake_journal=intake,
    )

    def fail_state_commit(*_args, **_kwargs):
        raise OSError("simulated failure before canonical state commit")

    runtime._transaction_engine.validator.apply = fail_state_commit
    candidate = ActionCandidate(action_id="provider-success", expected_utility=1.0)
    intake_id = runtime.submit(TickInput(action_candidates=(candidate,)))

    with pytest.raises(OSError, match="before canonical state commit"):
        runtime.tick()

    assert effects == ["provider-confirmed-success"]
    assert intake.status(intake_id) == "claimed"
    assert runtime.recovery_required

    recovered = _restart(tmp_path)
    recovered.restore_latest()
    assert recovered.state.step == 0
    assert recovered.intake_status(intake_id) == "uncertain"
    assert recovered.pending_count == 0



def test_idle_scheduler_heartbeat_does_not_append_noop_durable_records(tmp_path):
    runtime, trajectory, intake = _runtime(tmp_path)
    before_records = len(trajectory.records())
    before_state = runtime.state

    runtime._step(runtime.state)

    assert runtime.state == before_state
    assert len(trajectory.records()) == before_records
    assert intake.pending() == ()
    assert intake.inflight_ids == ()
