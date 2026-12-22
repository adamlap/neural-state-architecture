"""Hardening tests for the canonical CCE boundary."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from nsa.cce.canonical_runtime import CanonicalCCERuntime, TickInput
from nsa.cce.effects import TwoPhaseExecutor
from nsa.cce.events import CognitiveEvent, EventKind
from nsa.cce.persistence import TrajectoryJournal, record_to_dict
from nsa.cce.transaction import CognitiveTransactionEngine
from nsa.cce.trajectory import CognitiveTrajectory
from nsa.cognition.interfaces import ActionCandidate
from nsa.core.capabilities import CapabilityAuthority, TrustTier
from nsa.core.capability_constraints import CapabilityConstraintEvaluator, ConstraintContext
from nsa.core.state import CanonicalState, GoalState
from nsa.core.state_codec import decode_state, encode_state
from nsa.core.transition import TransitionReceipt, state_digest


class FakeEffect:
    def __init__(self): self.prepared = self.committed = self.aborted = self.compensated = 0
    def prepare(self, action, state): self.prepared += 1; return {"action": action.action_id}
    def commit(self, prepared): self.committed += 1; return prepared
    def abort(self, prepared): self.aborted += 1
    def compensate(self, result): self.compensated += 1


def test_state_codec_round_trip_preserves_digest():
    state = CanonicalState().observe(uncertainty=0.4, confidence=0.8)
    assert decode_state(encode_state(state)) == state


def test_state_digest_covers_provenance_and_goals():
    base = CanonicalState()
    sourced = CanonicalState().observe(uncertainty=0.0)
    sourced = sourced.with_goal(GoalState(goals=("ship",), active_goal="ship", priority=0.7))
    assert state_digest(base) != state_digest(sourced)
    assert state_digest(sourced) == state_digest(decode_state(encode_state(sourced)))


def test_journal_reconstructs_complete_state(tmp_path):
    state = CanonicalState().with_semantic({"goal": "test"})
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    from nsa.cce.trajectory import CognitiveTrajectory
    trajectory = CognitiveTrajectory(state)
    journal.append(trajectory.latest, state=state)
    assert journal.verify(state)[0]
    assert journal.replay_states() == (state,)


def test_constraint_target_and_rate_limit():
    authority = CapabilityAuthority(b"test-secret")
    token = authority.mint_capability("test", "inspect", "docs", TrustTier.T1_INFO_GATHER,
        constraints={"targets": ["doc-1"], "max_calls": 1, "window_seconds": 60})
    action = ActionCandidate("inspect", expected_utility=1.0, required_capabilities=("docs",))
    evaluator = CapabilityConstraintEvaluator(); context = ConstraintContext(target="doc-1", scope="docs", now=10.0)
    assert evaluator.evaluate(token, action, context=context).allowed
    evaluator.record_use(token, action, context=context)
    assert not evaluator.evaluate(token, action, context=context).allowed


def test_strict_constraints_fail_closed_on_unknown_keys():
    authority = CapabilityAuthority(b"test-secret")
    token = authority.mint_capability("test", "inspect", "docs", TrustTier.T1_INFO_GATHER,
        constraints={"future_policy_v1": {"allow": True}})
    action = ActionCandidate("inspect", expected_utility=1.0, required_capabilities=("docs",))
    decision = CapabilityConstraintEvaluator(strict=True).evaluate(token, action)
    assert not decision.allowed
    assert "unsupported" in decision.reason


def test_rejected_policy_does_not_consume_capability():
    authority = CapabilityAuthority(b"test-secret")
    token = authority.mint_capability("test", "danger", "danger", TrustTier.T3_SIDE_EFFECTS)
    action = ActionCandidate("danger", risk=0.4, reversible=False, required_capabilities=("danger",))
    engine = CognitiveTransactionEngine(CanonicalState(), policy=lambda state, action: (False, "blocked"),
        capability_authority=authority, capability_tokens={"danger": token})
    result = engine.tick(action_candidates=(action,))
    assert not result.receipt.committed
    assert authority.verify_capability(token, "danger", TrustTier.T3_SIDE_EFFECTS)[0]


def test_two_phase_effect_commits_before_state_receipt():
    effect = FakeEffect(); action = ActionCandidate("effect", expected_utility=1.0)
    engine = CognitiveTransactionEngine(CanonicalState(), effect_executor=TwoPhaseExecutor(effect))
    result = engine.tick(action_candidates=(action,), semantic_update={"committed": True})
    assert result.executed and result.effect_receipt is not None and result.effect_receipt.committed
    assert effect.prepared == 1 and effect.committed == 1
    assert result.state.semantic.value == {"committed": True}


def test_top_level_import_does_not_load_torch_for_canonical_control_plane():
    code = "import sys; import nsa; import nsa.cce; print('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"



def test_journal_replays_complete_trajectory_with_event_metadata(tmp_path):
    state = CanonicalState()
    trajectory = CognitiveTrajectory(state)
    receipt = TransitionReceipt(
        "test",
        state_digest(state),
        state_digest(state),
        "0" * 64,
        False,
        "test",
        1.0,
        state.step,
    )
    event = CognitiveEvent(EventKind.LEARNING_UPDATE, 0, "learning-0", {"verified": True})
    record = trajectory.append(state, receipt=receipt, events=(event,))
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    journal.append(trajectory.records[0], state=state)
    journal.append(record, state=state)

    replayed = journal.replay_trajectory()

    assert replayed.records == trajectory.records
    assert replayed.events() == trajectory.events()
    assert journal.verify()[0]


def test_journal_hash_chain_detects_event_tampering(tmp_path):
    state = CanonicalState()
    trajectory = CognitiveTrajectory(state)
    trajectory.append(
        state,
        events=(CognitiveEvent(EventKind.LEARNING_UPDATE, 0, "learning-1", {"verified": True}),),
    )
    journal = TrajectoryJournal(tmp_path / "tampered.jsonl")
    journal.append(trajectory.latest, state=state)

    payload = json.loads(journal.path.read_text(encoding="utf-8"))
    payload["events"][0]["payload"]["verified"] = False
    journal.path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    valid, reason = journal.verify()
    assert not valid
    assert "record-hash mismatch" in reason
    with pytest.raises(ValueError, match="record-hash mismatch"):
        journal.replay_trajectory()


def test_legacy_v2_journal_can_be_replayed_and_extended_with_v3(tmp_path):
    state = CanonicalState()
    trajectory = CognitiveTrajectory(state)
    trajectory.append(
        state,
        events=(CognitiveEvent(EventKind.LEARNING_UPDATE, 0, "legacy-learning-1", {"legacy": True}),),
    )
    legacy_records = [record_to_dict(record, state=state) for record in trajectory.records]
    for record in legacy_records:
        record["journal_schema"] = "nsa.trajectory.v2"
    path = tmp_path / "legacy.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in legacy_records) + "\n", encoding="utf-8")
    journal = TrajectoryJournal(path)

    valid, reason = journal.verify()
    assert valid
    assert "legacy v2" in reason
    assert journal.replay_trajectory(allow_legacy=True).records == trajectory.records
    with pytest.raises(ValueError, match="legacy v2"):
        journal.latest_state()
    assert journal.latest_state(allow_legacy=True) == state
    with pytest.raises(ValueError, match="legacy v2"):
        journal.restore_snapshot()

    trajectory.append(
        state,
        events=(CognitiveEvent(EventKind.LEARNING_UPDATE, 0, "legacy-learning-2", {"legacy": True}),),
    )
    journal.append(trajectory.latest, state=state)
    records = journal.records()
    assert records[-1]["journal_schema"] == "nsa.trajectory.v3"
    assert journal.verify()[0]
    with pytest.raises(ValueError, match="legacy v2"):
        journal.latest_state()
    assert journal.latest_state(allow_legacy=True) == state
    assert journal.restore_snapshot(allow_legacy=True)[0] == state
    legacy_runtime = CanonicalCCERuntime(CanonicalState(), journal=journal)
    with pytest.raises(ValueError, match="legacy v2"):
        legacy_runtime.restore_latest()
    assert legacy_runtime.restore_latest(allow_legacy=True) == state


def test_restore_latest_rebuilds_trajectory_and_event_counter(tmp_path):
    journal = TrajectoryJournal(tmp_path / "runtime.jsonl")
    runtime = CanonicalCCERuntime(CanonicalState(), journal=journal)
    runtime.tick(TickInput(observation={"first": True}))
    rejected = runtime.tick(TickInput(observation={"rejected": True}, soft_updates={"unknown_channel": 2.0}))
    assert not rejected.receipt.committed

    expected_records = runtime.trajectory.records
    expected_counter = runtime.sync_event_count
    restored_runtime = CanonicalCCERuntime(CanonicalState(), journal=journal)

    restored = restored_runtime.restore_latest()

    assert restored == runtime.state
    assert restored_runtime.trajectory.records == expected_records
    assert restored_runtime.sync_event_count == expected_counter
    assert restored_runtime.async_event_count == expected_counter

    previous_ids = {event.event_id for record in expected_records for event in record.events}
    next_result = restored_runtime.tick(TickInput(observation={"after_restore": True}))
    next_ids = {event.event_id for event in next_result.events}
    assert previous_ids.isdisjoint(next_ids)


def test_restore_latest_fails_closed_when_journal_hash_chain_is_tampered(tmp_path):
    journal = TrajectoryJournal(tmp_path / "runtime-tampered.jsonl")
    runtime = CanonicalCCERuntime(CanonicalState(), journal=journal)
    runtime.tick(TickInput(observation={"committed": True}))

    payloads = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    payloads[0]["state_digest"] = "f" * 64
    journal.path.write_text("\n".join(json.dumps(item) for item in payloads) + "\n", encoding="utf-8")

    restored_runtime = CanonicalCCERuntime(CanonicalState(), journal=journal)
    with pytest.raises(ValueError, match="hash|digest"):
        restored_runtime.restore_latest()



def test_journal_replay_rejects_duplicate_event_ids_in_valid_hash_chain(tmp_path):
    state = CanonicalState()
    trajectory = CognitiveTrajectory(state)
    trajectory.append(
        state,
        events=(CognitiveEvent(EventKind.LEARNING_UPDATE, 0, "duplicate-event", {"n": 1}),),
    )
    trajectory.append(
        state,
        events=(CognitiveEvent(EventKind.LEARNING_UPDATE, 0, "duplicate-event", {"n": 2}),),
    )
    journal = TrajectoryJournal(tmp_path / "duplicate-events.jsonl")
    for record in trajectory.records:
        journal.append(record, state=state)

    assert journal.verify()[0]
    with pytest.raises(ValueError, match="duplicate event id"):
        journal.replay_trajectory()



def test_public_trajectory_snapshot_deep_freezes_nested_event_payloads():
    runtime = CanonicalCCERuntime(CanonicalState())
    runtime.tick(TickInput(observation={"nested": {"value": 1}, "items": [1, 2]}))

    snapshot_event = runtime.trajectory.events()[0]
    payload = snapshot_event.payload.get("observation", snapshot_event.payload)
    assert payload["nested"]["value"] == 1
    with pytest.raises(TypeError):
        payload["nested"]["value"] = 2
    with pytest.raises(AttributeError):
        payload["items"].append(3)

    current_payload = runtime.trajectory.events()[0].payload.get(
        "observation", runtime.trajectory.events()[0].payload
    )
    assert current_payload["nested"]["value"] == 1
    assert current_payload["items"] == (1, 2)
