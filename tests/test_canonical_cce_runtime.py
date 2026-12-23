import asyncio

from nsa.cce import CanonicalCCERuntime, TickInput
from nsa.cognition.interfaces import ActionCandidate
from nsa.core.state import CanonicalState, CognitiveStateUpdate


def test_runtime_routes_tick_through_transaction_engine():
    runtime = CanonicalCCERuntime(CanonicalState())
    tx = runtime.tick(TickInput(
        observation={"temperature": 20},
        semantic_update={"temperature": 20},
        soft_updates={"confidence": 0.8},
        provenance_source="sensor",
        action_candidates=(ActionCandidate("inspect", expected_utility=0.8),),
    ))
    assert tx is not None
    assert tx.receipt.committed
    assert runtime.state.step == 1
    assert runtime.trajectory.latest.state_digest == tx.receipt.target_digest


def test_runtime_scheduler_is_opt_in():
    runtime = CanonicalCCERuntime(CanonicalState(), enabled=False)
    assert not runtime.start()
    assert runtime.status().running is False


def test_canonical_runtime_commits_typed_cognitive_update():
    runtime = CanonicalCCERuntime(CanonicalState())
    tx = runtime.tick(TickInput(
        cognitive_update=CognitiveStateUpdate(
            working=(0.2, 0.4), uncertainty=0.25,
            elapsed_seconds=0.5, source="sensory:camera",
        ),
        provenance_source="sensory:camera",
    ))
    assert tx.receipt.committed
    assert runtime.state.cognitive.working == (0.2, 0.4)
    assert runtime.state.cognitive.update_count == 1
    assert runtime.state.step == 1
    assert runtime.trajectory.latest.state_digest == tx.receipt.target_digest


def test_canonical_runtime_durable_tick_input_round_trips_cognitive_update():
    from nsa.cce.canonical_runtime import _decode_tick_input, _encode_tick_input

    original = TickInput(cognitive_update=CognitiveStateUpdate(
        working=(0.1, 0.2), self_state=(0.3, 0.4), goal=(0.5, 0.6),
        uncertainty=0.7, elapsed_seconds=0.8, source="sensor",
    ))
    restored = _decode_tick_input(_encode_tick_input(original))
    assert restored.cognitive_update == original.cognitive_update


def test_tick_input_preserves_legacy_positional_constructor_order():
    tick = TickInput(None, None, None, (), "legacy", "reason", None, None, None)
    assert tick.action_id == "legacy"
    assert tick.metadata is None
    assert tick.cognitive_update is None


def test_async_canonical_runtime_commits_typed_cognitive_update():
    runtime = CanonicalCCERuntime(CanonicalState())
    tx = asyncio.run(runtime.tick_async(TickInput(
        cognitive_update=CognitiveStateUpdate(
            working=(0.3, 0.6), source="async-sensory",
        ),
        provenance_source="async-sensory",
    )))
    assert tx.receipt.committed
    assert runtime.state.cognitive.working == (0.3, 0.6)
    assert runtime.state.cognitive.update_count == 1


def test_durable_tick_input_v4_round_trips_delta_mode_and_v2_remains_readable():
    from nsa.cce.canonical_runtime import _decode_tick_input, _encode_tick_input

    delta = CognitiveStateUpdate(
        mode="delta",
        working_delta=(0.1, 0.2),
        goal_delta=(0.0, 0.1),
        elapsed_seconds=0.5,
        learning_rate=0.4,
        decay=0.2,
        source="delta-test",
    )
    restored = _decode_tick_input(_encode_tick_input(TickInput(cognitive_update=delta)))
    assert restored.cognitive_update == delta

    legacy_v2 = _encode_tick_input(TickInput(cognitive_update=CognitiveStateUpdate(
        working=(0.2, 0.3), uncertainty=0.4, elapsed_seconds=0.5,
        source="legacy-v2",
    )))
    legacy_v2["schema"] = "nsa.tick-input.v2"
    legacy_cognitive = legacy_v2["cognitive_update"]
    for key in ("expected_step", "mode", "working_delta", "goal_delta", "learning_rate", "decay"):
        legacy_cognitive.pop(key)
    restored_v2 = _decode_tick_input(legacy_v2)
    assert restored_v2.cognitive_update == CognitiveStateUpdate(
        working=(0.2, 0.3), uncertainty=0.4, elapsed_seconds=0.5,
        source="legacy-v2",
    )

    legacy_v1 = _encode_tick_input(TickInput())
    legacy_v1["schema"] = "nsa.tick-input.v1"
    legacy_v1.pop("cognitive_update")
    assert _decode_tick_input(legacy_v1).cognitive_update is None


def test_canonical_checkpoint_guard_excludes_writer_and_releases_cleanly():
    import pytest
    from nsa.cce import ConcurrentTransitionError

    runtime = CanonicalCCERuntime(CanonicalState())
    with runtime.checkpoint_guard() as (state, trajectory):
        assert state == runtime.state
        assert trajectory.latest.state_digest == runtime.trajectory.latest.state_digest
        with pytest.raises(ConcurrentTransitionError):
            runtime.tick(TickInput(observation={"racing": True}))
    committed = runtime.tick(TickInput(observation={"after": True}))
    assert committed.receipt.committed
