from types import SimpleNamespace

import pytest

from nsa.cce import TwoPhaseExecutor
from nsa.cce.async_transaction import AsyncCognitiveTransactionEngine
from nsa.cce.effect_recovery import EffectUncertain, RecoverableEffectExecutor
from nsa.cce.transaction import CognitiveTransactionEngine
from nsa.cognition.interfaces import ActionCandidate
from nsa.core.state import CanonicalState


class Effect:
    def __init__(self, commit_error=None, abort_error=None):
        self.commit_error, self.abort_error, self.aborted = commit_error, abort_error, False

    def prepare(self, action, state):
        return "prepared"

    def commit(self, prepared):
        if self.commit_error:
            raise self.commit_error
        return {"done": prepared}

    def abort(self, prepared):
        self.aborted = True
        if self.abort_error:
            raise self.abort_error

    def compensate(self, result):
        pass


ACTION = SimpleNamespace(action_id="act")


def test_commit_failure_aborts_and_reports():
    effect = Effect(commit_error=RuntimeError("boom"))
    executor = TwoPhaseExecutor(effect)
    effect_id, prepared = executor.prepare(ACTION, None)
    receipt = executor.commit(effect_id, prepared, ACTION)
    assert effect.aborted and not receipt.committed
    assert receipt.reason == "effect commit failed: RuntimeError: boom"


def test_abort_failure_is_recorded_not_swallowed_silently():
    effect = Effect(commit_error=RuntimeError("boom"), abort_error=OSError("disk"))
    executor = TwoPhaseExecutor(effect)
    receipt = executor.commit("e1", "p", ACTION)
    assert not receipt.committed
    assert "boom" in receipt.reason and "abort failed: OSError: disk" in receipt.reason


def test_keyboard_interrupt_during_abort_is_not_swallowed():
    """Regression: `return` inside `finally` used to discard BaseExceptions from abort()."""
    effect = Effect(commit_error=RuntimeError("boom"), abort_error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        TwoPhaseExecutor(effect).commit("e1", "p", ACTION)


def test_success_path_returns_committed_receipt():
    receipt = TwoPhaseExecutor(Effect()).commit("e1", "p", ACTION)
    assert receipt.committed and receipt.result == {"done": "p"}


def test_lost_response_requires_independent_lookup_after_restart(tmp_path):
    path = tmp_path / "effects.db"
    action = SimpleNamespace(action_id="send", payload={"amount": 5})
    calls = []

    def provider(key):
        calls.append(key)
        return Effect(commit_error=TimeoutError())

    executor = RecoverableEffectExecutor(path, provider, lambda key: "unknown")
    key, prepared = executor.prepare(action, None, intake_id="input")
    with pytest.raises(EffectUncertain):
        executor.commit(key, prepared, action)
    answers = iter(["unknown", "applied"])
    restarted = RecoverableEffectExecutor(path, provider, lambda lookup_key: next(answers))
    for status in ("unknown", "applied"):
        assert restarted.reconcile("input") == status
        with pytest.raises(EffectUncertain):
            restarted.prepare(action, None, intake_id="input")
    assert calls == [key]


@pytest.mark.asyncio
async def test_retry_only_after_definitive_absence_with_same_request(tmp_path):
    path = tmp_path / "effects.db"
    keys = []
    metadata = {"_nsa_intake_id": "input"}
    candidates = (ActionCandidate("send", payload={"amount": 5}),)

    def provider(key):
        keys.append(key)
        return Effect(commit_error=KeyboardInterrupt() if len(keys) == 1 else None)

    first = RecoverableEffectExecutor(path, provider, lambda key: "unknown")
    engine = CognitiveTransactionEngine(CanonicalState(), effect_executor=first)
    with pytest.raises(ValueError, match="intake id"):
        engine.tick(action_candidates=candidates)
    with pytest.raises(KeyboardInterrupt):
        engine.tick(action_candidates=candidates, metadata=metadata)
    assert engine.state.step == 0

    def lookup(key):
        assert keys == [key]
        return "not_applied"

    recovered = RecoverableEffectExecutor(path, provider, lookup)
    assert recovered.status("input") == "intent"
    engine = AsyncCognitiveTransactionEngine(CanonicalState(), effect_executor=recovered)
    with pytest.raises(EffectUncertain):
        await engine.tick_async(action_candidates=candidates, metadata=metadata)
    assert recovered.reconcile("input") == "not_applied"
    with pytest.raises(EffectUncertain):
        await engine.tick_async(action_candidates=(ActionCandidate("send", payload={}),), metadata=metadata)
    transaction = await engine.tick_async(action_candidates=candidates, metadata=metadata)
    assert transaction.receipt.committed and transaction.effect_receipt.committed
    assert keys == [transaction.effect_receipt.effect_id] * 2
    assert first.status("input") == "applied"
    with pytest.raises(EffectUncertain):
        await engine.tick_async(action_candidates=candidates, metadata=metadata)
    assert len(keys) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["applied", "not_applied"])
async def test_runtime_reconciles_lost_reply_before_retry(tmp_path, outcome):
    from nsa.agent import NSARuntime
    from nsa.cce.canonical_runtime import TickInput
    from nsa.cce.intake import DurableIntakeJournal
    from nsa.cce.persistence import TrajectoryJournal

    keys = []

    def provider(key):
        keys.append(key)
        return Effect(commit_error=TimeoutError() if len(keys) == 1 else None)

    def reopen():
        effects = RecoverableEffectExecutor(tmp_path / "effects.db", provider, lambda key: outcome)
        runtime = NSARuntime(
            backend=SimpleNamespace(), journal=TrajectoryJournal(tmp_path / "trajectory.jsonl"),
            intake_journal=DurableIntakeJournal(tmp_path / "intake.jsonl"), effect_executor=effects,
        )
        return runtime, effects

    runtime, _ = reopen()
    intake_id = runtime.submit_tick(TickInput(action_candidates=(ActionCandidate("send"),)))
    with pytest.raises(EffectUncertain):
        await runtime.canonical_cce.tick_async()
    restarted, effects = reopen()
    restarted.restore_latest()
    assert restarted.uncertain_intake_ids == (intake_id,)
    with pytest.raises(EffectUncertain):
        restarted.resolve_uncertain_intake(intake_id, outcome="not_applied")
    assert effects.reconcile(intake_id) == outcome
    restarted.resolve_uncertain_intake(intake_id, outcome=outcome)
    if outcome == "not_applied":
        assert restarted.canonical_cce.tick().effect_receipt.committed
    assert restarted.intake_status(intake_id) == "processed"
    assert keys == [effects.key(intake_id)] * (2 if outcome == "not_applied" else 1)


@pytest.mark.asyncio
async def test_cancelled_provider_keeps_writer_until_effect_finishes(tmp_path):
    import asyncio
    import threading

    from nsa.cce.canonical_runtime import CanonicalCCERuntime, ConcurrentTransitionError, TickInput
    from nsa.cce.intake import DurableIntakeJournal
    from nsa.cce.persistence import TrajectoryJournal

    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    class BlockingEffect(Effect):
        def commit(self, prepared):
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(timeout=5)
            return True

    effects = RecoverableEffectExecutor(tmp_path / "effects.db", lambda key: BlockingEffect(), lambda key: "applied")
    runtime = CanonicalCCERuntime(
        CanonicalState(), journal=TrajectoryJournal(tmp_path / "trajectory.jsonl"),
        intake_journal=DurableIntakeJournal(tmp_path / "intake.jsonl"), effect_executor=effects,
    )
    intake_id = runtime.submit(TickInput(action_candidates=(ActionCandidate("send"),)))
    task = asyncio.create_task(runtime.tick_async())
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        task.cancel()
        await asyncio.wait_for(asyncio.shield(entered.wait()), timeout=1)
        with pytest.raises(ConcurrentTransitionError):
            runtime.tick()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert runtime.recovery_required
    runtime.restore_latest()
    assert effects.status(intake_id) == "applied"
    runtime.resolve_uncertain_intake(intake_id, outcome="applied")
    assert runtime.pending_count == 0


def test_missing_effect_intent_requires_provider_confirmation(tmp_path):
    from nsa.cce.canonical_runtime import CanonicalCCERuntime, TickInput
    from nsa.cce.intake import DurableIntakeJournal
    from nsa.cce.persistence import TrajectoryJournal

    intake = DurableIntakeJournal(tmp_path / "intake.jsonl")
    effects = RecoverableEffectExecutor(tmp_path / "effects.db", lambda key: Effect(), lambda key: "unknown")
    runtime = CanonicalCCERuntime(
        CanonicalState(), journal=TrajectoryJournal(tmp_path / "trajectory.jsonl"),
        intake_journal=intake, effect_executor=effects,
    )
    intake_id = runtime.submit(TickInput(action_candidates=(ActionCandidate("send"),)))
    intake.claim(intake_id)
    runtime.restore_latest()
    with pytest.raises(EffectUncertain):
        runtime.resolve_uncertain_intake(intake_id, outcome="not_applied")
    assert runtime.pending_count == 0
    effects.lookup = lambda key: "not_applied"
    runtime.resolve_uncertain_intake(intake_id, outcome="not_applied")
    assert runtime.pending_intake_ids == (intake_id,)


def test_intent_visible_before_commit_and_bad_lookup_stays_blocked(tmp_path):
    action = ActionCandidate("send")

    class LostReply(Effect):
        def commit(self, prepared):
            assert executor.status("input") == "intent"
            raise TimeoutError("lost reply")

    def unavailable(key):
        raise TimeoutError(key)

    executor = RecoverableEffectExecutor(tmp_path / "effects.db", lambda key: LostReply(), unavailable)
    key, prepared = executor.prepare(action, None, intake_id="input")
    with pytest.raises(EffectUncertain, match="lost reply"):
        executor.commit(key, prepared, action)
    assert executor.reconcile("input") == "unknown"
    executor.lookup = lambda key: None
    assert executor.reconcile("input") == "unknown"
    with pytest.raises(EffectUncertain):
        executor.prepare(action, None, intake_id="input")
