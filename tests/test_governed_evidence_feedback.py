"""Tests for independently scored, governed information gathering."""
import asyncio
import threading
import time

from nsa.cognition.model import CognitiveProposal, InformationNeedProposal
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.runtime.seeking import InformationSeeker
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


class _Model:
    async def propose(self, context):
        return CognitiveProposal(
            information_needs=(
                InformationNeedProposal(
                    question="What does the source say?",
                    expected_information_gain=0.9,
                    urgency=0.9,
                    preferred_capabilities=("read",),
                ),
            ),
            confidence=0.6,
        )


class _Allow:
    def authorize(self, state, action):
        return True


class _Reader:
    async def execute(self, action):
        assert action.action_id == "read_source"
        return "The source says the answer is 42."


def _runtime(evaluator):
    return UnifiedCognitiveRuntime(
        _Model(),
        tools=ToolRegistry((ToolSpec(
            name="read_source",
            capability="read",
            risk=0.1,
            reversible=True,
            side_effect=False,
        ),)),
        authorizer=_Allow(),
        executor=_Reader(),
        seeker=InformationSeeker(min_gain=0.1, min_urgency=0.1),
        evidence_evaluator=evaluator,
    )


def test_unhelpful_evidence_does_not_resolve_need_and_is_audited():
    async def run():
        runtime = _runtime(lambda question, result: False)
        step = await runtime.step("research task")
        assert step.action_executed is True
        assert step.sought_question == "What does the source say?"
        assert step.evidence_useful is False
        assert runtime.state.information_needs
        observation = next(item for item in runtime.state.observations if item.get("kind") == "information")
        assert observation["evidence_useful"] is False
        assert observation["evidence_evaluated"] is True
        entries = runtime.audit.entries
        assert any(
            entry.kind == "information_evidence" and entry.data["useful"] is False
            for entry in entries
        )
    asyncio.run(run())


def test_useful_evidence_resolves_need_but_remains_an_observation():
    async def run():
        runtime = _runtime(lambda question, result: True)
        step = await runtime.step("research task")
        assert step.evidence_useful is True
        assert runtime.state.information_needs == ()
        observation = runtime.state.observations[-1]
        assert observation["kind"] == "information"
        assert observation["evidence_useful"] is True
        # A useful result is still not silently promoted into verified memory.
        assert runtime.state.memory == ()
    asyncio.run(run())


def test_async_evaluator_is_supported_and_unknown_keeps_need_open():
    async def evaluate(question, result):
        return None

    async def run():
        runtime = _runtime(evaluate)
        step = await runtime.step("research task")
        assert step.evidence_useful is None
        assert runtime.state.information_needs
        assert runtime.state.observations[-1]["evidence_evaluated"] is True
    asyncio.run(run())


def test_invalid_evaluator_value_is_unknown_and_does_not_resolve_need():
    async def run():
        runtime = _runtime(lambda question, result: 1)
        step = await runtime.step("research task")
        assert step.evidence_useful is None
        assert runtime.state.information_needs
        assert runtime.state.observations[-1]["evidence_evaluated"] is True
        assert any(entry.kind == "information_evidence_error" for entry in runtime.audit.entries)
    asyncio.run(run())


def test_evaluator_exception_preserves_observation_and_need():
    async def evaluate(question, result):
        raise RuntimeError(f"evaluation unavailable for {result}")

    async def run():
        runtime = _runtime(evaluate)
        step = await runtime.step("research task")
        assert step.action_executed is True
        assert step.evidence_useful is None
        assert runtime.state.information_needs
        assert runtime.state.observations[-1]["result"] == "The source says the answer is 42."
        assert any(entry.kind == "information_evidence_error" for entry in runtime.audit.entries)
        assert all(
            "The source says the answer is 42." not in str(entry.data)
            for entry in runtime.audit.entries
        )
    asyncio.run(run())



def test_async_evaluator_does_not_hold_state_lock_during_intake():
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def evaluate(question, result):
            started.set()
            await release.wait()
            return True

        runtime = _runtime(evaluate)
        cycle = asyncio.create_task(runtime.step("research task"))
        await asyncio.wait_for(started.wait(), timeout=1.0)

        intake = await asyncio.wait_for(
            runtime.add_observation({"kind": "concurrent", "text": "arrived during evaluation"}),
            timeout=0.2,
        )
        assert any(
            item.get("kind") == "concurrent"
            for item in intake.observations
            if isinstance(item, dict)
        )

        release.set()
        step = await asyncio.wait_for(cycle, timeout=1.0)
        state = runtime.state
        information = next(
            item for item in state.observations
            if item.get("kind") == "information"
        )
        assert step.evidence_useful is True
        assert information["evidence_evaluated"] is True
        assert information["evidence_useful"] is True
        assert any(item.get("kind") == "concurrent" for item in state.observations)
        assert state.information_needs == ()
    asyncio.run(run())



def test_sync_evaluator_runs_off_event_loop_and_keeps_intake_live():
    async def run():
        started = threading.Event()
        release = threading.Event()
        started_at = {}

        def evaluate(question, result):
            started_at["time"] = time.perf_counter()
            started.set()
            release.wait(timeout=1.0)
            return True

        timer = threading.Timer(0.3, release.set)
        timer.start()
        runtime = _runtime(evaluate)
        cycle = asyncio.create_task(runtime.step("research task"))
        try:
            await asyncio.wait_for(asyncio.to_thread(started.wait, 1.0), timeout=1.2)
            await asyncio.wait_for(
                runtime.add_observation({"kind": "concurrent", "text": "sync evaluation in flight"}),
                timeout=0.2,
            )
            assert time.perf_counter() - started_at["time"] < 0.2
            release.set()
            step = await asyncio.wait_for(cycle, timeout=1.0)
            assert step.evidence_useful is True
            assert runtime.state.information_needs == ()
        finally:
            release.set()
            timer.cancel()
    asyncio.run(run())
