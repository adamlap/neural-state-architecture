import asyncio

import pytest

from nsa.cce import CanonicalCCERuntime, TickInput
from nsa.cognition.interfaces import ActionCandidate
from nsa.core.state import CanonicalState, CognitiveStateUpdate
from nsa.runtime.canonical_feedback import CanonicalCognitiveFeedback
from nsa.runtime.cce_governed_feedback import CognitiveFeedbackProposal
from nsa.runtime.operating_runtime import NSAOperatingRuntime
from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.sensory.signals import Modality, NeuralSignal


def make_signal():
    return NeuralSignal(
        source="camera",
        modality=Modality.VISION,
        values=(0.5, 0.25),
        timestamp=1.0,
        confidence=0.9,
        salience=0.9,
    )


def test_selected_sensory_feedback_commits_only_through_canonical_cce():
    canonical = CanonicalCCERuntime(CanonicalState())
    writer = CanonicalCognitiveFeedback(canonical, dimension=2)
    operating = NSAOperatingRuntime(None, canonical_feedback=writer)

    result = operating.step([make_signal()], dt=1.0)

    assert len(result.feedback) == 1
    assert result.feedback[0].accepted
    assert canonical.state.step == 1
    assert canonical.state.cognitive.update_count == 1
    assert len(canonical.state.cognitive.working) == 2
    assert operating.state is None
    assert writer.snapshot().revision == canonical.state.step


def test_canonical_feedback_rejects_stale_revision_without_overwriting_state():
    canonical = CanonicalCCERuntime(CanonicalState())
    writer = CanonicalCognitiveFeedback(canonical, dimension=2)
    first = writer.apply(
        CognitiveFeedbackProposal((1.0, 0.0), confidence=1.0, source="sensor:a"),
        dt=1.0,
    )
    assert first.accepted

    stale = canonical.tick(TickInput(
        cognitive_update=CognitiveStateUpdate(
            working=(9.0, 9.0), source="stale", expected_step=0,
        ),
        provenance_source="stale",
    ))
    assert not stale.receipt.committed
    assert canonical.state.cognitive.working != (9.0, 9.0)
    assert canonical.state.step == 1


def test_operating_runtime_requires_exactly_one_state_owner():
    with pytest.raises(ValueError, match="exactly one"):
        NSAOperatingRuntime()
    canonical = CanonicalCCERuntime(CanonicalState())
    writer = CanonicalCognitiveFeedback(canonical, dimension=2)
    with pytest.raises(ValueError, match="exactly one"):
        NSAOperatingRuntime(PersistentCognitiveState(2), canonical_feedback=writer)


def test_sensory_delta_queues_during_busy_writer_and_rebases_after_commit():
    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()
        canonical = CanonicalCCERuntime(CanonicalState())
        writer = CanonicalCognitiveFeedback(canonical, dimension=2)

        async def blocked_effect(action, state):
            entered.set()
            await release.wait()
            return "finished"

        active = asyncio.create_task(canonical.tick_async(
            TickInput(action_candidates=(ActionCandidate("wait", expected_utility=0.5),)),
            executor=blocked_effect,
        ))
        await asyncio.wait_for(entered.wait(), timeout=2)
        queued = writer.apply(
            CognitiveFeedbackProposal((1.0, 0.0), confidence=1.0, source="sensor:queued"),
            dt=1.0,
        )
        assert queued.queued and not queued.accepted
        assert canonical.pending_count == 1
        assert canonical.state.step == 0
        release.set()
        await active
        drained = canonical.tick()
        assert drained.receipt.committed
        assert canonical.pending_count == 0
        assert canonical.state.step == 2
        assert canonical.state.cognitive.update_count == 1
        assert canonical.state.cognitive.working[0] > 0.0

    asyncio.run(scenario())
