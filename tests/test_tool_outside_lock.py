"""E-04: a running tool must not stop the runtime from taking in evidence."""
import asyncio

from nsa.cognition.interfaces import ActionCandidate
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


class OneAction:
    async def propose(self, context):
        return CognitiveProposal(
            action_candidates=(ActionCandidate("look", {}),), belief_updates=({"b": 1},),
        )


class Allow:
    def authorize(self, state, action):
        return True


def test_evidence_can_be_recorded_while_a_tool_runs():
    class Tool:
        async def execute(self, action):
            await runtime.add_observation("arrived during the tool")
            return "done"

    runtime = UnifiedCognitiveRuntime(OneAction(), authorizer=Allow(), executor=Tool())

    async def run():
        return await asyncio.wait_for(runtime.step("t"), 2)

    step = asyncio.run(run())
    state = runtime.state
    assert step.action_executed and step.action_result == "done"
    assert "arrived during the tool" in state.observations
    assert state.last_action_result == "done"
    assert state.cycle_count == 1 and state.beliefs == ({"b": 1},)
    assert step.revision_after == state.revision
