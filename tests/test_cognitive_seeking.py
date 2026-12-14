import asyncio

import pytest

from nsa import InformationSeeker
from nsa.cognition.interfaces import ActionCandidate
from nsa.cognition.model import CognitiveProposal, InformationNeedProposal
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


class Model:
    def __init__(self, *proposals):
        self.proposals = list(proposals)

    async def propose(self, context):
        return self.proposals.pop(0) if self.proposals else CognitiveProposal()


class Allow:
    def authorize(self, state, action):
        return True


class Executor:
    def __init__(self, fail=False):
        self.actions = []
        self.fail = fail

    async def execute(self, action):
        self.actions.append(action)
        if self.fail:
            raise RuntimeError("down")
        return "port 8080"


def asking(gain=0.9, capability="read", actions=()):
    return CognitiveProposal(
        information_needs=(InformationNeedProposal(
            "Which port?", expected_information_gain=gain, preferred_capabilities=(capability,),
        ),),
        action_candidates=actions,
    )


def build(*proposals, tool=ToolSpec("search", "read"), authorizer=Allow(), executor=None):
    return UnifiedCognitiveRuntime(
        Model(*proposals), tools=ToolRegistry((tool,)), authorizer=authorizer,
        executor=executor, seeker=InformationSeeker(retry_after=3),
    )


def run(runtime, steps=1):
    async def go():
        return [await runtime.step() for _ in range(steps)]

    return asyncio.run(go())


def test_gathered_result_becomes_an_observation_and_retires_the_need():
    executor = Executor()
    runtime = build(asking(), executor=executor)

    result, = run(runtime)

    assert result.sought_question == "Which port?"
    assert executor.actions[0].payload == {"question": "Which port?"}
    state = runtime.state
    assert state.observations[-1]["result"] == "port 8080"
    assert state.information_needs == ()
    assert state.memory == ()


def test_default_authorizer_still_denies_and_the_need_is_not_hammered():
    executor = Executor()
    runtime = build(asking(), authorizer=None, executor=executor)

    results = run(runtime, 4)

    assert [item.sought_question for item in results] == ["Which port?", None, None, "Which port?"]
    assert not any(item.action_authorized for item in results)
    assert executor.actions == []
    assert len(runtime.state.information_needs) == 1


def test_failed_gathering_keeps_the_need():
    runtime = build(asking(), executor=Executor(fail=True))

    result, = run(runtime)

    assert result.action_error == "RuntimeError: down"
    assert len(runtime.state.information_needs) == 1


@pytest.mark.parametrize("proposal, tool", [
    (asking(gain=0.1), ToolSpec("search", "read")),
    (asking(capability="other"), ToolSpec("search", "read")),
    (asking(), ToolSpec("search", "read", side_effect=True)),
    (asking(), ToolSpec("search", "read", reversible=False)),
])
def test_ineligible_needs_and_unsafe_tools_are_skipped(proposal, tool):
    executor = Executor()
    result, = run(build(proposal, tool=tool, executor=executor))

    assert result.sought_question is None
    assert executor.actions == []


def test_model_proposed_action_takes_precedence():
    action = ActionCandidate("search", required_capabilities=("read",))
    result, = run(build(asking(actions=(action,)), executor=Executor()))

    assert result.sought_question is None
    assert result.selected_action.payload is None
