import asyncio

import pytest

from nsa import CognitiveFocus
from nsa.cognition.model import CognitiveProposal, InformationNeedProposal
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


class Scripted:
    """Returns the next proposal and remembers what it was shown."""

    def __init__(self, *proposals):
        self.proposals = list(proposals)
        self.seen = []

    async def propose(self, context):
        self.seen.append(context.state)
        return self.proposals.pop(0) if self.proposals else CognitiveProposal()


def need(question, urgency=0.0, gain=0.0):
    return InformationNeedProposal(question, urgency=urgency, expected_information_gain=gain)


def run(runtime, steps):
    async def go():
        for _ in range(steps):
            await runtime.step()

    asyncio.run(go())


def test_model_sees_only_the_highest_ranked_entries_but_state_keeps_all():
    model = Scripted(CognitiveProposal(
        goal_updates=({"goal": "low", "priority": 0.1}, {"goal": "high", "priority": 0.9}),
        information_needs=(need("minor", 0.1), need("major", 0.9)),
    ))
    runtime = UnifiedCognitiveRuntime(model, focus=CognitiveFocus(max_goals=1, max_needs=1))
    run(runtime, 2)

    shown = model.seen[1]
    assert [goal["goal"] for goal in shown.goals] == ["high"]
    assert [item.question for item in shown.information_needs] == ["major"]
    assert len(runtime.state.goals) == 2
    assert len(runtime.state.information_needs) == 2


def test_repeats_merge_and_finished_goals_retire():
    model = Scripted(
        CognitiveProposal(
            goal_updates=({"id": "g1", "goal": "ship", "priority": 0.8}, {"goal": "Tidy up"}),
            information_needs=(need("Which port?"),),
        ),
        CognitiveProposal(
            goal_updates=({"id": "g1", "status": "done"}, {"goal": "tidy  up", "priority": 0.2},
                          {"id": "unknown", "status": "active"}),
            information_needs=(need("which  port?", 0.5),),
        ),
    )
    runtime = UnifiedCognitiveRuntime(model, focus=CognitiveFocus())
    run(runtime, 2)

    assert [goal["priority"] for goal in runtime.state.goals] == [0.2]
    assert [item.urgency for item in runtime.state.information_needs] == [0.5]


def test_needs_expire_unless_raised_again():
    model = Scripted(
        CognitiveProposal(information_needs=(need("stale"), need("fresh"))),
        CognitiveProposal(information_needs=(need("fresh"),)),
    )
    runtime = UnifiedCognitiveRuntime(model, focus=CognitiveFocus(need_ttl=2))
    run(runtime, 3)

    assert [item.question for item in runtime.state.information_needs] == ["fresh"]


def test_resolving_a_need_removes_it():
    model = Scripted(CognitiveProposal(information_needs=(need("Which port?"),)))
    runtime = UnifiedCognitiveRuntime(model)
    run(runtime, 1)

    state = asyncio.run(runtime.resolve_information_need("which port?"))

    assert state.information_needs == ()
    with pytest.raises(KeyError):
        asyncio.run(runtime.resolve_information_need("which port?"))


def test_without_focus_entries_accumulate_unchanged():
    proposal = CognitiveProposal(goal_updates=({"goal": "same"},), information_needs=(need("same"),))
    model = Scripted(proposal, proposal)
    runtime = UnifiedCognitiveRuntime(model, focus=None)
    run(runtime, 2)

    assert len(runtime.state.goals) == 2
    assert len(runtime.state.information_needs) == 2
    assert "raised_at_cycle" not in runtime.state.information_needs[0].metadata


def test_placeholder_ids_do_not_merge_distinct_goals():
    model = Scripted(CognitiveProposal(goal_updates=(
        {"id": "none", "goal": "find the cause"}, {"id": "None", "goal": "tell customers"},
    )))
    runtime = UnifiedCognitiveRuntime(model, focus=CognitiveFocus())
    run(runtime, 1)

    assert [goal["goal"] for goal in runtime.state.goals] == ["find the cause", "tell customers"]


def test_runtime_names_the_top_goal_so_the_model_need_not_rank():
    seen = []

    class Reader(Scripted):
        async def propose(self, context):
            seen.append(context.metadata.get("current_goal"))
            return await super().propose(context)

    model = Reader(CognitiveProposal(
        goal_updates=({"goal": "low", "priority": 0.1}, {"goal": "high", "priority": 0.9}),
    ))
    run(UnifiedCognitiveRuntime(model, focus=CognitiveFocus()), 2)

    assert seen[0] is None
    assert seen[1]["goal"] == "high"
