import asyncio

import pytest

from nsa.cognition.model import CognitiveProposal
from nsa.enforcement import PolicyEngine
from nsa.governance import IdentityRegistry, ReferenceMonitor, local_session
from nsa.policy import NSAPolicy
from nsa.runtime.anticipation import AnticipatoryController
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.persistent_cognition import PersistentCognitionRunner, PersistentGoal
from nsa.runtime.persistent_progress import PersistentProgressMonitor, ProgressSignal
from nsa.runtime.persistent_strategy import GeometricStrategySelector
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation


class QuietModel:
    def __init__(self):
        self.contexts = []

    async def propose(self, context):
        self.contexts.append(context)
        return CognitiveProposal()


def embed(texts):
    return [(1.0, 0.0) if "engine" in text.lower() or "query" in text.lower()
            else (0.0, 1.0) for text in texts]


def memory(record_id, content):
    return MemoryRecord(
        record_id, MemoryKind.SEMANTIC, content, "test", 0.9,
        MemoryValidation.PROVISIONAL, 1.0,
    )


def runtime(monitor, principal):
    return GovernedCognitiveRuntime(
        monitor, local_session(monitor.registry, principal), QuietModel(),
        geometry_embedder=embed,
    )


def test_governed_geometry_indexes_only_admitted_content_and_records_lineage():
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
    cognitive = runtime(monitor, "alice")

    record_id = asyncio.run(cognitive.add_memory(memory("m1", "engine drives pump")))
    matches = cognitive.geometric_recall("engine query")

    assert matches[0].source_id == record_id
    derived = next(
        item for item in cognitive.record_ids
        if monitor.provenance(cognitive.session, item)["kind"] == "derived"
    )
    provenance = monitor.provenance(cognitive.session, derived)
    assert provenance["owners"] == {"alice"}
    assert provenance["parents"] == (record_id,)


def test_revoking_shared_memory_removes_it_from_geometric_recall_immediately():
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
    owner = runtime(monitor, "owner")
    reader = runtime(monitor, "reader")
    source_id = asyncio.run(owner.add_memory(memory("shared", "engine drives pump")))
    monitor.grant(owner.session, owner.memory_domain, "reader")
    asyncio.run(reader.share_in(source_id))

    assert reader.geometric_recall("engine query")
    monitor.revoke(owner.session, owner.memory_domain, "reader")

    assert reader.geometric_recall("engine query") == ()
    assert reader.geometry.size == 0


def test_geometric_observation_trajectory_is_exposed_without_changing_cognition():
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
    cognitive = runtime(monitor, "alice")
    asyncio.run(cognitive.add_observation("engine starts"))
    asyncio.run(cognitive.add_observation("garden grows"))

    trajectory = cognitive.geometric_trajectory
    assert trajectory is not None
    assert trajectory.steps == 2
    assert trajectory.dimension == 2


def test_geometry_is_opt_in_and_disabled_recall_is_explicit():
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
    cognitive = GovernedCognitiveRuntime(
        monitor, local_session(monitor.registry, "alice"), QuietModel(),
    )
    try:
        cognitive.geometric_recall("query")
    except RuntimeError as error:
        assert "disabled" in str(error)
    else:
        raise AssertionError("geometric recall should require explicit opt-in")


def test_geometric_recall_is_injected_as_evidence_in_the_cognitive_context():
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
    model = QuietModel()
    cognitive = GovernedCognitiveRuntime(
        monitor, local_session(monitor.registry, "alice"), model,
        geometry_embedder=embed,
    )
    asyncio.run(cognitive.add_memory(memory("m-engine", "engine drives the pump")))
    asyncio.run(cognitive.add_memory(memory("m-garden", "garden plants need water")))
    asyncio.run(cognitive.step("engine query"))

    geometric = model.contexts[-1].metadata["runtime_context"]["geometric"]
    assert geometric["memory"][0]["content"] == "engine drives the pump"
    assert geometric["memory"][0]["similarity"] > 0.9
    assert geometric["metric"] == "cosine"


def test_persistent_goal_preserves_governed_recall():
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
    model = QuietModel()
    cognitive = GovernedCognitiveRuntime(
        monitor, local_session(monitor.registry, "alice"), model, geometry_embedder=embed,
    )
    asyncio.run(cognitive.add_memory(memory("m-engine", "engine drives the pump")))
    runner = PersistentCognitionRunner(
        cognitive, PersistentGoal("pump", "engine query"),
        is_complete=lambda state, step: state.cycle_count == 2, max_consecutive_errors=1,
    )
    result = asyncio.run(runner.run(max_cycles=2, max_duration_seconds=10))
    assert result.status == "completed", result.checkpoint.last_error
    contexts = [item.metadata["runtime_context"] for item in model.contexts]
    assert [item["persistent_cycle"] for item in contexts] == [1, 2]
    assert contexts[-1]["persistent_goal_id"] == "pump"
    assert contexts[-1]["geometric"]["memory"][0]["record_id"] == "m-engine"


def test_governed_checkpoint_requires_the_original_principal():
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
    alice = runtime(monitor, "alice")
    bob = runtime(monitor, "bob")
    goal = PersistentGoal("pump", "engine query")

    def unfinished(state, step):
        return False

    first = PersistentCognitionRunner(alice, goal, is_complete=unfinished)
    checkpoint = asyncio.run(first.run(max_cycles=1)).checkpoint
    asyncio.run(bob.step(goal.objective))
    assert checkpoint.last_revision == bob.state.revision
    assert checkpoint.principal_id == "alice"
    with pytest.raises(ValueError, match="principal"):
        PersistentCognitionRunner(bob, goal, is_complete=unfinished, checkpoint=checkpoint)


def test_governed_metadata_cannot_replace_evidence():
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
    cognitive = runtime(monitor, "alice")
    with pytest.raises(ValueError, match="controller metadata"):
        asyncio.run(cognitive.step("query", observations=("unused",), context_metadata={"geometric": {}}))
    assert not cognitive.state.observations


@pytest.mark.asyncio
async def test_resume_rechecks_consent_before_recall_and_forecasting():
    monitor = ReferenceMonitor(IdentityRegistry(), PolicyEngine(NSAPolicy()))
    owner = runtime(monitor, "owner")
    model = QuietModel()
    reader = GovernedCognitiveRuntime(
        monitor, local_session(monitor.registry, "reader"), model,
        geometry_embedder=embed, anticipator=AnticipatoryController(),
    )
    record = await owner.add_memory(memory("shared", "engine drives pump"))
    monitor.grant(owner.session, owner.memory_domain, "reader")
    await reader.share_in(record)
    goal = PersistentGoal("pump", "engine query")

    def runner(checkpoint=None):
        return PersistentCognitionRunner(
            reader, goal, checkpoint=checkpoint,
            is_complete=lambda state, step: state.cycle_count == 3,
            progress_evaluator=lambda state, step: ProgressSignal(
                cycle=state.cycle_count, strategy="inspect", strategy_reward=0.8,
            ),
            progress_monitor=PersistentProgressMonitor(),
            strategy_selector=GeometricStrategySelector(("inspect", "lookup"), exploration=0.0),
        )

    first = await runner().run(max_cycles=2)
    assert first.status == "budget_exhausted"
    assert model.contexts[-1].metadata["runtime_context"]["geometric"]["memory"]
    monitor.revoke(owner.session, owner.memory_domain, "reader")
    resumed = await runner(first.checkpoint).run(max_cycles=1)
    assert resumed.status == "completed"
    context = model.contexts[-1]
    control = context.metadata["runtime_context"]
    assert control["persistent_cycle"] == 3
    assert control["strategy_recommendation"]["strategy"] == "inspect"
    assert control["geometric"]["memory"] == ()
    assert not context.state.memory
    assert context.metadata["anticipation"]["prediction_error"] is None
    assert len(resumed.checkpoint.strategy_snapshot.experiences) == 3
