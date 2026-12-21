import asyncio

from nsa.cognition.model import CognitiveProposal
from nsa.enforcement import PolicyEngine
from nsa.governance import IdentityRegistry, ReferenceMonitor, local_session
from nsa.policy import NSAPolicy
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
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
