"""R1: the cognitive runtime running on the governance kernel."""
import asyncio
from dataclasses import replace

import pytest

from nsa.cognition.interfaces import ActionCandidate, Prediction
from nsa.cognition.model import CognitiveProposal
from nsa.cognition.tools import ToolRegistry, ToolSpec
from nsa.enforcement import PolicyEngine
from nsa.governance import AccessDenied, IdentityRegistry, ReferenceMonitor, local_session
from nsa.policy import NSAPolicy, PolicyRule
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime

POLICY = NSAPolicy(prohibited=(PolicyRule("destruction", patterns=("wipe",)),))
TOOL = ToolSpec("lookup", "read")


def memory(record_id, text):
    return MemoryRecord(record_id, MemoryKind.SEMANTIC, text, "test", 0.9, MemoryValidation.PROVISIONAL, 1.0)


class Model:
    """Claims what it can see, and asks for a lookup."""

    def __init__(self, question="status"):
        self.question, self.seen = question, []

    async def propose(self, context):
        contents = [r.content for r in context.state.memory]
        self.seen.append(contents)
        return CognitiveProposal(
            belief_updates=({"claim": " ".join(contents)},),
            predictions=(Prediction("x", metadata={"prediction_id": f"p{context.state.revision}"}),),
            action_candidates=(ActionCandidate("lookup", payload={"question": self.question},
                                               required_capabilities=("read",)),),
        )


def kernel():
    return ReferenceMonitor(IdentityRegistry(), PolicyEngine(POLICY))


@pytest.mark.asyncio
async def test_controlled_working_memory_preserves_sources():
    model = Model()
    runtime = GovernedCognitiveRuntime.local(model, working_memory_controls=True)
    sources = [await runtime.add_memory(memory(key, text)) for key, text in (
        ("first", "same"), ("old", "older"), ("second", "same"), ("last", "new"),
    )]
    assert await runtime.consolidate_memory(keep_last=2) == ("first", "old")
    assert await runtime.forget_memory(["last"]) == ("last",)
    await runtime.step("status")
    assert model.seen == [["same"]]
    assert runtime.state.memory == (memory("second", "same"),)
    assert runtime.monitor.read(runtime.session, sources[0]) == memory("first", "same")
    conclusion = runtime.monitor.provenance(runtime.session, runtime.record_ids[-1])
    assert conclusion["kind"] == "inferred"
    assert set(sources) <= set(conclusion["parents"])


@pytest.mark.asyncio
async def test_working_memory_controls_are_private_and_explicit():
    with pytest.raises(RuntimeError, match="disabled"):
        await GovernedCognitiveRuntime.local(Model()).consolidate_memory()
    with pytest.raises(ValueError, match="geometry"):
        GovernedCognitiveRuntime.local(Model(), working_memory_controls=True, geometry_embedder=lambda _: (1.,))
    monitor = kernel()
    runtime = GovernedCognitiveRuntime(monitor, local_session(monitor.registry, "alice"), Model(),
                                       working_memory_controls=True)
    first = memory("a", "same")
    source = await runtime.add_memory(first)
    await runtime.add_memory(replace(first, record_id="b"))
    await runtime.add_memory(replace(first, record_id="c", evidence_ids=("other",)))
    assert await runtime.consolidate_memory() == ("a",)
    before = runtime.state
    with pytest.raises(ValueError):
        await runtime.forget_memory(["b", "unknown"])
    with pytest.raises(ValueError):
        await runtime.consolidate_memory(keep_last=-1)
    with pytest.raises(AccessDenied):
        await runtime.share_in(source)
    local_session(monitor.registry, "bob")
    with pytest.raises(AccessDenied):
        await runtime.forget_memory(["b"])
    assert runtime.state == before


def test_local_public_runtime_requires_a_grant_and_respects_policy():
    import nsa
    import nsa.runtime

    assert nsa.GovernedCognitiveRuntime is nsa.runtime.GovernedCognitiveRuntime
    assert nsa.PersistentCognitionRunner is nsa.runtime.PersistentCognitionRunner
    assert nsa.PersistentGoal is nsa.runtime.PersistentGoal
    calls = []
    model = Model()
    runtime = nsa.GovernedCognitiveRuntime.local(
        model, principal="operator", policy=POLICY, tools=ToolRegistry((TOOL,)),
    )
    runtime.monitor.register_tool("lookup", lambda question: calls.append(question))
    assert not asyncio.run(runtime.step("check")).action_executed
    runtime.monitor.allow_tool("operator", "lookup")
    assert asyncio.run(runtime.step("check")).action_executed
    model.question = "wipe the disk"
    assert not asyncio.run(runtime.step("check")).action_executed
    assert calls == ["status"]


@pytest.mark.parametrize("reply", ["0", "2", "1 extra", "", "1\n2", "1"])
def test_action_menu_keeps_arguments_local_and_requires_exact_choice(reply):
    from nsa import ActionChoiceModel, CallableBackend

    prompts, calls = [], []

    def choose(prompt, *, state):
        prompts.append(prompt)
        return reply

    payload = {"question": "private-keyword"}
    model = ActionChoiceModel(CallableBackend(choose), {
        "Check status": ActionCandidate(payload=payload, **TOOL.to_action_defaults()),
    })
    payload["question"] = "changed"
    runtime = GovernedCognitiveRuntime.local(model, tools=ToolRegistry((TOOL,)))
    runtime.monitor.register_tool("lookup", lambda question: calls.append(question))
    runtime.monitor.allow_tool("local", "lookup")
    result = asyncio.run(runtime.step("status", observations=("private observation",)))
    assert "private" not in prompts[0]
    assert calls == (["private-keyword"] if reply == "1" else [])
    assert result.action_executed == (reply == "1")


def governed(monitor, name, model, calls=None, allow=True):
    calls = [] if calls is None else calls

    async def lookup(question):
        calls.append(question)
        return f"answer to {question}"

    if "lookup" not in monitor.tools:
        monitor.register_tool("lookup", lookup)
    if allow:
        monitor.allow_tool(name, "lookup")
    return GovernedCognitiveRuntime(monitor, local_session(monitor.registry, name), model,
                                    tools=ToolRegistry((TOOL,)))


def test_cognition_is_unchanged_and_its_results_are_owned():
    class Plain:
        async def execute(self, action):
            return f"answer to {action.payload['question']}"

    class Allow:
        def authorize(self, state, action):
            return True

    async def go():
        monitor = kernel()
        ruled = governed(monitor, "a", Model())
        plain = UnifiedCognitiveRuntime(Model(), tools=ToolRegistry((TOOL,)), authorizer=Allow(), executor=Plain())
        for runtime in (ruled, plain):
            await runtime.add_memory(memory("m1", "fact"))
            await runtime.step("task")
            await runtime.step("task")
        return ruled, plain

    ruled, plain = asyncio.run(go())
    for name in ("memory", "beliefs", "observations", "last_action_result"):
        assert getattr(ruled.state, name) == getattr(plain.state, name), name
    kinds = [ruled.monitor.provenance(ruled.session, r)["kind"] for r in ruled.record_ids]
    assert {"original", "inferred", "retrieved"} <= set(kinds)


@pytest.mark.parametrize("question, allow", [("status", False), ("wipe the disk", True)])
def test_ungranted_or_prohibited_tools_do_not_run_and_are_logged(question, allow):
    calls = []
    runtime = governed(kernel(), "a", Model(question), calls, allow=allow)

    step = asyncio.run(runtime.step("task"))

    assert calls == [] and not step.action_executed
    assert any(e.kind == "access" and e.data["operation"] == "authorize" and not e.data["allowed"]
               for e in runtime.monitor.audit.entries)


def test_another_owners_memory_needs_consent_and_leaves_when_revoked():
    async def go():
        monitor = kernel()
        a, b_model = governed(monitor, "a", Model()), Model()
        b = governed(monitor, "b", b_model)
        record = await a.add_memory(memory("m1", "from-a"))
        with pytest.raises(AccessDenied):
            await b.share_in(record)
        monitor.grant(a.session, a.memory_domain, "b")
        await b.share_in(record)
        await b.step("task")
        derived = b.record_ids[-1]
        owners = monitor.provenance(b.session, derived)["owners"]
        monitor.revoke(a.session, a.memory_domain, "b")
        await b.step("task")
        return owners, b_model, b

    owners, model, b = asyncio.run(go())

    assert owners == {"a", "b"}
    assert model.seen == [["from-a"], []]
    assert b.state.memory == ()
    assert not any("from-a" in str(belief) for belief in b.state.beliefs)


def test_memory_cannot_be_slipped_past_the_kernel():
    runtime = governed(kernel(), "a", Model())

    assert not hasattr(runtime, "runtime")
    with pytest.raises(TypeError):
        GovernedCognitiveRuntime(runtime.monitor, runtime.session, Model(), authorizer=object())
    with pytest.raises(TypeError, match="content must enter"):
        GovernedCognitiveRuntime(runtime.monitor, runtime.session, Model(),
                                 initial_state=CognitiveRuntimeState(memory=(memory("m", "smuggled"),)))
