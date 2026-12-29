"""Run `python -m scripts.benchmark_runtime` from the checkout. No model server required."""

import asyncio
import json
import tempfile
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from nsa.cognition.model import CognitiveProposal
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.persistent_cognition import PersistentCognitionRunner, PersistentGoal
from nsa.runtime.prompt_context import render_context
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.state_contracts import MemoryKind, MemoryRecord, MemoryValidation
from nsa.runtime.unified_runtime import CognitiveRuntimeState, UnifiedCognitiveRuntime


class Probe:
    def __init__(self, expected):
        self.expected = expected
        self.calls = 0

    async def propose(self, context):
        self.calls += 1
        if context.state.memory != self.expected:
            raise ValueError("unexpected model-visible memory")
        return CognitiveProposal()


async def measure(size, samples=40):
    memory = tuple(
        MemoryRecord(str(index), MemoryKind.SEMANTIC, f"station{index} service west",
                     "benchmark", 0.9, MemoryValidation.PROVISIONAL, 1.0)
        for index in range(size)
    )
    state = CognitiveRuntimeState(memory=memory)
    retriever = MemoryRetriever(fallback=True)
    probe = Probe(memory[:1])
    timings = {key: [] for key in ("snapshot", "retrieval", "step", "admission")}
    for iteration in range(samples + 3):
        runtime = UnifiedCognitiveRuntime(probe, initial_state=state)
        writer = UnifiedCognitiveRuntime(probe, initial_state=state)
        start = perf_counter_ns()
        snapshot = runtime.state
        copied = perf_counter_ns()
        selected = retriever.retrieve(snapshot.memory, ["station0"], 2.0)
        retrieved = perf_counter_ns()
        await runtime.step("station0")
        stepped = perf_counter_ns()
        await writer.add_observation("station0")
        written = perf_counter_ns()
        if selected != probe.expected or probe.calls != iteration + 1:
            raise ValueError("unexpected retrieval or proposal count")
        if iteration >= 3:
            timings["snapshot"].append(copied - start)
            timings["retrieval"].append(retrieved - copied)
            timings["step"].append(stepped - retrieved)
            timings["admission"].append(written - stepped)
    return {
        name: {"median_ms": median(values) / 1e6, "p95_ms": sorted(values)[ceil(samples * 0.95) - 1] / 1e6}
        for name, values in timings.items()
    }


class Concluder:
    """Draws one conclusion a cycle and records how long its prompt would be."""

    def __init__(self):
        self.prompt_words = 0

    async def propose(self, context):
        self.prompt_words = len(render_context(
            context, "Answer.", max_tokens=200, count_tokens=lambda text: len(text.split()),
        ).split())
        return CognitiveProposal(belief_updates=({"claim": f"after {context.state.revision}"},), confidence=0.5)


async def measure_long_run(stops=(50, 100, 200, 400)):
    """Governed run with one observation, conclusion and checkpoint a cycle."""
    found = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "goal.json"
        model = Concluder()
        runtime = GovernedCognitiveRuntime.local(model)
        write, saves = runtime.checkpoint_writer(path), []

        def timed(checkpoint, state):
            start = perf_counter_ns()
            write(checkpoint, state)
            saves.append((perf_counter_ns() - start) / 1e6)

        runner = PersistentCognitionRunner(
            runtime, PersistentGoal("benchmark", "watch"), is_complete=lambda *_: False, checkpoint_writer=timed,
        )
        for stop in stops:
            for cycle in range(runner.checkpoint.total_cycles, stop):
                await runtime.add_observation(f"reading {cycle}")
                await runner.run(max_cycles=1)
            found[stop] = {"checkpoint_bytes": path.stat().st_size, "save_median_ms": median(saves[-20:]),
                           "prompt_words": model.prompt_words}
    return found


async def main():
    print(json.dumps({
        "by_memory_records": {size: await measure(size) for size in (0, 32, 128, 512)},
        "by_cycles": await measure_long_run(),
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(main())