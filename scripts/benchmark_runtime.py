"""Run `python -m scripts.benchmark_runtime` from the checkout. No model server required."""

import asyncio
import json
from math import ceil
from statistics import median
from time import perf_counter_ns

from nsa.cognition.model import CognitiveProposal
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


async def main():
    print(json.dumps({size: await measure(size) for size in (0, 32, 128, 512)}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())