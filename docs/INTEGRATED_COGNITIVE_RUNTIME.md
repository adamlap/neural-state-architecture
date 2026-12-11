# Integrated Cognitive Runtime

NSA now exposes `IntegratedCognitiveRuntime`, which connects the continuous sensory substrate to the provider-neutral cognitive runtime.

## What happens on each step

1. Incoming `NeuralSignal` values are routed to their local (source, modality) region.
2. Every event updates its local temporal predictor and trailing field. No token conversion is required by this layer.
3. Competitive attention identifies a bounded set of events for global broadcast.
4. Selected events become bounded CCE proposals and pass through `GovernedCognitiveFeedback`; sensory code cannot directly mutate hard authority.
5. The cognitive model receives one `IntegratedObservation` containing the complete local sensory batch, attention decisions, governed CCE feedback result, updated continuous-state snapshot and region-local state.
6. The model returns a `CognitiveProposal`. `UnifiedCognitiveRuntime` commits soft cognitive state and independently governs any proposed external action.

The important design point is that local processing and global attention are different. The model can inspect all locally processed events while also seeing which events won the scarce global broadcast budget. This avoids throwing away unselected sensory evidence and avoids pretending that attention selection is perception itself.

## Minimal usage

```python
import asyncio

from nsa.cognition.model import CognitiveProposal
from nsa.runtime import (
    IntegratedCognitiveRuntime,
    NSAOperatingRuntime,
    PersistentCognitiveState,
    UnifiedCognitiveRuntime,
)
from nsa.sensory.signals import Modality, NeuralSignal


class MyCognitiveModel:
    async def propose(self, context):
        # context.observations contains IntegratedObservation objects.
        # Return beliefs, predictions, goals, information needs or action candidates.
        return CognitiveProposal(confidence=0.7)


async def main():
    continuous = NSAOperatingRuntime(PersistentCognitiveState(128))
    cognition = UnifiedCognitiveRuntime(MyCognitiveModel())
    runtime = IntegratedCognitiveRuntime(continuous, cognition)

    signal = NeuralSignal(
        source="camera-1",
        modality=Modality.VISION,
        values=(0.1, 0.2, 0.3),
    )
    result = await runtime.step([signal], task="understand the scene")
    print(result.cognition.revision_after)


asyncio.run(main())
```

## Boundaries

- The cognitive model is replaceable; this layer does not depend on a particular LLM or transformer.
- Sensor values remain numeric modality-specific representations; this layer does not require tokenization.
- Local temporal state is updated for every observation. Attention only bounds global broadcast.
- The CCE state and cognitive workspace remain separately owned and are both exposed as read-only snapshots.
- Model-generated beliefs are not verified memories.
- Model-generated action candidates are not authority. The unified runtime's independent authorizer and executor remain required; default behavior denies external actions.
- This is a working integration milestone, not a claim of biological equivalence, consciousness or general intelligence.

## Why this matters

Before this integration, NSA had a continuous sensory runtime and a model-independent cognitive runtime, but they could be run independently. This coordinator makes them one executable cognitive loop: perception updates persistent substrate state, attention controls global broadcast, and the model reasons over the resulting state without owning it.
