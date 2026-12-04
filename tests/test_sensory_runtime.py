"""Tests for continuous sensory runtime orchestration."""
import asyncio

import pytest

from nsa.sensory import (
    AttentionCandidate,
    Modality,
    NeuralEventBus,
    NeuralSignal,
    SalienceCompetition,
)
from nsa.sensory.cce_bridge import SensoryCCEProposalBridge
from nsa.sensory.runtime import SensoryRuntime


def signal(source: str, modality: Modality, values: tuple[float, ...], timestamp: float):
    return NeuralSignal(
        source=source,
        modality=modality,
        values=values,
        timestamp=timestamp,
        salience=0.8,
    )


def test_runtime_updates_local_regions_for_all_events_and_limits_global_selection():
    bus = NeuralEventBus()
    subscription = bus.subscribe()
    runtime = SensoryRuntime(
        subscription,
        attention=SalienceCompetition(capacity=1),
        cce_bridge=SensoryCCEProposalBridge(4),
    )
    signals = [
        signal("camera", Modality.VISION, (0.0, 0.0), 1.0),
        signal("camera", Modality.VISION, (1.0, 1.0), 2.0),
        signal("microphone", Modality.AUDIO, (0.2, 0.3), 1.0),
    ]

    result = runtime.process_batch(signals)

    assert len(result.observations) == 3
    assert len(result.attention) == 3
    assert sum(item.selected for item in result.attention) == 1
    assert len(result.proposals) == 1
    assert runtime.events_processed == 3
    assert runtime.batches_processed == 1
    assert len(runtime._regions) == 2
    assert result.observations[1].prediction.error > 0.0


def test_runtime_preserves_independent_dimensions_per_sensor():
    bus = NeuralEventBus()
    runtime = SensoryRuntime(bus.subscribe())

    runtime.process_batch([
        signal("camera", Modality.VISION, (1.0, 2.0, 3.0), 1.0),
        signal("microphone", Modality.AUDIO, (1.0, 2.0), 1.0),
    ])

    assert runtime._regions[("camera", "vision")][0].dimension == 3
    assert runtime._regions[("microphone", "audio")][0].dimension == 2


def test_runtime_goal_relevance_contributes_to_attention():
    bus = NeuralEventBus()
    runtime = SensoryRuntime(
        bus.subscribe(),
        attention=SalienceCompetition(capacity=1),
        goal_relevance=lambda item: 1.0 if item.source == "goal-source" else 0.0,
    )
    result = runtime.process_batch([
        signal("ordinary", Modality.TEXT, (0.1,), 1.0),
        signal("goal-source", Modality.TEXT, (0.1,), 1.0),
    ])

    selected = [item.candidate.signal.source for item in result.attention if item.selected]
    assert selected == ["goal-source"]


@pytest.mark.asyncio
async def test_runtime_run_drains_batches_and_stop_wakes_waiter():
    bus = NeuralEventBus()
    subscription = bus.subscribe(capacity=8)
    runtime = SensoryRuntime(subscription)
    received = []
    task = asyncio.create_task(
        runtime.run(received.append, batch_size=2, max_wait=0.02)
    )

    bus.publish(signal("camera", Modality.VISION, (0.0,), 1.0))
    bus.publish(signal("camera", Modality.VISION, (1.0,), 2.0))
    for _ in range(50):
        if received:
            break
        await asyncio.sleep(0.002)

    assert len(received) == 1
    assert len(received[0].observations) == 2
    await runtime.stop()
    await asyncio.wait_for(task, timeout=0.2)
    assert runtime.events_processed == 2


@pytest.mark.asyncio
async def test_runtime_exits_when_bus_closes():
    bus = NeuralEventBus()
    runtime = SensoryRuntime(bus.subscribe())
    task = asyncio.create_task(runtime.run())
    await asyncio.sleep(0)
    bus.close()
    await asyncio.wait_for(task, timeout=0.2)
