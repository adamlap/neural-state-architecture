import asyncio
from copy import deepcopy

import pytest

from nsa.sensory.attention import SalienceCompetition
from nsa.sensory.bus import NeuralEventBus
from nsa.sensory.cce_bridge import SensoryCCEProposalBridge
from nsa.sensory.runtime import SensoryRuntime
from nsa.sensory.signals import Modality, NeuralSignal


def signal(timestamp, values=(0.2, 0.4)):
    return NeuralSignal(
        source="camera", modality=Modality.VISION, values=values,
        timestamp=timestamp, confidence=0.8, salience=0.7,
    )


def runtime():
    bus = NeuralEventBus()
    subscription = bus.subscribe()
    attention = SalienceCompetition(capacity=2, reliability_weight=0.2)
    attention.set_source_reliability({"camera": 0.75})
    return SensoryRuntime(
        subscription,
        attention=attention,
        cce_bridge=SensoryCCEProposalBridge(4, confidence_scale=0.8),
        time_constant=0.7,
    )


def test_sensory_runtime_checkpoint_round_trip_preserves_predictive_dynamics():
    source = runtime()
    source.process_batch([signal(1.0), signal(2.0, (0.4, 0.1))])
    checkpoint = source.checkpoint()

    restored = runtime()
    restored.restore_checkpoint(checkpoint)

    assert restored.region_snapshots() == source.region_snapshots()
    assert restored.batches_processed == source.batches_processed
    assert restored.events_processed == source.events_processed
    assert restored.attention.weights == pytest.approx(source.attention.weights)
    assert restored.attention._source_reliability == source.attention._source_reliability

    next_signal = signal(3.0, (0.6, 0.2))
    assert restored.process_batch([next_signal]) == source.process_batch([next_signal])


def test_sensory_checkpoint_validation_is_atomic():
    source = runtime()
    source.process_batch([signal(1.0)])
    target = runtime()
    target.process_batch([signal(4.0, (0.8, 0.9))])
    before = target.region_snapshots()
    invalid = deepcopy(source.checkpoint())
    invalid["regions"][0]["predictor"]["velocity"] = [float("nan"), 0.0]

    with pytest.raises(ValueError, match="velocity"):
        target.restore_checkpoint(invalid)
    assert target.region_snapshots() == before


def test_sensory_checkpoint_rejects_pending_bus_events_and_active_consumer():
    sensory = runtime()
    sensory.subscription._bus.publish(signal(1.0))
    with pytest.raises(RuntimeError, match="pending sensory"):
        sensory.checkpoint()

    async def active_consumer():
        active = runtime()
        task = asyncio.create_task(active.run())
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="quiescent"):
            active.checkpoint()
        await active.stop()
        await task

    asyncio.run(active_consumer())
