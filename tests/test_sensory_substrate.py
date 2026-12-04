import asyncio

import pytest

from nsa.sensory import (
    BackpressurePolicy,
    Modality,
    NeuralEventBus,
    NeuralSignal,
    PredictiveRegion,
    TrailingField,
)


def signal(value, *, sequence=0):
    return NeuralSignal(
        source="camera.encoder",
        modality=Modality.VISION,
        values=(float(value), 0.0),
        sequence=sequence,
    )


def test_signal_rejects_invalid_numeric_state():
    with pytest.raises(ValueError):
        NeuralSignal(source="camera", modality=Modality.VISION, values=(float("nan"),))


def test_trailing_field_retains_and_decays_input():
    field = TrailingField(2, time_constant=1.0)
    first = field.update((1.0, 0.0), dt=1.0)
    assert 0.0 < first.values[0] < 1.0
    second = field.update((0.0, 0.0), dt=1.0)
    assert 0.0 < second.values[0] < first.values[0]
    assert second.updates == 2


def test_trailing_field_rejects_dimension_mismatch():
    field = TrailingField(2)
    with pytest.raises(ValueError):
        field.update((1.0,), dt=0.1)


def test_predictive_region_detects_unexpected_change():
    region = PredictiveRegion(1, error_threshold=0.2)
    first = region.observe((0.0,))
    second = region.observe((0.0,))
    third = region.observe((1.0,))
    assert first.error == 0.0
    assert second.error == 0.0
    assert third.surprising
    assert third.error > 0.2


def test_bus_fans_out_and_isolates_slow_subscriber():
    bus = NeuralEventBus(default_capacity=1)
    fast = bus.subscribe()
    slow = bus.subscribe(capacity=1, policy=BackpressurePolicy.DROP_OLDEST)
    bus.publish(signal(1.0, sequence=1))
    bus.publish(signal(2.0, sequence=2))
    assert fast.dropped_count == 1
    assert slow.dropped_count == 1
    assert asyncio.run(fast.get()).sequence == 2
    assert asyncio.run(slow.get()).sequence == 2


def test_bus_reject_new_is_per_subscriber():
    bus = NeuralEventBus(default_capacity=1)
    reject = bus.subscribe(policy=BackpressurePolicy.REJECT_NEW)
    bus.publish(signal(1.0))
    assert bus.publish(signal(2.0)) == 0
    assert reject.dropped_count == 1
    assert bus.rejected == 1


def test_bus_closes_and_unsubscribes():
    bus = NeuralEventBus()
    subscription = bus.subscribe()
    asyncio.run(subscription.close())
    assert bus.subscriber_count == 0
    bus.close()
    with pytest.raises(Exception):
        bus.subscribe()


def test_bus_close_wakes_a_blocked_consumer():
    bus = NeuralEventBus()
    subscription = bus.subscribe()

    async def consume_until_closed():
        async def close_soon():
            await asyncio.sleep(0)
            bus.close()

        closer = asyncio.create_task(close_soon())
        with pytest.raises(RuntimeError):
            await subscription.get()
        await closer

    asyncio.run(consume_until_closed())
\n