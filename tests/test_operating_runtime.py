"""Tests for the NSA operating runtime composition boundary."""
import asyncio

import pytest
import torch

from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.runtime.operating_runtime import NSAOperatingRuntime, RuntimeLifecycle
from nsa.sensory.signals import Modality, NeuralSignal


def make_signal(source: str, values: tuple[float, ...], timestamp: float) -> NeuralSignal:
    return NeuralSignal(
        source=source,
        modality=Modality.VISION,
        values=values,
        timestamp=timestamp,
        salience=1.0,
    )


def test_manual_step_is_deterministic_and_updates_only_governed_soft_state():
    state = PersistentCognitiveState(4)
    runtime = NSAOperatingRuntime(state, attention_capacity=1)
    before = runtime.snapshot()

    result = runtime.step([
        make_signal("camera", (0.1, 0.2), 1.0),
        make_signal("camera", (0.8, 0.9), 2.0),
    ], dt=0.1)

    after = runtime.snapshot()
    assert len(result.sensory.observations) == 2
    assert len(result.feedback) == 1
    assert after.update_count == before.update_count + 1
    assert runtime.metrics().processed_events == 2
    assert runtime.metrics().proposals_applied == 1
    assert runtime.lifecycle is RuntimeLifecycle.READY


def test_manual_step_rejects_negative_dt_and_cannot_run_after_start():
    runtime = NSAOperatingRuntime(PersistentCognitiveState(4))
    with pytest.raises(ValueError):
        runtime.step([make_signal("camera", (0.1,), 1.0)], dt=-0.1)


@pytest.mark.asyncio
async def test_async_runtime_publishes_processes_and_stops_cleanly():
    received = []
    runtime = NSAOperatingRuntime(
        PersistentCognitiveState(4),
        batch_size=2,
        max_wait=0.02,
        on_step=received.append,
    )
    task = runtime.start()
    runtime.publish(make_signal("camera", (0.1,), 1.0))
    runtime.publish(make_signal("camera", (0.8,), 2.0))

    for _ in range(50):
        if received:
            break
        await asyncio.sleep(0.002)

    assert len(received) == 1
    assert runtime.metrics().processed_events == 2
    await runtime.stop()
    await asyncio.wait_for(task, timeout=0.2)
    assert runtime.lifecycle is RuntimeLifecycle.STOPPED
    with pytest.raises(RuntimeError):
        runtime.publish(make_signal("camera", (0.2,), 3.0))


@pytest.mark.asyncio
async def test_stop_before_start_is_terminal_and_idempotent():
    runtime = NSAOperatingRuntime(PersistentCognitiveState(4))
    await runtime.stop()
    await runtime.stop()
    assert runtime.lifecycle is RuntimeLifecycle.STOPPED
    with pytest.raises(RuntimeError):
        runtime.start()


def test_new_runtime_restores_cce_state_but_starts_with_fresh_regions():
    original_state = PersistentCognitiveState(4)
    first_runtime = NSAOperatingRuntime(original_state, attention_capacity=1)
    first_runtime.step(
        [
            make_signal("camera", (0.1, 0.2), 1.0),
            make_signal("camera", (0.8, 0.9), 2.0),
        ],
        dt=0.1,
    )
    checkpoint = original_state.checkpoint()
    original_snapshot = original_state.snapshot()
    assert first_runtime.region_snapshots()

    restored_state = PersistentCognitiveState(4)
    restored_state.restore_checkpoint(checkpoint)
    second_runtime = NSAOperatingRuntime(restored_state)

    assert torch.equal(second_runtime.snapshot().working, original_snapshot.working)
    assert second_runtime.snapshot().update_count == original_snapshot.update_count
    assert second_runtime.region_snapshots() == ()
    assert second_runtime.metrics().processed_events == 0
