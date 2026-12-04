"""Read-only region telemetry tests."""
from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.runtime.operating_runtime import NSAOperatingRuntime
from nsa.sensory.signals import Modality, NeuralSignal


def test_region_snapshots_are_detached_and_partitioned_by_source_and_modality():
    runtime = NSAOperatingRuntime(PersistentCognitiveState(4))
    runtime.step([
        NeuralSignal("cam-a", Modality.VISION, (0.1, 0.2), timestamp=1.0),
        NeuralSignal("mic-a", Modality.AUDIO, (0.3, 0.4, 0.5), timestamp=1.1),
        NeuralSignal("cam-a", Modality.VISION, (0.2, 0.3), timestamp=2.0),
    ], dt=0.1)

    regions = runtime.region_snapshots()
    assert len(regions) == 2
    by_key = {(item.source, item.modality): item for item in regions}
    camera = by_key[("cam-a", "vision")]
    microphone = by_key[("mic-a", "audio")]
    assert camera.dimension == 2
    assert camera.updates == 2
    assert camera.last_timestamp == 2.0
    assert len(camera.field.values) == 2
    assert microphone.dimension == 3
    assert microphone.updates == 1
