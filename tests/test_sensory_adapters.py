import pytest

from nsa.sensory.adapters import AudioFeatureEncoder, FrameFeatureEncoder
from nsa.sensory.association import TemporalAssociator
from nsa.sensory.signals import Modality, NeuralSignal


def test_frame_encoder_emits_fixed_vector_and_temporal_change():
    encoder = FrameFeatureEncoder(grid=2)
    dark = bytes([0] * (4 * 4 * 3))
    bright = bytes([255] * (4 * 4 * 3))
    first = encoder.encode(dark, width=4, height=4, timestamp=1.0)
    second = encoder.encode(bright, width=4, height=4, timestamp=1.1)
    assert first.modality is Modality.VISION
    assert len(first.values) == encoder.output_dimension == 24
    assert first.salience == 0.0
    assert second.salience > 0.0
    assert second.sequence == 2


def test_frame_encoder_validates_buffer_and_dimensions():
    encoder = FrameFeatureEncoder(grid=2)
    with pytest.raises(ValueError):
        encoder.encode(b"short", width=4, height=4, timestamp=1.0)
    with pytest.raises(ValueError):
        encoder.encode(bytes(12), width=1, height=4, timestamp=1.0)


def test_audio_encoder_emits_temporal_features():
    encoder = AudioFeatureEncoder(bins=4)
    signal = encoder.encode([0.0, 0.5, -0.5, 0.0] * 4, sample_rate=16000, timestamp=2.0)
    assert signal.modality is Modality.AUDIO
    assert len(signal.values) == 16
    assert signal.salience > 0.0
    assert signal.metadata["sample_rate"] == 16000


def test_audio_encoder_rejects_unnormalized_samples():
    with pytest.raises(ValueError):
        AudioFeatureEncoder(bins=2).encode([0.0, 2.0], sample_rate=8000, timestamp=1.0)


def test_temporal_associator_learns_cross_modal_cooccurrence():
    associator = TemporalAssociator(window_seconds=0.5)
    vision = NeuralSignal("camera", Modality.VISION, (1.0, 0.0), timestamp=1.0)
    audio = NeuralSignal("microphone", Modality.AUDIO, (1.0, 0.0), timestamp=1.1)
    assert associator.observe(vision) == ()
    updates = associator.observe(audio)
    assert len(updates) == 1
    assert updates[0].similarity == pytest.approx(1.0)
    assert associator.strength("camera", "microphone") == pytest.approx(0.2)


def test_temporal_associator_ignores_out_of_window_events():
    associator = TemporalAssociator(window_seconds=0.1)
    associator.observe(NeuralSignal("camera", Modality.VISION, (1.0,), timestamp=1.0))
    assert associator.observe(
        NeuralSignal("mic", Modality.AUDIO, (1.0,), timestamp=2.0)
    ) == ()
