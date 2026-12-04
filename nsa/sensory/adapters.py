"""Dependency-free reference encoders for camera frames and PCM audio windows.

These intentionally simple feature encoders establish a stable live-sensor
contract. They are baselines, not substitutes for learned vision/audio models.
"""
from __future__ import annotations

from math import sqrt
from typing import Sequence

from nsa.sensory.signals import Modality, NeuralSignal


class FrameFeatureEncoder:
    """Spatially pool RGB frames and append frame-to-frame change features.

    Input is packed, row-major RGB8 bytes. The fixed grid makes output dimension
    stable across camera resolutions and avoids a mandatory imaging dependency.
    """

    def __init__(self, *, grid: int = 4, source: str = "camera"):
        if grid < 1:
            raise ValueError("grid must be >= 1")
        self.grid = int(grid)
        self.source = source
        self._previous: tuple[float, ...] | None = None
        self._sequence = 0

    @property
    def output_dimension(self) -> int:
        return self.grid * self.grid * 6

    def encode(
        self,
        rgb: bytes | bytearray | memoryview,
        *,
        width: int,
        height: int,
        timestamp: float,
    ) -> NeuralSignal:
        if width < self.grid or height < self.grid:
            raise ValueError("frame dimensions must be at least the pooling grid")
        view = memoryview(rgb).cast("B")
        if len(view) != width * height * 3:
            raise ValueError("RGB buffer length must equal width * height * 3")
        pooled: list[float] = []
        for gy in range(self.grid):
            y0, y1 = gy * height // self.grid, (gy + 1) * height // self.grid
            for gx in range(self.grid):
                x0, x1 = gx * width // self.grid, (gx + 1) * width // self.grid
                sums = [0, 0, 0]
                count = (x1 - x0) * (y1 - y0)
                for y in range(y0, y1):
                    row = y * width * 3
                    for x in range(x0, x1):
                        offset = row + x * 3
                        sums[0] += view[offset]
                        sums[1] += view[offset + 1]
                        sums[2] += view[offset + 2]
                pooled.extend(value / (255.0 * count) for value in sums)
        changes = (
            [0.0] * len(pooled)
            if self._previous is None
            else [abs(a - b) for a, b in zip(pooled, self._previous)]
        )
        self._previous = tuple(pooled)
        self._sequence += 1
        salience = min(1.0, sum(changes) / max(1, len(changes)) * 4.0)
        return NeuralSignal(
            source=self.source,
            modality=Modality.VISION,
            values=tuple(pooled + changes),
            timestamp=float(timestamp),
            confidence=1.0,
            salience=salience,
            sequence=self._sequence,
            metadata={"width": width, "height": height, "encoder": "rgb-grid-v1"},
        )

    def reset(self) -> None:
        self._previous = None
        self._sequence = 0


class AudioFeatureEncoder:
    """Encode mono floating-point PCM into fixed-size temporal acoustic features.

    Each temporal bin emits RMS energy, mean absolute amplitude, peak amplitude
    and zero-crossing rate. This keeps timing/envelope information without
    transcribing audio or requiring a neural speech model.
    """

    def __init__(self, *, bins: int = 16, source: str = "microphone"):
        if bins < 1:
            raise ValueError("bins must be >= 1")
        self.bins = int(bins)
        self.source = source
        self._sequence = 0

    @property
    def output_dimension(self) -> int:
        return self.bins * 4

    def encode(
        self,
        samples: Sequence[float],
        *,
        sample_rate: int,
        timestamp: float,
    ) -> NeuralSignal:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if len(samples) < self.bins:
            raise ValueError("audio window must contain at least one sample per bin")
        values = tuple(float(sample) for sample in samples)
        if any(not (-1.0 <= sample <= 1.0) for sample in values):
            raise ValueError("PCM samples must be normalized to [-1, 1]")
        features: list[float] = []
        energy_total = 0.0
        for index in range(self.bins):
            start = index * len(values) // self.bins
            end = (index + 1) * len(values) // self.bins
            window = values[start:end]
            rms = sqrt(sum(sample * sample for sample in window) / len(window))
            mean_abs = sum(abs(sample) for sample in window) / len(window)
            peak = max(abs(sample) for sample in window)
            crossings = sum(
                1 for left, right in zip(window, window[1:])
                if (left < 0 <= right) or (right < 0 <= left)
            )
            crossing_rate = crossings / max(1, len(window) - 1)
            features.extend((rms, mean_abs, peak, crossing_rate))
            energy_total += rms
        self._sequence += 1
        salience = min(1.0, energy_total / self.bins * 2.0)
        return NeuralSignal(
            source=self.source,
            modality=Modality.AUDIO,
            values=tuple(features),
            timestamp=float(timestamp),
            confidence=1.0,
            salience=salience,
            sequence=self._sequence,
            metadata={
                "sample_rate": int(sample_rate),
                "sample_count": len(values),
                "encoder": "pcm-envelope-v1",
            },
        )

    def reset(self) -> None:
        self._sequence = 0
