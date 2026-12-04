"""Optional live camera and microphone capture loops.

Device libraries are imported lazily so the core runtime stays dependency-free.
Both capture paths emit the same typed NeuralSignal contract consumed by
NSAOperatingRuntime.publish. Feature encoders remain explicit low-level
baselines; these loops do not perform semantic recognition or transcription.
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass
from time import monotonic
from typing import Callable

from nsa.sensory.adapters import AudioFeatureEncoder, FrameFeatureEncoder
from nsa.sensory.signals import NeuralSignal


SignalSink = Callable[[NeuralSignal], object]


async def _emit(sink: SignalSink, signal: NeuralSignal) -> None:
    result = sink(signal)
    if inspect.isawaitable(result):
        await result


@dataclass(frozen=True, slots=True)
class CaptureStats:
    frames_or_windows: int
    started_at: float
    stopped_at: float


class CameraCapture:
    """Capture RGB frames from OpenCV and publish pooled feature signals."""

    def __init__(
        self,
        *,
        device: int = 0,
        fps: float = 2.0,
        width: int = 320,
        height: int = 240,
        encoder: FrameFeatureEncoder | None = None,
    ) -> None:
        if fps <= 0 or width < 4 or height < 4:
            raise ValueError("fps must be positive and frame dimensions >= 4")
        self.device = int(device)
        self.fps = float(fps)
        self.width = int(width)
        self.height = int(height)
        self.encoder = encoder or FrameFeatureEncoder()
        self._stop = asyncio.Event()
        self.frames_captured = 0

    def stop(self) -> None:
        self._stop.set()

    async def run(self, sink: SignalSink) -> CaptureStats:
        """Run until stop() is called; releases the camera on all exit paths."""
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Camera capture requires the 'capture' extra (OpenCV)") from exc

        camera = await asyncio.to_thread(cv2.VideoCapture, self.device)
        if not camera.isOpened():
            camera.release()
            raise RuntimeError(f"Unable to open camera device {self.device}")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        started = monotonic()
        try:
            while not self._stop.is_set():
                ok, frame = await asyncio.to_thread(camera.read)
                if not ok:
                    await asyncio.sleep(min(0.25, 1.0 / self.fps))
                    continue
                rgb = await asyncio.to_thread(cv2.cvtColor, frame, cv2.COLOR_BGR2RGB)
                height, width = rgb.shape[:2]
                signal = self.encoder.encode(
                    rgb.tobytes(), width=width, height=height, timestamp=monotonic()
                )
                await _emit(sink, signal)
                self.frames_captured += 1
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=1.0 / self.fps)
                except asyncio.TimeoutError:
                    pass
        finally:
            await asyncio.to_thread(camera.release)
        return CaptureStats(self.frames_captured, started, monotonic())


class MicrophoneCapture:
    """Capture mono PCM windows with sounddevice and publish acoustic features."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        sample_rate: int = 16_000,
        window_seconds: float = 0.25,
        encoder: AudioFeatureEncoder | None = None,
    ) -> None:
        if sample_rate < 1 or window_seconds <= 0:
            raise ValueError("sample_rate and window_seconds must be positive")
        self.device = device
        self.sample_rate = int(sample_rate)
        self.window_seconds = float(window_seconds)
        self.encoder = encoder or AudioFeatureEncoder()
        self._stop = asyncio.Event()
        self.windows_captured = 0

    def stop(self) -> None:
        self._stop.set()

    async def run(self, sink: SignalSink) -> CaptureStats:
        """Capture fixed PCM windows until stop() is called."""
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "Microphone capture requires the 'capture' extra (sounddevice)"
            ) from exc

        started = monotonic()
        frame_count = max(self.encoder.bins, round(self.sample_rate * self.window_seconds))

        def record_window():
            audio = sd.rec(
                frame_count,
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                device=self.device,
            )
            sd.wait()
            return audio.reshape(-1).tolist()

        while not self._stop.is_set():
            samples = await asyncio.to_thread(record_window)
            signal = self.encoder.encode(
                samples, sample_rate=self.sample_rate, timestamp=monotonic()
            )
            await _emit(sink, signal)
            self.windows_captured += 1
        return CaptureStats(self.windows_captured, started, monotonic())


__all__ = ["CaptureStats", "CameraCapture", "MicrophoneCapture"]
