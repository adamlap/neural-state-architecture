"""Sound perception on the backend: 32 frequency-band energies and an overall level in, a plain-language label out (no model, no audio stored)."""
from __future__ import annotations

from typing import Sequence


class AudioPerception:
    def __init__(self) -> None:
        self.avg = 0.0

    def analyse(self, bands: Sequence[float], level: float) -> dict[str, str]:
        total = sum(bands) or 1.0
        low = sum(bands[:6]) / total
        detail = f"{level * 100:.0f}% loudness"
        if level - self.avg > 0.15:
            label = "a sudden loud sound"
        elif level < 0.02:
            label, detail = "silence", ""
        elif level > 0.25:
            label = "loud sound"
        elif low > 0.6 and level > 0.05:
            label = "voice-like sound"
        else:
            label = "quiet background sound"
        self.avg = 0.7 * self.avg + 0.3 * level
        return {"label": label, "detail": detail}
