"""Slower timescales for the sensory log: how busy things have been over 10 s, 1 min and 10 min, and how often notable events recur.

The fast trigger answers "did something just happen?"; this answers "is that unusual for the last while?". It is plain counting over
bounded windows, so the model receives named context instead of having to infer it from raw log lines.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Mapping

BASELINE = {"still scene", "silence", "quiet background sound"}
WINDOWS = (("now", 10.0), ("last minute", 60.0), ("last 10 minutes", 600.0))


class TimescaleContext:
    def __init__(self) -> None:
        self._active: deque[int] = deque(maxlen=4000)        # one entry per second in which anything non-baseline happened
        self._events: deque[tuple[float, str]] = deque(maxlen=2000)
        self._first: float | None = None

    def observe(self, entry: Mapping[str, Any]) -> None:
        t, label = float(entry["t"]), str(entry["label"])
        self._first = t if self._first is None else self._first
        if label in BASELINE:
            return
        sec = int(t)
        if not self._active or self._active[-1] != sec:
            self._active.append(sec)
        if entry.get("discrete") and entry.get("source") != "keyboard":
            self._events.append((t, label))

    def activity(self, now: float) -> dict[str, float]:
        """Fraction of seconds that were active in each window (the window is shortened to the time the session has existed)."""
        out = {}
        for name, w in WINDOWS:
            span = min(w, max(1.0, now - (self._first if self._first is not None else now)))
            out[name] = round(sum(1 for s in self._active if now - w <= s <= now) / span, 2)
        return out

    @staticmethod
    def _word(f: float) -> str:
        return "calm" if f < 0.05 else "light" if f < 0.25 else "busy" if f < 0.6 else "very busy"

    def snapshot(self) -> dict:
        """Return bounded activity windows and event counts in a versioned format."""
        return {
            "schema": "nsa.timescale-context.v1",
            "active": list(self._active),
            "events": [[timestamp, label] for timestamp, label in self._events],
            "first": self._first,
        }

    def restore(self, snapshot: dict) -> None:
        """Validate and restore the bounded timescale history."""
        import math

        if type(snapshot) is not dict or set(snapshot) != {"schema", "active", "events", "first"} or snapshot.get("schema") != "nsa.timescale-context.v1":
            raise ValueError("invalid timescale context snapshot schema")
        active, events, first = snapshot["active"], snapshot["events"], snapshot["first"]
        if type(active) is not list or len(active) > 4000 or any(type(value) is not int for value in active):
            raise ValueError("invalid timescale active-second history")
        if type(events) is not list or len(events) > 2000:
            raise ValueError("invalid timescale event history")
        restored_events = []
        for item in events:
            if type(item) is not list or len(item) != 2:
                raise ValueError("invalid timescale event")
            timestamp, label = item
            if type(timestamp) not in (int, float) or not math.isfinite(timestamp) or type(label) is not str:
                raise ValueError("invalid timescale event")
            restored_events.append((float(timestamp), label))
        if first is not None and (type(first) not in (int, float) or not math.isfinite(first)):
            raise ValueError("invalid timescale first timestamp")
        self._active = deque(active, maxlen=4000)
        self._events = deque(restored_events, maxlen=2000)
        self._first = None if first is None else float(first)

    def summary(self, now: float) -> list[str]:
        if self._first is None:
            return []
        a = self.activity(now)
        parts = [f"{self._word(f)} {name} ({f * 100:.0f}% of seconds active)" for name, f in a.items()]
        trend = a["now"] - a["last minute"]
        lines = ["activity: " + ", ".join(parts) + ("; picking up" if trend > 0.3 else "; dying down" if trend < -0.3 else "")]
        counts: dict[str, list[int]] = {}
        for t, label in self._events:
            if now - t <= 3600.0:
                c = counts.setdefault(label, [0, 0])
                c[1] += 1
                c[0] += 1 if now - t <= 600.0 else 0
        for label, (c10, c60) in sorted(counts.items(), key=lambda kv: -kv[1][1])[:4]:
            lines.append(f"{label}: {c10} in the last 10 minutes, {c60} in the last hour")
        return lines
