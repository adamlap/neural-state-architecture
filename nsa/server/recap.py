"""What happened in the last few minutes, counted, not guessed.

The language model was bad at summarising from a few one-line thoughts (it invented "walking" and "about a minute"), and its rewording of counted facts added nothing
either, so the recap is these facts written as a plain sentence, with no model call.
"""
from __future__ import annotations

from typing import Iterable

def _plural(n: int) -> str:
    return "once" if n == 1 else "twice" if n == 2 else f"{n} times"


def facts_sentence(minutes: float, moving_seconds: float, events: Iterable[tuple[float, str]], present: Iterable[tuple[str, float]]) -> str:
    """``events`` are (time, kind) with kind in {"lights", "appeared:<thing>", "left:<thing>", "waving", "up_and_down", "irregular"}; times within 5 s count as one."""
    counts: dict[str, int] = {}
    last: dict[str, float] = {}
    for t, kind in sorted(events):
        if t - last.get(kind, -1e9) > 5.0:
            counts[kind] = counts.get(kind, 0) + 1
        last[kind] = t
    parts = [f"there was movement for about {int(round(moving_seconds / 5.0) * 5)} seconds" if moving_seconds >= 5 else "there was hardly any movement"]
    if counts.get("lights"):
        parts.append(f"the lighting changed {_plural(counts['lights'])}")
    for kind, n in counts.items():
        if kind.startswith("appeared:"):
            parts.append(f"a {kind[9:]} came into view {_plural(n)}")
        elif kind.startswith("left:"):
            parts.append(f"a {kind[5:]} left {_plural(n)}")
    for kind, name in (("waving", "side-to-side"), ("up_and_down", "up-and-down"), ("irregular", "irregular back-and-forth")):
        if counts.get(kind):
            parts.append(f"there was repeated {name} movement {_plural(counts[kind])}")
    for thing, secs in present:
        if secs >= 60:
            parts.append(f"a {thing} has been in view for {secs / 60:.0f} minutes")
    span = f"{minutes:.0f} minutes" if minutes >= 1.5 else f"{max(10, int(round(minutes * 6)) * 10)} seconds"
    return f"In the last {span}, " + ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + parts[-1] + "."
