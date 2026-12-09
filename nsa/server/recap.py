"""What happened in the last few minutes, counted, not guessed; and a check that a model's rewording adds nothing.

The language model is bad at summarising from a few one-line thoughts (it invented "walking" and "about a minute"). So the facts are counted here, written as a plain
sentence that is true on its own, and the model may only reword it: any new number, any guessing word or more than a few new words and the plain sentence is used instead.
"""
from __future__ import annotations

import re
from typing import Iterable

_GUESS = re.compile(r"\b(likely|probably|perhaps|maybe|possibly|seems?|appears? to|suggest\w*|indicat\w*|because|walk\w*|wav\w*|sleep\w*|work\w*|someone else)\b", re.I)
_STOP = set("a an and the of in on at to for with was were is are it its there then also while during over about some few times once twice minute minutes second seconds "
            "last past has have had been being this that these those as by from into out up down view scene frame camera lights light person people movement moved".split())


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
    span = f"{minutes:.0f} minutes" if minutes >= 1.5 else "minute"
    return f"In the last {span}, " + ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + parts[-1] + "."


def adds_nothing(reworded: str, facts: str, max_new_words: int = 3) -> bool:
    if not reworded or _GUESS.search(reworded) and not _GUESS.search(facts):
        return False
    if set(re.findall(r"\d+", reworded)) - set(re.findall(r"\d+", facts)):
        return False
    known = {w.rstrip("s") for w in re.findall(r"[a-z]+", facts.lower())} | {w.rstrip("s") for w in _STOP}
    return len({w.rstrip("s") for w in re.findall(r"[a-z]+", reworded.lower())} - known) <= max_new_words
