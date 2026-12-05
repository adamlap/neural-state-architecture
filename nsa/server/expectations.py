"""Expectations: predictions the language model (or user) hands to the sensory side, scored without any model call.

``EXPECT: person left within 30 seconds``  -> met if a matching event arrives in time, violated at the deadline otherwise.
``EXPECT: no person appeared for 2 minutes`` -> violated the moment a matching event arrives, held if the time passes quietly.
Only *violations* wake the language model, so a prediction that comes true costs nothing. NSA-side limits apply to every requester.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from nsa.server.phrases import PHRASE_RE, content_words, matches

MAX_PENDING, MIN_SECONDS, MAX_SECONDS = 3, 3.0, 300.0
_PARSE = re.compile(r"^(no\s+)?(.+?)\s+(?:within|for|in|by)\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m)?\s*$", re.I)


def parse(text: str) -> Optional[tuple[str, bool, float]]:
    m = _PARSE.match(text.strip(" .'\""))
    if not m:
        return None
    seconds = float(m.group(3)) * (60.0 if (m.group(4) or "s").lower().startswith("m") else 1.0)
    return " ".join(m.group(2).lower().split()), bool(m.group(1)), seconds


OPPOSITE = {"appeared": "left", "left": "appeared", "entered": "left", "arrived": "left", "brighter": "darker", "darker": "brighter"}


def _retracts(first: str, later: str) -> bool:
    """True if ``later`` undoes ``first``: the same thing with the opposite verb ("person appeared" then "person left")."""
    a, b = first.lower().split(), later.lower().split()
    return any(OPPOSITE.get(w) in b for w in a) and bool(set(a) & set(b) - set(OPPOSITE) - set(OPPOSITE.values()))


class ExpectationBook:
    """``confirm`` seconds: a matching event settles an expectation only if it is not undone within that time (a flickering detector reports "person left" then
    "person appeared" a moment later; that must neither meet nor violate anything)."""

    def __init__(self, clock: Callable[[], float], confirm: float = 2.0) -> None:
        self._clock = clock
        self.confirm = confirm
        self.items: dict[int, dict[str, Any]] = {}
        self._next = 0

    def add(self, text: str, by: str = "model") -> dict[str, Any]:
        parsed = parse(text)
        if parsed is None:
            return {"accepted": False, "text": text[:80], "reason": "expected 'EXPECT: <event> within <N> seconds' or 'EXPECT: no <event> for <N> seconds'"}
        phrase, negative, seconds = parsed
        now = self._clock()
        if not re.fullmatch(PHRASE_RE, phrase) or len(phrase.split()) > 6 or not content_words(phrase):
            return {"accepted": False, "text": text[:80], "reason": "the event must be 3-60 plain characters, at most 6 words"}
        if not MIN_SECONDS <= seconds <= MAX_SECONDS:
            return {"accepted": False, "text": text[:80], "reason": f"time must be between {MIN_SECONDS:.0f} and {MAX_SECONDS:.0f} seconds"}
        if sum(1 for x in self.items.values() if x["status"] == "pending") >= MAX_PENDING:
            return {"accepted": False, "text": text[:80], "reason": f"already {MAX_PENDING} open expectations"}
        self._next += 1
        x = {"id": self._next, "phrase": phrase, "words": content_words(phrase), "negative": negative, "created": now, "deadline": now + seconds, "by": by, "status": "pending", "resolved": None}
        self.items[x["id"]] = x
        return {"accepted": True, **self.public(x)}

    @staticmethod
    def public(x: dict[str, Any]) -> dict[str, Any]:
        return {k: x[k] for k in ("id", "phrase", "negative", "created", "deadline", "by", "status", "resolved")}

    def on_event(self, label: str, detail: str, now: float) -> list[dict[str, Any]]:
        """Resolve expectations that this event settles. Returns the ones that changed status."""
        retracted = set()
        for x in self.items.values():
            t = x.get("tentative")
            if t is not None and x["status"] == "pending" and _retracts(t[1], label):
                x["tentative"] = None                              # the detector took it back
                retracted.add(x["id"])
        for x in self.items.values():
            if x["status"] == "pending" and x.get("tentative") is None and (x["id"] not in retracted or all(w in label.lower() for w in x["words"])) and now <= x["deadline"] and matches(x["words"], label, detail):
                x["tentative"] = (now, label)
        return self._confirm(now)

    def _confirm(self, now: float) -> list[dict[str, Any]]:
        out = []
        for x in self.items.values():
            t = x.get("tentative")
            if x["status"] == "pending" and t is not None and now - t[0] >= self.confirm:
                x["status"], x["resolved"] = ("violated" if x["negative"] else "met"), t[0]
                out.append(x)
        return out

    def tick(self, now: float) -> list[dict[str, Any]]:
        out = self._confirm(now)
        for x in self.items.values():
            if x["status"] == "pending" and now > x["deadline"]:
                x["status"], x["resolved"] = ("met" if x["negative"] else "violated"), now
                out.append(x)
        for i in [i for i, x in self.items.items() if x["resolved"] is not None and now - x["resolved"] > 600.0]:
            del self.items[i]                                    # keep the book small
        return out

    def listing(self) -> list[dict[str, Any]]:
        return [self.public(x) for x in self.items.values()]
