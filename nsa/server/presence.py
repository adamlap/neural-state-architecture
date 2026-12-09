"""Debounced presence: turns a flickering object detector ("person left", "person appeared" a second later) into stable appeared/left events and "in view for N minutes".

An "appeared" is confirmed only if no "left" for the same thing follows within ``appear_after`` seconds, and a "left" only if no "appeared" follows within ``leave_after`` and the caller sees no sign it is still there.
"""
from __future__ import annotations

import re
from typing import Callable, Optional

_EVENT = re.compile(r"([a-z]+(?: [a-z]+)?) (appeared|left)")


def parse(label: str) -> Optional[tuple[str, str]]:
    m = _EVENT.fullmatch(label.strip().lower())
    return (m.group(1), m.group(2)) if m and not {"moved", "movement", "the", "in"} & set(m.group(1).split()) else None


class Presence:
    def __init__(self, appear_after: float = 3.0, leave_after: float = 10.0, veto_limit: float = 60.0) -> None:
        self.appear_after, self.leave_after, self.veto_limit = appear_after, leave_after, veto_limit
        self.state: dict[str, bool] = {}                       # confirmed: thing -> in view
        self.since: dict[str, float] = {}                      # confirmed: thing -> when that state started
        self._candidate: dict[str, tuple[str, float]] = {}     # thing -> (appeared|left, first seen)

    def observe(self, label: str, t: float) -> bool:
        """Feed a detector label; True if it was an appear/leave event."""
        ev = parse(label)
        if ev is None:
            return False
        thing, what = ev
        want = what == "appeared"
        if thing in self.state and self.state[thing] == want:
            self._candidate.pop(thing, None)                   # back to the confirmed state: the flicker is over
        else:
            self._candidate[thing] = (what, t)
        return True

    def poll(self, now: float, still_there: Optional[Callable[[str], bool]] = None) -> list[tuple[str, str, float]]:
        """Newly confirmed changes as (thing, 'appeared'|'left', when the change first showed up)."""
        out = []
        for thing, (what, t0) in list(self._candidate.items()):
            if now - t0 >= (self.appear_after if what == "appeared" else self.leave_after):
                if what == "left" and still_there is not None and now - t0 < self.veto_limit and still_there(thing):
                    continue                                   # something is still moving: the detector probably just lost it
                self.state[thing], self.since[thing] = what == "appeared", t0
                del self._candidate[thing]
                out.append((thing, what, t0))
        return out

    def present(self, now: float) -> list[tuple[str, float]]:
        """Things confirmed in view and for how many seconds."""
        return [(k, now - self.since[k]) for k, v in self.state.items() if v]
