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

    def snapshot(self) -> dict:
        """Return a versioned, JSON-safe snapshot of confirmed and tentative presence."""
        return {
            "schema": "nsa.presence.v1",
            "appear_after": self.appear_after,
            "leave_after": self.leave_after,
            "veto_limit": self.veto_limit,
            "state": dict(self.state),
            "since": dict(self.since),
            "candidate": {key: [value[0], value[1]] for key, value in self._candidate.items()},
        }

    def restore(self, snapshot: dict) -> None:
        """Validate a complete snapshot before replacing live presence state."""
        import math

        expected = {"schema", "appear_after", "leave_after", "veto_limit", "state", "since", "candidate"}
        if type(snapshot) is not dict or set(snapshot) != expected or snapshot.get("schema") != "nsa.presence.v1":
            raise ValueError("invalid presence snapshot schema")
        config = [snapshot[name] for name in ("appear_after", "leave_after", "veto_limit")]
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in config):
            raise ValueError("invalid presence snapshot timing configuration")
        state, since, candidate = snapshot["state"], snapshot["since"], snapshot["candidate"]
        if type(state) is not dict or type(since) is not dict or type(candidate) is not dict:
            raise ValueError("invalid presence snapshot maps")
        if set(state) != set(since) or any(type(key) is not str or type(value) is not bool for key, value in state.items()):
            raise ValueError("invalid confirmed presence state")
        restored_since = {}
        for key, value in since.items():
            if type(key) is not str or type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("invalid confirmed presence timestamp")
            restored_since[key] = float(value)
        restored_candidate = {}
        for key, value in candidate.items():
            if type(key) is not str or type(value) is not list or len(value) != 2:
                raise ValueError("invalid tentative presence candidate")
            event, timestamp = value
            if type(event) is not str or event not in {"appeared", "left"} or type(timestamp) not in (int, float) or not math.isfinite(timestamp):
                raise ValueError("invalid tentative presence candidate")
            restored_candidate[key] = (event, float(timestamp))
        self.appear_after, self.leave_after, self.veto_limit = map(float, config)
        self.state, self.since, self._candidate = dict(state), restored_since, restored_candidate

    def present(self, now: float) -> list[tuple[str, float]]:
        """Things confirmed in view and for how many seconds."""
        return [(k, now - self.since[k]) for k, v in self.state.items() if v]
