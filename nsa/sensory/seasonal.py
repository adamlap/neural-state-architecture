"""What is normal for a stream at this time of day (or week), and how surprising a reading is, in bits.

The ``PredictiveRegion`` baseline predicts the next value from the last two; it has no idea that a light on at 21:00 is
normal and at 04:00 is not. ``SeasonalBaseline`` keeps, per stream and time bin, decaying statistics shrunk toward the
stream's overall statistics while a bin has little data. Numbers get a mean and spread; anything else (on/off, home/away)
gets category frequencies. Both are scored in bits (-log2 of how likely the reading was) so they can be compared.

Score before you update (``surprise`` then ``observe``), or a reading explains itself. Observe every stream on a regular
clock (say every 15 minutes), not only when it changes: an hour is only "usually off" if it was seen being off. Events
become states the same way ("the door opened in this slot": True or False). Pass on/off states as ``bool`` or text, not
0 and 1: numbers are treated as measurements.

Habits drift by a few minutes, so a state counts as usual if it is usual in a neighbouring bin too (``tolerance``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Hashable


def time_bin(when: datetime, per_day: int = 24, weekly: bool = False) -> int:
    """Index of the time slot ``when`` falls in (pass a local time: habits follow the clock on the wall)."""
    slot = int((when.hour * 60 + when.minute) * per_day // 1440)
    return slot + (when.weekday() * per_day if weekly else 0)


@dataclass
class _Numeric:
    n: float = 0.0
    mean: float = 0.0
    var: float = 0.0

    def add(self, x: float, keep: float) -> None:
        self.n = self.n * keep + 1.0
        delta = x - self.mean
        self.mean += delta / self.n
        self.var = (self.var * (self.n - 1.0) + delta * (x - self.mean)) / self.n


@dataclass
class _Categories:
    n: float = 0.0
    counts: dict = field(default_factory=dict)

    def add(self, x: Hashable, keep: float) -> None:
        self.n = self.n * keep + 1.0
        for key in self.counts:
            self.counts[key] *= keep
        self.counts[x] = self.counts.get(x, 0.0) + 1.0


def _tail_bits(z: float) -> float:
    """Bits for a two-sided normal tail at ``z`` standard deviations (0 at the mean, ~4.3 at 3 sd)."""
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return -math.log2(max(p, 1e-12))


class SeasonalBaseline:
    def __init__(self, *, half_life: float = 2000.0, prior: float = 5.0, floor: float = 0.05, smoothing: float = 0.5,
                 period: int | None = None, tolerance: int = 1) -> None:
        """``half_life``: observations per stream after which old ones count half. ``prior``: how many observations of the
        overall statistics a time bin starts with. ``floor``: smallest spread, relative to the stream's overall spread.
        ``period``: number of bins, so the bins wrap round (23 is next to 0). ``tolerance``: neighbouring bins that also count."""
        if half_life <= 0 or prior < 0 or floor <= 0 or smoothing <= 0:
            raise ValueError("half_life, floor and smoothing must be > 0 and prior >= 0")
        self.keep = 0.5 ** (1.0 / half_life)
        self.prior, self.floor, self.smoothing = prior, floor, smoothing
        self.period, self.tolerance = period, max(0, tolerance)
        self._all: dict[str, _Numeric | _Categories] = {}
        self._bins: dict[tuple[str, int], _Numeric | _Categories] = {}

    @staticmethod
    def _numeric(value) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def observe(self, stream: str, value, bin: int) -> None:
        kind = _Numeric if self._numeric(value) else _Categories
        whole = self._all.get(stream)
        if whole is not None and not isinstance(whole, kind):
            raise TypeError(f"stream {stream!r} mixes numbers and categories")
        for key, store in ((stream, self._all), ((stream, bin), self._bins)):
            stats = store.get(key) or store.setdefault(key, kind())
            stats.add(float(value) if kind is _Numeric else value, self.keep)

    def expected(self, stream: str, bin: int):
        """The usual value (numbers) or the usual state with its probability (categories); None if unknown."""
        whole, here = self._all.get(stream), self._bins.get((stream, bin))
        if whole is None:
            return None
        if isinstance(whole, _Numeric):
            return self._blend(whole, here)[0]
        probs = self._probabilities(whole, here)
        state = max(probs, key=probs.get)
        return state, probs[state]

    def _blend(self, whole: _Numeric, here: _Numeric | None) -> tuple[float, float]:
        n = here.n if here else 0.0
        k = self.prior
        mean = ((here.mean * n if here else 0.0) + whole.mean * k) / (n + k) if n + k else whole.mean
        var = ((here.var * n if here else 0.0) + whole.var * k) / (n + k) if n + k else whole.var
        spread = math.sqrt(max(var, 0.0))
        return mean, max(spread, self.floor * max(math.sqrt(max(whole.var, 0.0)), 1e-9))

    def _probabilities(self, whole: _Categories, here: _Categories | None) -> dict:
        keys = set(whole.counts) | (set(here.counts) if here else set())
        n = here.n if here else 0.0
        out = {}
        for key in keys:
            overall = whole.counts.get(key, 0.0) / whole.n if whole.n else 0.0
            out[key] = ((here.counts.get(key, 0.0) if here else 0.0) + self.prior * overall + self.smoothing) / (n + self.prior + self.smoothing * (len(keys) + 1))
        return out

    def _near(self, stream: str, bin: int):
        """The bin's statistics pooled with its neighbours' (``tolerance``), so a habit a few minutes early is not a surprise.
        An empty neighbour adds nothing, so it cannot make a reading look ordinary."""
        bins = [bin + d for d in range(-self.tolerance, self.tolerance + 1)]
        found = [self._bins.get((stream, b % self.period if self.period else b)) for b in bins]
        found = [f for f in found if f is not None and f.n > 0]
        if not found:
            return None
        if isinstance(found[0], _Numeric):
            n = sum(f.n for f in found)
            mean = sum(f.n * f.mean for f in found) / n
            var = sum(f.n * (f.var + (f.mean - mean) ** 2) for f in found) / n
            return _Numeric(n, mean, var)
        counts: dict = {}
        for f in found:
            for key, c in f.counts.items():
                counts[key] = counts.get(key, 0.0) + c
        return _Categories(sum(f.n for f in found), counts)

    def surprise(self, stream: str, value, bin: int) -> float:
        """Bits: about 1 for an ordinary reading, 4+ for something that rarely happens around this time. 0 for an unknown stream."""
        whole, here = self._all.get(stream), self._near(stream, bin)
        if whole is None or whole.n < 2:
            return 0.0
        if isinstance(whole, _Numeric):
            if not self._numeric(value):
                return 0.0
            mean, spread = self._blend(whole, here)
            return _tail_bits((float(value) - mean) / spread)
        probs = self._probabilities(whole, here)
        n = here.n if here else 0.0
        unseen = self.smoothing / (n + self.prior + self.smoothing * (len(probs) + 1))
        return -math.log2(probs.get(value, unseen))

    def streams(self) -> list[str]:
        return sorted(self._all)

    def state(self) -> dict:
        """Everything learned, as plain JSON-able data (category values are stored as text)."""
        def pack(x):
            if isinstance(x, _Numeric):
                return ["n", x.n, x.mean, x.var]
            return ["c", x.n, [[str(k), v] for k, v in x.counts.items()]]
        return {"version": 1, "all": {k: pack(v) for k, v in self._all.items()},
                "bins": [[k[0], k[1], pack(v)] for k, v in self._bins.items()]}

    def load_state(self, state: dict) -> None:
        """Restore what ``state`` returned (replacing what was learned). Category values come back as text."""
        def unpack(x):
            if x[0] == "n":
                return _Numeric(float(x[1]), float(x[2]), float(x[3]))
            return _Categories(float(x[1]), {k: float(v) for k, v in x[2]})
        if state.get("version") != 1:
            raise ValueError("unknown state version")
        self._all = {k: unpack(v) for k, v in state["all"].items()}
        self._bins = {(k, int(b)): unpack(v) for k, b, v in state["bins"]}
