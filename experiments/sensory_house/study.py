"""Do seasonal expectations catch unusual events better than NSA's next-value predictor, at the same alert budget?

    python experiments/sensory_house/study.py

Simulated house (house.py), 21 days to learn, 7 days with one injected anomaly each. Each detector scores state changes
(and the temperature every 15 minutes); the threshold is set so that it raises at most ``BUDGET`` alerts on a test day,
and we count which anomalies it then catches. Also: missed expectations, load attribution and situation recall.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

from house import WATTS, simulate

from nsa.sensory.attribution import attribute
from nsa.sensory.dynamics import PredictiveRegion
from nsa.sensory.expectation import EventExpectations
from nsa.sensory.seasonal import SeasonalBaseline, time_bin
from nsa.sensory.situation import SituationSpace

BUDGET = 3
EPOCH = datetime(2026, 1, 5, tzinfo=timezone.utc)   # a Monday


SLOT = 15


def door_slot(h):
    opened = set(m // SLOT for m in h["door"])
    return lambda m: m // SLOT in opened


def readings(h, tick, door):
    out = [(name, bool(series[tick])) for name, series in h["on"].items()]
    return out + [("door", door(tick)), ("sensor.temperature", round(h["temp"][tick], 2))]


def score(h, detector):
    """Every stream is read every 15 minutes (a door as "opened in this slot"). Each reading is scored before the
    detector learns from it. The next-value predictor gets the same readings as numbers."""
    rows, door = [], door_slot(h)
    regions: dict[str, PredictiveRegion] = {}
    errors: dict[str, list[float]] = {}
    base = SeasonalBaseline(period=24)
    for tick in range(0, h["minutes"], SLOT):
        b = time_bin(EPOCH + timedelta(minutes=tick), 24) if detector == "seasonal (hour of day)" else 0
        for stream, value in readings(h, tick, door):
            if detector == "next-value predictor":
                err = regions.setdefault(stream, PredictiveRegion(1)).observe((float(value),)).error
                past = errors.setdefault(stream, [])
                mean = sum(past) / len(past) if past else 0.0
                sd = math.sqrt(sum((e - mean) ** 2 for e in past) / len(past)) if len(past) > 1 else 1.0
                s = (err - mean) / (sd or 1.0)
                past.append(err)
                del past[:-500]
            else:
                s = base.surprise(stream, value, b)
                base.observe(stream, value, b)
            if tick >= h["test_start"]:
                rows.append((tick, stream, s))
    return rows


def episodes(rows, threshold, gap=60):
    """Alerts above ``threshold``, one per stream per stretch: a reading within ``gap`` minutes of the last one continues it."""
    last: dict[str, int] = {}
    out = []
    for m, stream, s in sorted(rows):
        if s < threshold:
            continue
        if m - last.get(stream, -10**9) > gap:
            out.append((m, stream))
        last[stream] = m
    return out


def caught(h, rows):
    days = (h["minutes"] - h["test_start"]) // 1440
    best = math.inf
    for threshold in sorted({round(s, 6) for _, _, s in rows}, reverse=True):
        per_day = [0] * days
        for m, _ in episodes(rows, threshold):
            per_day[min((m - h["test_start"]) // 1440, days - 1)] += 1
        if max(per_day) > BUDGET:
            break
        best = threshold
    found = episodes(rows, best)
    return [a for a in h["anomalies"] if any(st == a[1] and -SLOT <= m - a[0] <= 60 for m, st in found)]


def missed_expectations(h):
    ex = EventExpectations(window=10)
    events = sorted([(m, "door") for m in h["door"]] + [(m, "light.hall:on") for m in range(1, h["minutes"])
                                                         if h["on"]["light.hall"][m] and not h["on"]["light.hall"][m - 1]])
    out = []
    for m, name in events:
        out += ex.observe(name, m)
    out += ex.due(h["minutes"] + 100)
    return [x for x in out if x.at >= h["test_start"]], ex.expectations("door")


def attribution(h):
    slots = range(0, h["minutes"], 15)
    agg = [sum(h["load"][s:s + 15]) / 15 for s in slots]
    inputs = {n: [sum(h["on"][n][s:s + 15]) / 15 for s in slots] for n in WATTS}
    return attribute(agg, inputs, block=96)


def recall(h):
    names = list(WATTS) + ["sensor.temperature", "hour_sin", "hour_cos"]
    rows, times = [], []
    for m in range(0, h["minutes"], 15):
        angle = 2 * math.pi * (m % 1440) / 1440
        rows.append([h["on"][n][m] for n in WATTS] + [h["temp"][m], math.sin(angle), math.cos(angle)])
        times.append(m * 60.0)
    space = SituationSpace(4).fit(names, rows[: h["test_start"] // 15], times[: h["test_start"] // 15])
    near = total = 0
    for i in range(h["test_start"] // 15, len(rows), 7):
        for t, _ in space.similar(rows[i], 3, exclude_near=3 * 3600, at=times[i]):
            gap = abs((t / 60) % 1440 - (times[i] / 60) % 1440)
            near += min(gap, 1440 - gap) <= 60
            total += 1
    return space.explained, near / total


def main():
    seeds = range(10)
    totals: dict[str, dict[str, int]] = {}
    expected_hits = expected_false = 0
    for seed in seeds:
        h = simulate(seed=seed)
        for det in ("next-value predictor", "rare overall", "seasonal (hour of day)"):
            for a in caught(h, score(h, det)):
                totals.setdefault(det, {})[a[2]] = totals.setdefault(det, {}).get(a[2], 0) + 1
        missed, _ = missed_expectations(h)
        injected = {a[0] for a in h["anomalies"] if a[1] == "light.hall"}
        expected_hits += sum(x.at in injected for x in missed)
        expected_false += sum(x.at not in injected for x in missed)
    kinds = ["door opened at night", "kitchen light left on", "boiler at an odd hour", "temperature jump at night", "door opened, hall light did not follow"]
    print(f"anomalies caught at <= {BUDGET} alerts per day, {len(seeds)} simulated houses (counts per kind, out of each kind's total):")
    print(f"  {'':24}" + "".join(f"{k[:22]:>24}" for k in kinds))
    n = {k: sum(1 for seed in seeds for a in simulate(seed=seed)["anomalies"] if a[2] == k) for k in kinds}
    for det, got in totals.items():
        print(f"  {det:24}" + "".join(f"{str(got.get(k, 0)) + '/' + str(n[k]):>24}" for k in kinds))
    print(f"  missed expectations (door -> hall light): caught {expected_hits}/{n[kinds[-1]]}, false ones {expected_false} in {len(seeds)} test weeks")
    h = simulate(seed=0)
    base, parts = attribution(h)
    print(f"\nload attribution, house 0 (true: base 150 W, {WATTS}):\n  base {base:.0f} W")
    for a in parts:
        print(f"  {a.name:14} {a.weight:7.0f} W   range {a.low:6.0f}-{a.high:6.0f}   on {a.active_share:.0%} of the time")
    explained, share = recall(h)
    print(f"\nsituation recall: 4 dimensions keep {explained:.0%} of the variation; recalled moments within an hour of the same time of day: {share:.0%}")


if __name__ == "__main__":
    main()
