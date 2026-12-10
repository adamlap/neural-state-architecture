"""A simulated house, minute by minute: habits with jitter, a door that switches the hall light on, a boiler, a total
load. Nothing here comes from a real home. ``simulate`` returns the readings and, separately, the anomalies it injected."""
from __future__ import annotations

import math
import random

WATTS = {"light.kitchen": 40.0, "light.bedroom": 15.0, "light.hall": 10.0, "switch.boiler": 2000.0, "media.tv": 90.0}


def simulate(days: int = 28, test_days: int = 7, seed: int = 0):
    rng = random.Random(seed)
    minutes = days * 1440
    on = {name: [0] * minutes for name in WATTS}
    door = []                                  # minutes the front door opened
    temp = [0.0] * minutes
    anomalies = []                             # (minute, stream, kind)

    def span(name, start, end):
        for m in range(max(0, start), min(minutes, end)):
            on[name][m] = 1

    for d in range(days):
        base = d * 1440
        weekend = d % 7 in (5, 6)
        span("light.kitchen", base + 19 * 60 + rng.randint(-30, 30), base + 22 * 60 + rng.randint(-30, 45))
        span("light.bedroom", base + 22 * 60 + 30 + rng.randint(-20, 20), base + 23 * 60 + 15 + rng.randint(-20, 20))
        span("switch.boiler", base + 7 * 60 + rng.randint(-10, 10), base + 7 * 60 + 50 + rng.randint(-10, 10))
        span("switch.boiler", base + 18 * 60 + rng.randint(-15, 15), base + 18 * 60 + 45 + rng.randint(-10, 10))
        span("media.tv", base + 20 * 60 + rng.randint(-30, 30), base + 22 * 60 + rng.randint(-30, 30))
        for hour in ((10, 19) if weekend else (8, 18)):
            door.append(base + hour * 60 + 30 + rng.randint(-25, 25))
        for m in range(base, base + 1440):
            temp[m] = 20 + 3 * math.sin(2 * math.pi * ((m - base) / 1440 - 0.375)) + rng.gauss(0, 0.3)
    door.sort()
    test0 = (days - test_days) * 1440
    for d in range(days - test_days, days):        # one anomaly per test day, a different kind each time
        base, kind = d * 1440, (d - (days - test_days)) % 5
        if kind == 0:
            m = base + 3 * 60 + rng.randint(0, 60); door.append(m); anomalies.append((m, "door", "door opened at night"))
        elif kind == 1:
            span("light.kitchen", base + 23 * 60 + 30, base + 1440 + 5 * 60); anomalies.append((base + 23 * 60 + 30, "light.kitchen", "kitchen light left on"))
        elif kind == 2:
            span("switch.boiler", base + 14 * 60, base + 15 * 60); anomalies.append((base + 14 * 60, "switch.boiler", "boiler at an odd hour"))
        elif kind == 3:
            m = base + 2 * 60
            for k in range(m, m + 90):
                temp[k] += 6
            anomalies.append((m, "sensor.temperature", "temperature jump at night"))
        else:
            m = base + 12 * 60 + 30; door.append(m); anomalies.append((m, "light.hall", "door opened, hall light did not follow"))
    door.sort()
    for m in door:                                  # the hall light follows the door, except the injected miss
        if any(a[0] == m and a[2].startswith("door opened, hall") for a in anomalies):
            continue
        if rng.random() < 0.95:
            span("light.hall", m + rng.randint(0, 2), m + 5 + rng.randint(0, 5))
    load = [150 + sum(WATTS[n] * on[n][m] for n in WATTS) + rng.gauss(0, 25) for m in range(minutes)]
    return {"on": on, "door": door, "temp": temp, "load": load, "anomalies": anomalies, "test_start": test0, "minutes": minutes}
