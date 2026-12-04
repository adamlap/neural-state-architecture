"""Habituation and expectations, measured with a stub model (no language-model runs).

Surprise values are synthetic here (high during a scene, low when calm); the *mechanisms under test* are the percept library and the expectation book.

A. Habituation. A recurring environment with 4 distinct situations plus a 5th that is deliberately confusable with the first. The stub "slow model"
   names a situation from the digest it is shown (argmax of label overlap with each situation's signature), so it has realistic partial-information
   errors. Compare model calls and accuracy for: always call; habituation at several thresholds.
B. Expectations. 40 expectations over 20 minutes (half "X within 30 s", half "no X for 30 s"), half of each kind truly met/held. Compare detection delay
   of a violation against checking every K seconds with the same number of model calls, and measure wrong outcomes when the detector flickers.
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import nsa.runtime  # noqa: E402,F401
from nsa.server.assistant import SensoryAssistant  # noqa: E402

SITUATIONS = {
    "walk": {"movement in the left": .3, "movement in the centre": .4, "movement in the right": .3},
    "door": {"movement in the upper-right": .5, "lights got brighter": .2, "movement in the centre": .3},
    "pet": {"movement in the lower-left": .4, "movement in the lower-middle": .4, "movement in the lower-right": .2},
    "flicker": {"lights got brighter": .5, "lights got darker": .5},
    "walk+door": {"movement in the left": .22, "movement in the centre": .38, "movement in the right": .2, "movement in the upper-right": .2},   # confusable with walk
}
POOL = sorted({lab for d in SITUATIONS.values() for lab in d})


class Oracle:
    """Stub slow model: names the situation whose signature best overlaps the digest in the prompt."""
    model = "oracle"

    def generate(self, prompt, *, state=None, **kw):
        block = prompt.split("Last 30 seconds", 1)[-1].split("Your thought:")[0]
        counts = {lab: int(n) for lab, n in __import__("re").findall(r"([a-z\- ]+?) x(\d+)", block.replace(",", "\n"))}
        counts = {k.strip(): v for k, v in counts.items()}
        best = max(SITUATIONS, key=lambda s: sum(counts.get(l, 0) * w for l, w in SITUATIONS[s].items()) / (sum(w * w for w in SITUATIONS[s].values()) ** .5))
        return f"Scene: {best}"


def run_habituation(seed: int, types: list[str], threshold: float | None, occurrences: int = 60, settle: float = 3.0):
    rng = random.Random(seed)
    now = [1000.0]
    a = SensoryAssistant(Oracle(), clock=lambda: now[0], spawn=lambda fn: fn(), think_min_interval=20.0, habituate=threshold is not None, habituation_threshold=threshold or 0.8, settle_seconds=settle)
    truth, t = [], 1000.0
    for i in range(occurrences):
        kind = rng.choice(types)
        truth.append((t, t + 10, kind))
        dist = SITUATIONS[kind]
        for f in range(50):
            lab = rng.choice(POOL) if rng.random() < .15 else rng.choices(list(dist), weights=list(dist.values()))[0]
            now[0] = t + f * .2
            a.record({"t": now[0], "source": "cam", "label": lab, "detail": "", "selected": True, "prediction_error": .9, "novelty": .8})
        for f in range(200):
            now[0] = t + 10 + f * .2
            a.record({"t": now[0], "source": "cam", "label": "still scene", "detail": "", "selected": True, "prediction_error": .01, "novelty": 0.0})
        t += 50
    def true_kind(ts):
        return next((k for s, e, k in truth if s <= ts <= e + 1), None)
    th = list(a.thoughts)
    correct = [x["text"] == f"Scene: {true_kind(x['t'])}" for x in th]
    fam = [c for x, c in zip(th, correct) if x.get("familiar")]
    half = len(truth) // 2
    calls_by_half = [sum(1 for x in th if not x.get("familiar") and s <= x["t"] <= e + 1) for part in (truth[:half], truth[half:]) for s, e, _ in [(part[0][0], part[-1][1], None)]]
    return {"occurrences": occurrences, "thoughts": len(th), "model_calls": a.model_calls, "familiar": a.familiar_reuses, "percepts": len(a.percepts),
            "accuracy_all": round(sum(correct) / max(1, len(correct)), 3), "accuracy_familiar": round(sum(fam) / len(fam), 3) if fam else None,
            "calls_first_half": calls_by_half[0], "calls_second_half": calls_by_half[1]}


def habituation():
    out = {}
    for name, types in (("4 distinct situations", ["walk", "door", "pet", "flicker"]), ("with a confusable 5th", list(SITUATIONS))):
        out[name] = {}
        for label, thr, settle in (("always call, no settle", None, 0.0), ("always call, settle 3s", None, 3.0), ("habituation 0.8, no settle", .8, 0.0), ("habituation 0.6, settle 3s", .6, 3.0),
                                   ("habituation 0.8, settle 3s", .8, 3.0), ("habituation 0.9, settle 3s", .9, 3.0)):
            runs = [run_habituation(s, types, thr, settle=settle) for s in range(5)]
            agg = {k: round(statistics.mean(r[k] for r in runs if r[k] is not None), 2) for k in runs[0] if runs[0][k] is not None}
            out[name][label] = agg
            print(name, "|", label, "|", agg, flush=True)
    return out


def run_expectations(seed: int, flicker_per_min: float, check_every: float | None = None):
    rng = random.Random(seed)
    now = [1000.0]
    a = SensoryAssistant(Oracle(), clock=lambda: now[0], spawn=lambda fn: fn(), think_min_interval=20.0, habituate=False)
    plan = []                                          # (start, kind, truth_event_time or None)
    for i in range(40):
        start = 1000.0 + 20 + i * 29.5
        kind = "pos" if i % 2 == 0 else "neg"
        happens = rng.random() < .5
        plan.append({"start": start, "kind": kind, "event_at": start + rng.uniform(3, 27) if happens else None, "phrase": "person left" if kind == "pos" else "dog appeared"})
    end = plan[-1]["start"] + 60
    spurious = sorted(1000.0 + rng.uniform(0, end - 1000) for _ in range(int(flicker_per_min * (end - 1000) / 60)))
    timeline = sorted([(p["event_at"], p["phrase"], True) for p in plan if p["event_at"]] + [(t, "person left" if rng.random() < .5 else "dog appeared", False) for t in spurious])
    ids, ti, started, final = {}, 0, set(), {}
    t = 1000.0
    while t < end:
        now[0] = t
        for i, p in enumerate(plan):
            if i not in started and t >= p["start"]:
                started.add(i)
                text = f"{p['phrase']} within 30 seconds" if p["kind"] == "pos" else f"no {p['phrase']} for 30 seconds"
                ids[i] = a.expectations.add(text)["id"]
        while ti < len(timeline) and timeline[ti][0] <= t:
            a.record({"t": t, "source": "objects", "label": timeline[ti][1], "detail": "", "selected": True, "prediction_error": 0.0, "novelty": 0.0})
            ti += 1
        a.record({"t": t, "source": "cam", "label": "still scene", "detail": "", "selected": True, "prediction_error": .01, "novelty": 0.0})
        for x in a.expectations.items.values():           # the book forgets resolved items after 10 minutes, so snapshot them
            final[x["id"]] = dict(x)
        t += .2
    wrong, delays, violated_true = 0, [], 0
    for i, p in enumerate(plan):
        x = final.get(ids[i]) or {}
        truth_violated = (p["kind"] == "pos" and p["event_at"] is None) or (p["kind"] == "neg" and p["event_at"] is not None)
        violated_true += truth_violated
        got_violated = x.get("status") == "violated"
        wrong += got_violated != truth_violated
        if truth_violated and got_violated:
            deadline = x["deadline"] if p["kind"] == "pos" else p["event_at"]
            delays.append(max(0.0, x["resolved"] - deadline))
    n_calls = a.model_calls
    periodic_delay = (end - 1000.0) / max(1, violated_true) / 2          # mean wait for the next check when K = duration / calls
    return {"expectations": len(plan), "truly_violated": violated_true, "model_calls": n_calls, "wrong_outcomes": wrong, "mean_delay_s": round(statistics.mean(delays), 2) if delays else None,
            "periodic_same_budget_mean_delay_s": round(periodic_delay, 1), "every_frame_calls": int((end - 1000) / .2)}


def expectations():
    out = {}
    for fl in (0, 2, 6):
        runs = [run_expectations(s, fl) for s in range(5)]
        agg = {k: round(statistics.mean(r[k] for r in runs if r[k] is not None), 2) for k in runs[0] if runs[0][k] is not None}
        out[f"detector flicker {fl}/min"] = agg
        print("expectations | flicker", fl, "/min |", agg, flush=True)
    return out


if __name__ == "__main__":
    res = {"habituation": habituation(), "expectations": expectations()}
    Path(__file__).parent.joinpath("results", "habituation_and_expectations.json").write_text(json.dumps(res, indent=1))
