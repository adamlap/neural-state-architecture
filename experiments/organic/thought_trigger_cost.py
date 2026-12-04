"""How many model calls does the surprise trigger need, compared with calling the model per frame or on a timer?

Synthetic 10-minute scene at 5 frames/s: long calm stretches, 6 bursts of movement (4 s) and 3 single sudden events (an object appears).
The signals go through the real operating runtime (prediction error and novelty come from the core); the language model is a stub that only
counts calls, so this measures *when the model would be woken*, not answer quality. A call "catches" an event if it starts within 6 s of its onset.
Periodic baselines get exactly the NSA call budget, with random phase (mean over 30 phases).
"""
from __future__ import annotations

import asyncio
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import logging  # noqa: E402

import httpx  # noqa: E402

logging.getLogger("httpx").setLevel(logging.WARNING)

from nsa.runtime.cce_persistent_state import PersistentCognitiveState  # noqa: E402
from nsa.runtime.operating_runtime import NSAOperatingRuntime  # noqa: E402
from nsa.server.assistant import SensoryAssistant  # noqa: E402
from nsa.server.operating_api import create_app  # noqa: E402

HZ, DURATION, CATCH, SECONDS_PER_CALL = 5, 600, 6.0, 5.0     # SECONDS_PER_CALL: measured 3.8-7.5 s for qwen2.5:3b on this CPU


def build_scene(seed: int):
    rng = random.Random(seed)
    starts = sorted(rng.sample(range(20, DURATION - 20, 25), 9))          # 9 onsets, >= 25 s apart
    kinds = ["burst"] * 6 + ["sudden"] * 3
    rng.shuffle(kinds)
    onsets = dict(zip(starts, kinds))
    frames = []
    for i in range(DURATION * HZ):
        t = i / HZ
        kind = next((k for s, k in onsets.items() if (s <= t < s + 4 and k == "burst") or (s <= t < s + 0.2 and k == "sudden")), None)
        if kind == "burst":
            label, vec, sal, disc = rng.choice(["movement in the centre", "movement in the upper-left", "movement across the whole frame", "movement in the lower-right"]), [rng.random() for _ in range(16)], 0.9, False
        elif kind == "sudden":
            label, vec, sal, disc = "person appeared", [1.0, -1.0] * 8, 0.85, True
        else:
            label, vec, sal, disc = "still scene", [0.5 + rng.uniform(-0.01, 0.01) for _ in range(16)], 0.15, False
        frames.append((t, label, vec, sal, disc))
    return frames, sorted(onsets), onsets


class Stub:
    model = "stub"

    def generate(self, prompt, *, state=None, **kw):
        return "noted"


class Sim(SensoryAssistant):
    def __init__(self):
        self.now = 1e6
        self.call_times: list[float] = []
        super().__init__(Stub(), clock=lambda: self.now, spawn=lambda fn: fn(), think_min_interval=20.0)

    def record(self, entry):
        self.now = entry["t"]
        super().record(entry)

    def think(self, reason):
        self.call_times.append(self.now - 1e6)
        return super().think(reason)


async def run_nsa(frames):
    sim = Sim()
    app = create_app(NSAOperatingRuntime(PersistentCognitiveState(16), max_wait=0.002), assistant=sim)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        await c.post("/runtime/start")
        async def processed():
            return (await c.get("/metrics")).json()["processed_events"]

        for n, (t, label, vec, sal, disc) in enumerate(frames):
            await c.post("/signals", json={"source": "webcam", "modality": "vision", "values": vec, "timestamp": 1e6 + t, "salience": sal, "sequence": n,
                                           "metadata": {"label": label, "discrete": disc}})
            if n % 4 == 3:                                   # pace the replay: the real runtime drops signals when its queue overflows
                while n + 1 - await processed() > 4:
                    await asyncio.sleep(0.002)
        for _ in range(400):
            if await processed() >= len(frames):
                break
            await asyncio.sleep(0.02)
        dropped = (await c.get("/metrics")).json()["dropped_events"]
        assert dropped == 0, f"replay dropped {dropped} signals"
        await c.post("/runtime/stop")
    return sim.call_times


def score(calls, onsets, calm_guard=10.0):
    caught = sum(any(o <= c <= o + CATCH for c in calls) for o in onsets)
    calm = sum(not any(o <= c <= o + calm_guard for o in onsets) for c in calls)
    return caught, calm


def main():
    rows = []
    for seed in range(5):
        frames, onsets, kinds = build_scene(seed)
        nsa = asyncio.run(run_nsa(frames))
        k = max(1, len(nsa))
        every = [t for t, *_ in frames]
        pc, pcalm = [], []
        for ph in range(30):
            rng = random.Random(1000 + ph)
            off = rng.uniform(0, DURATION / k)
            calls = [off + j * DURATION / k for j in range(k)]
            c, cm = score(calls, onsets)
            pc.append(c); pcalm.append(cm)
        nc, ncalm = score(nsa, onsets)
        by_kind = {k: [score(nsa, [o for o in onsets if kinds[o] == k])[0], sum(1 for o in onsets if kinds[o] == k)] for k in ("burst", "sudden")}
        ec, ecalm = score(every, onsets)
        rows.append({"seed": seed, "events": len(onsets), "nsa_calls": len(nsa), "nsa_caught": nc, "nsa_caught_by_kind[caught,total]": by_kind, "nsa_calm_calls": ncalm,
                     "periodic_same_budget_caught_mean": round(statistics.mean(pc), 2), "periodic_calm_calls_mean": round(statistics.mean(pcalm), 1),
                     "every_frame_calls": len(every), "every_frame_caught": ec})
        print(rows[-1], flush=True)
    tot = lambda k: sum(r[k] for r in rows)
    summary = {"seeds": len(rows), "events": tot("events"), "nsa_calls": tot("nsa_calls"), "nsa_caught": tot("nsa_caught"), "nsa_calm_calls": tot("nsa_calm_calls"),
               "periodic_caught_mean": round(sum(r["periodic_same_budget_caught_mean"] for r in rows), 1), "every_frame_calls": tot("every_frame_calls"),
               "estimated_model_minutes": {"nsa": round(tot("nsa_calls") * SECONDS_PER_CALL / 60 / len(rows), 1), "every_frame": round(tot("every_frame_calls") * SECONDS_PER_CALL / 60 / len(rows), 1)},
               "note": "per 10-minute scene; model seconds are an estimate (5 s/call), the stub model was not timed"}
    print(json.dumps(summary, indent=1))
    Path(__file__).parent.joinpath("results", "thought_trigger_cost.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
