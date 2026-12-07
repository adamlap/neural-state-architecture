"""Arena: score the whole sensing-to-thought pipeline on synthetic scenarios, keep a history, flag regressions.

    python experiments/arena/arena.py [--model qwen2.5:3b] [--note "what I changed"]

1. Perception: the dashboard's real JavaScript (analyseFrame) runs on synthetic video (waving, walking, lights, noise, drift, ...) under node; each scenario has
   pass/fail criteria on the labels it produces.
2. Pipeline: the same frames go through the real operating runtime (real prediction error) into the language layer with a stub model; criteria on when it
   wakes the model (calm scenes: never; events: soon) and on habituation.
3. Language (only with --model): the real local model writes thoughts for the event scenarios; a keyword judge checks they say something that matches what happened
   and that they are not template echoes.

Results are appended to experiments/arena/history.jsonl with the git revision; the script prints the change against the best previous run.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import logging  # noqa: E402

import httpx  # noqa: E402

import nsa.runtime  # noqa: E402,F401
from nsa.runtime.cce_persistent_state import PersistentCognitiveState  # noqa: E402
from nsa.runtime.operating_runtime import NSAOperatingRuntime  # noqa: E402
from nsa.server.assistant import DEFAULT_SETTLE, SensoryAssistant  # noqa: E402
from nsa.server.operating_api import _DASHBOARD, create_app  # noqa: E402

logging.getLogger("httpx").setLevel(logging.WARNING)
MOVE = re.compile(r"^(movement|repeated|scene changed|lights)")


def run_perception() -> dict[str, dict[str, list[dict]]]:
    """Synthetic video from node, perception on the backend (nsa.sensory.vision), the same code the server's /frames endpoint runs."""
    import os
    import tempfile

    import numpy as np

    from nsa.sensory.vision import VisionPerception, event_meta, thumbnail

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "frames.bin")
        res = subprocess.run(["node", str(HERE / "perception_runner.js"), path], capture_output=True, text=True, timeout=120)
        if res.returncode:
            raise SystemExit(res.stderr)
        index, raw = json.loads(res.stdout), np.fromfile(path, dtype=np.uint8)
    out, pos = {}, 0
    for seed, scenarios in index.items():
        out[seed] = {}
        for name, n in scenarios.items():
            vp, rows = VisionPerception(), []
            for _ in range(n):
                g = raw[pos:pos + 4800].astype(np.float32).reshape(60, 80) / 255.0
                pos += 4800
                r = vp.analyse(g)
                rows.append({"label": r["label"], "detail": r["detail"], "motion": round(r["motion"], 4), "fg": r["fg"], "v": r["v"], "discrete": event_meta(r)["discrete"], "thumb": thumbnail(g)})
            out[seed][name] = rows
    return out


def frac(frames, pred, lo=0, hi=None):
    sel = frames[lo:hi]
    return sum(1 for f in sel if pred(f)) / max(1, len(sel))


def perception_criteria(res):
    """Criteria for ONE seed's results; run_all aggregates over seeds."""
    L = lambda f: f["label"]
    c = []
    def add(name, ok, detail=""):
        c.append({"name": name, "ok": bool(ok), "detail": detail})
    for name, label in (("still", "still"), ("camera_noise", "camera noise"), ("slow_light_drift", "slow light drift"), ("flicker_light", "brightness flicker")):
        v = frac(res[name], lambda f: L(f) == "still scene")
        add(f"{label}: no false alarm", v >= 0.95, f"{v:.2f}")
    for name, word in (("lights_on", "brighter"), ("lights_off", "darker")):
        lo = [i for i, f in enumerate(res[name]) if f["label"].startswith(f"lights got {word}")]
        add(f"{name}: reported once, promptly", len(lo) in (1, 2) and lo and 25 <= lo[0] <= 27, f"frames {lo}")
        after = frac(res[name], lambda f: L(f) == "still scene", 30)
        add(f"{name}: settles back to still", after >= 0.9, f"{after:.2f}")
    wv = frac(res["waving"], lambda f: L(f) == "repeated side-to-side movement", 12)
    add("waving: recognised as repeated side-to-side", wv >= 0.6, f"{wv:.2f}")
    bn = frac(res["bouncing"], lambda f: f["label"] == "repeated up-and-down movement", 12)
    add("bouncing: recognised as repeated up-and-down", bn >= 0.5, f"{bn:.2f}")
    cw = frac(res["circling"], lambda f: f["label"] == "repeated side-to-side movement", 12)
    add("circling: not mistaken for waving", cw <= 0.2, f"{cw:.2f}")
    bl = frac(res["body_close"], lambda f: f["label"].startswith("lights"))
    add("body close to the camera: not reported as lights", bl == 0, f"{bl:.2f}")
    for name, word, lo, hi in (("walking_right", "right", 5, 46), ("walking_left", "left", 5, 46), ("walking_slow", "right", 5, 50)):
        wk = [f for f in res[name][lo:hi] if MOVE.match(L(f))]
        right = frac(wk, lambda f: f"moving {word}" in f["detail"])
        add(f"{name}: movement seen with the right direction", len(wk) >= 0.6 * (hi - lo) and right >= 0.6, f"{len(wk)} motion frames, {right:.2f} moving {word}")
        ww = frac(res[name], lambda f: L(f) == "repeated side-to-side movement", lo, hi)
        add(f"{name}: not mistaken for waving", ww <= 0.1, f"{ww:.2f}")
    es = frac(res["enter_and_stay"], lambda f: bool(MOVE.match(L(f))), 10, 22)
    add("enter and stay: entry noticed", es >= 0.6, f"{es:.2f}")
    esa = frac(res["enter_and_stay"], lambda f: L(f) == "still scene", 28)
    add("enter and stay: settled person is still", esa >= 0.9, f"{esa:.2f}")
    so = frac(res["small_object"], lambda f: bool(MOVE.match(L(f))), 6, 36)
    add("small fast object: noticed", so >= 0.6, f"{so:.2f}")
    return c


def aggregate(per_seed):
    seeds = list(per_seed)
    by = {}
    for sd in seeds:
        for x in perception_criteria(per_seed[sd]):
            e = by.setdefault(x["name"], {"name": x["name"], "passes": 0, "fails": []})
            e["passes"] += x["ok"]
            if not x["ok"]:
                e["fails"].append(f"seed {sd}: {x['detail']}")
    return [{"name": e["name"], "frac": e["passes"] / len(seeds), "ok": e["passes"] / len(seeds) >= 0.8, "detail": f"{e['passes']}/{len(seeds)} seeds" + ("; " + "; ".join(e["fails"][:2]) if e["fails"] else "")} for e in by.values()]


class Oracle:
    model = "oracle"

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, *, state=None, **kw):
        self.prompts.append(prompt)
        return "Something is going on in front of the camera that looks like " + str(len(self.prompts)) * 0 + "movement near the middle of the view."


async def run_pipeline(frames_by_scenario, scenarios, model=None, runs=2):
    """Feed scenarios (concatenated with 30 s of calm between repeats) through the real runtime; return per-scenario thought info."""
    out = {}
    for name in scenarios:
        now = [1000.0]
        backend = model or Oracle()
        a = SensoryAssistant(backend, clock=lambda: now[0], spawn=lambda fn: fn(), think_min_interval=20.0, settle_seconds=DEFAULT_SETTLE, system1=True)
        a._vocab.update({"movement", "moved", "lights", "left", "right"})
        if model is not None:
            class Printer:
                def write(self, kind, **kw):
                    if kind in ("thought_rejected", "regenerated"):
                        print(f"   [{name}] {kind}: {kw}")
            a.debug = Printer()

        class Clocked(type(a)):
            def record(self, entry):
                now[0] = max(now[0], entry["t"])
                super().record(entry)

        a.__class__ = Clocked
        app = create_app(NSAOperatingRuntime(PersistentCognitiveState(192), max_wait=0.002), assistant=a)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            await c.post("/runtime/start")
            t, seq, starts = 1000.0, 0, []
            for rep in range(runs):
                starts.append(t)
                for fr in frames_by_scenario[name]:
                    await c.post("/signals", json={"source": "webcam", "modality": "vision", "values": fr["thumb"], "timestamp": t, "salience": min(1.0, 0.15 + fr["motion"] * 8),
                                                   "sequence": seq, "metadata": {"label": fr["label"], "detail": fr["detail"], "amount": fr["motion"], "discrete": fr["discrete"]}})
                    seq += 1
                    t += 0.2
                    if seq % 4 == 0:
                        while seq - (await c.get("/metrics")).json()["processed_events"] > 4:
                            await asyncio.sleep(0.002)
                if rep < runs - 1:
                    for _ in range(150):                                   # 30 s of calm between repeats
                        await c.post("/signals", json={"source": "webcam", "modality": "vision", "values": frames_by_scenario["still"][0]["thumb"], "timestamp": t, "salience": 0.15,
                                                       "sequence": seq, "metadata": {"label": "still scene", "detail": "", "amount": 0.0}})
                        seq += 1
                        t += 0.2
                        if seq % 4 == 0:
                            while seq - (await c.get("/metrics")).json()["processed_events"] > 4:
                                await asyncio.sleep(0.002)
            for _ in range(300):
                if (await c.get("/metrics")).json()["processed_events"] >= seq:
                    break
                await asyncio.sleep(0.02)
            a.record({"t": t + 5, "source": "webcam", "label": "still scene", "detail": "", "selected": True, "prediction_error": 0.0, "novelty": 0.0})
            await c.post("/runtime/stop")
        out[name] = {"starts": starts, "thoughts": [dict(x) for x in a.thoughts], "model_calls": a.model_calls, "familiar": a.familiar_reuses, "assistant": a}
    return out


def pipeline_criteria(res):
    c = []
    def add(name, ok, detail=""):
        c.append({"name": name, "ok": bool(ok), "detail": detail})
    for calm in ("still", "camera_noise", "slow_light_drift", "flicker_light"):
        add(f"{calm}: the model is never woken", res[calm]["model_calls"] == 0, f"{res[calm]['model_calls']} calls")
    for ev in ("waving", "walking_right", "walking_left", "lights_on", "lights_off", "small_object", "enter_and_stay", "bouncing", "circling"):
        r = res[ev]
        onset = ONSET[ev]
        first = [t["t"] - r["starts"][0] - onset for t in r["thoughts"] if t["t"] < r["starts"][0] + 30]
        add(f"{ev}: wakes the model within 10 s of the event", bool(first) and first[0] <= 10.0, f"first thought {first[0]:.1f}s after the event" if first else "none")
    w = res["waving"]
    add("waving repeated: second time recognised, not re-asked", w["model_calls"] == 0 or (w["model_calls"] <= 1 and w["familiar"] >= 1), f"{w['model_calls']} calls, {w['familiar']} recognised")
    for ev, pat in S1_TEXT.items():
        r = res[ev]
        s1 = [t for t in r["thoughts"] if t.get("system") == 1]
        ok = r["model_calls"] == 0 and len(s1) >= 2 and all(re.search(pat, t["text"], re.I) for t in s1)
        lat = [t["t"] - r["starts"][0] - ONSET[ev] for t in r["thoughts"]][:1]
        add(f"system 1 handles {ev} without the model", ok, f"{r['model_calls']} model calls, {len(s1)} instant thoughts, first {lat[0]:.1f}s after event" if lat else "no thought")
        add(f"system 1 {ev}: answers within 6 s of the event", bool(lat) and lat[0] <= 6.0, f"{lat[0]:.1f}s" if lat else "none")
    c_ = res["circling"]
    add("circling (novel): escalates to the model, not mislabelled", c_["model_calls"] >= 1 and not any(t.get("system") == 1 and re.search(r"hand waves|moved to the|up and down", t["text"]) for t in c_["thoughts"]), f"{c_['model_calls']} calls; " + "; ".join(f"s{t.get('system', 2)}:{t['text'][:40]}" for t in c_["thoughts"][:2]))
    return c


S1_TEXT = {"waving": r"side to side|waves", "walking_right": r"to the right", "walking_left": r"to the left", "lights_on": r"brighter", "lights_off": r"darker", "bouncing": r"up and down"}
ONSET = {"bouncing": 1.0, "circling": 1.0, "waving": 1.0, "walking_right": 1.0, "walking_left": 1.0, "lights_on": 5.0, "lights_off": 5.0, "small_object": 1.0, "enter_and_stay": 2.0}   # seconds into each scenario when the event starts
KEYWORDS = {"waving": r"wav|hand|arm|back and forth|side[- ]to[- ]side|swing|oscillat|shak", "walking_right": r"rightward|left to right|to the right|toward(s)? the (right|centre|center)|from the (middle-|upper-|lower-)?left|heading right|moved right|moving right|across", "lights_on": r"light|bright|lamp|illumin"}
HALLUCINATION = re.compile(r"\b(group|several|crowd|multiple|two people|three|many|animal|dog|cat|pet|bird|car|vehicle)\b", re.I)
WRONG_DIRECTION = {"walking_right": re.compile(r"from the right|toward the left|to the left|leftward", re.I)}
ECHO = re.compile(r"what changed|what it means|whether (this|it) needs|last 30 seconds|sensors reported|log of the last", re.I)


def language_criteria(res):
    c = []
    for name, pat in KEYWORDS.items():
        th = res[name]["thoughts"]
        text = " ".join(t["text"] for t in th if not t.get("familiar"))
        add_ok = bool(th) and bool(re.search(pat, text, re.I)) and not ECHO.search(text) and not HALLUCINATION.search(text) and not (name in WRONG_DIRECTION and WRONG_DIRECTION[name].search(text))
        c.append({"name": f"language {name}: thought matches what happened", "ok": add_ok, "detail": (th[0]["text"][:110] if th else f"no thought (rejected={res[name]['assistant'].rejected}, error={res[name]['assistant'].thinking_error[:60]!r})")})
    return c


def git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except Exception:
        return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="also judge real thoughts from this local Ollama model")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    t0 = time.time()
    per_seed = run_perception()
    crit = aggregate(per_seed)
    per = per_seed[next(iter(per_seed))]
    names = list(per)
    pipe = asyncio.run(run_pipeline(per, names))
    crit += pipeline_criteria(pipe)
    if args.model:
        from nsa.server.assistant import LazyOllamaBackend
        real = asyncio.run(run_pipeline(per, ["waving", "walking_right", "lights_on"], model=LazyOllamaBackend(args.model)))
        crit += language_criteria(real)
    for x in crit:
        x.setdefault("frac", 1.0 if x["ok"] else 0.0)
    score = sum(x["frac"] for x in crit) / len(crit)
    for x in crit:
        print(("PASS " if x["ok"] else "FAIL ") + x["name"].ljust(62) + x["detail"][:150])
    hist = HERE / "history.jsonl"
    prev = [json.loads(ln) for ln in hist.read_text().splitlines()] if hist.exists() else []
    comparable = [p for p in prev if bool(p.get("model")) == bool(args.model)]
    best = max(comparable, key=lambda p: p["score"], default=None)
    print(f"\nscore {score:.3f} ({sum(x['ok'] for x in crit)}/{len(crit)} criteria pass)  [{time.time() - t0:.0f}s]")
    if best is not None:
        cur = {x["name"]: x["frac"] for x in crit}
        reg = sorted(n for n, v in cur.items() if v < best["results"].get(n, 0) - 0.01)
        print(f"best previous {best['score']:.3f} (rev {best['rev']}); " + (f"REGRESSIONS: {reg}" if reg else "no regressions against the best run"))
    hist.parent.mkdir(exist_ok=True)
    with hist.open("a") as fh:
        fh.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "rev": git_rev(), "note": args.note, "model": args.model, "score": round(score, 4), "results": {x["name"]: round(x["frac"], 2) for x in crit}}) + "\n")


if __name__ == "__main__":
    main()
