"""Replay a recorded session log (logs/operating/*.jsonl) through the language layer with a stub model and report what System 1 and the trigger did.

    python experiments/arena/replay.py [logfile] [--no-system1]

Real recordings are the held-out data the synthetic arena cannot provide: this shows how often the model would have been called, what System 1 answered
and what it said, so prototypes and thresholds can be tuned on what your camera actually produced.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import nsa.runtime  # noqa: E402,F401
from nsa.server.assistant import DEFAULT_SETTLE, SensoryAssistant  # noqa: E402


class Stub:
    model = "stub"

    def generate(self, prompt, **kw):
        return "Something is going on that the stub model cannot describe."


def replay(path: Path, system1: bool = True) -> dict:
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    sig = [r for r in rows if r.get("kind") == "signal"]
    now = [sig[0]["t"] if sig else 0.0]
    a = SensoryAssistant(Stub(), clock=lambda: now[0], spawn=lambda fn: fn(), settle_seconds=DEFAULT_SETTLE, system1=system1)
    for r in sig:
        now[0] = r["t"]
        a.record({k: r.get(k) for k in ("t", "source", "label", "detail", "selected", "prediction_error", "novelty", "discrete")} | {"count": 1})
    now[0] += 10
    a.status()
    th = list(a.thoughts)
    s1 = [t for t in th if t.get("system") == 1]
    return {"seconds": round(sig[-1]["t"] - sig[0]["t"]) if sig else 0, "signals": len(sig), "thoughts": len(th), "model_calls": a.model_calls, "system1": len(s1),
            "classes": dict(collections.Counter(t["class"] for t in s1)), "abstentions": a.system1.abstentions if a.system1 else 0, "timeline": [(round(t["t"] - sig[0]["t"]), t.get("class", "model"), t["text"][:80]) for t in th]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default=str(ROOT / "logs/operating/latest.jsonl"))
    ap.add_argument("--no-system1", action="store_true")
    args = ap.parse_args()
    out = replay(Path(args.log), not args.no_system1)
    tl = out.pop("timeline")
    print(json.dumps(out, indent=1))
    for x in tl:
        print(x)
