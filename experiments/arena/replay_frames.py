"""Replay recorded camera frames (logs/operating/session-*.frames, written by the server) through backend perception, the real runtime and the language layer.

    python experiments/arena/replay_frames.py [file.frames]

This is the held-out test for perception: real frames from your own camera, scored by what it would have said and how often it would have woken the model.
"""
from __future__ import annotations

import asyncio
import collections
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import arena  # noqa: E402

from nsa.sensory.vision import VisionPerception, event_meta, thumbnail  # noqa: E402


def load(path: Path):
    raw = path.read_bytes()
    rec = 8 + 4800
    return [(struct.unpack("<d", raw[i:i + 8])[0], np.frombuffer(raw[i + 8:i + rec], dtype=np.uint8)) for i in range(0, len(raw) - rec + 1, rec)]


def main() -> None:
    files = sorted(Path("logs/operating").glob("*.frames"))
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else (files[-1] if files else None)
    if path is None or not path.exists():
        raise SystemExit("no .frames file: run the server with the webcam on (frames are recorded next to the session log)")
    vp, rows = VisionPerception(), []
    recs = load(path)
    for t, b in recs:
        g = b.astype(np.float32).reshape(60, 80) / 255.0
        r = vp.analyse(g)
        rows.append({"label": r["label"], "detail": r["detail"], "motion": r["motion"], "discrete": event_meta(r)["discrete"], "thumb": thumbnail(g)})
    span = recs[-1][0] - recs[0][0] if recs else 0
    print(f"{len(recs)} frames, {span:.0f} s; labels:", dict(collections.Counter(r["label"] for r in rows).most_common(8)))
    res = asyncio.run(arena.run_pipeline({"real": rows, "still": rows[:1]}, ["real"], runs=1))["real"]
    print(f"model calls {res['model_calls']}, thoughts {len(res['thoughts'])}")
    for t in res["thoughts"]:
        print(f"  {t['t'] - res['starts'][0]:6.1f}s  {'S1:' + t['class'] if t.get('system') == 1 else 'model'}  {t['text'][:90]}")


if __name__ == "__main__":
    main()
