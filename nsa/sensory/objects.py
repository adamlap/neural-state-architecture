"""Object-detector events on the backend: raw detections in, "person appeared / left / moved to the right" events out.

Whatever detector a client runs (browser coco-ssd, a phone, a server model), it posts its detections; this turns them into stable events: a class must be seen in two
consecutive frames to appear and missed in three to leave, and the best detection of each class is tracked by its screen column and how many are in view.
"""
from __future__ import annotations

from typing import Any, Sequence


def fnv(word: str) -> int:
    h = 2166136261
    for ch in word:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h


def class_vector(cls: str, cx: float, cy: float, size: float, score: float) -> list[float]:
    """8 numbers for the neural core: a 4-number hash of the class (so different things look different) and where, how big, how sure."""
    h = fnv(cls)
    return [((h & 255) / 127.5) - 1, (((h >> 8) & 255) / 127.5) - 1, (((h >> 16) & 255) / 127.5) - 1, (((h >> 24) & 255) / 127.5) - 1, cx, cy, size, score]


def _pos(b: Sequence[float], w: float, h: float) -> tuple[str, str, float, float]:
    cx, cy = (b[0] + b[2] / 2) / w, (b[1] + b[3] / 2) / h
    return ("left" if cx < 0.33 else "right" if cx > 0.66 else "centre"), ("upper" if cy < 0.33 else "lower" if cy > 0.66 else "middle"), cx, cy


class ObjectTracker:
    def __init__(self, min_score: float = 0.6, appear_frames: int = 2, leave_frames: int = 3) -> None:
        self.min_score, self.appear_frames, self.leave_frames = min_score, appear_frames, leave_frames
        self.state: dict[str, dict[str, Any]] = {}

    def events(self, preds: Sequence[dict[str, Any]], w: float, h: float) -> list[dict[str, Any]]:
        ev: list[dict[str, Any]] = []
        best: dict[str, dict[str, Any]] = {}
        count: dict[str, int] = {}
        for p in preds:
            if p["score"] < self.min_score:
                continue
            count[p["class"]] = count.get(p["class"], 0) + 1
            if p["class"] not in best or p["score"] > best[p["class"]]["score"]:
                best[p["class"]] = p
        for c, b in best.items():
            s = self.state.setdefault(c, {"seen": 0, "miss": 0, "present": False, "col": "", "n": 0})
            col, _row, cx, cy = _pos(b["bbox"], w, h)
            s["seen"] += 1
            s["miss"] = 0
            base = {"cls": c, "cx": cx, "cy": cy, "size": b["bbox"][2] * b["bbox"][3] / (w * h), "score": b["score"]}
            if not s["present"] and s["seen"] >= self.appear_frames:
                s["present"], s["col"], s["n"] = True, col, count[c]
                ev.append({"label": f"{c} appeared", "detail": f"on the {col}" + (f", {count[c]} in view" if count[c] > 1 else ""), **base})
            elif s["present"] and count[c] > s["n"]:
                ev.append({"label": f"{c} appeared", "detail": f"now {count[c]} in view", **base})
                s["n"] = count[c]
            elif s["present"] and count[c] < s["n"]:
                ev.append({"label": f"{c} left", "detail": f"{count[c]} still in view", **base})
                s["n"] = count[c]
            elif s["present"] and col != s["col"]:
                ev.append({"label": f"{c} moved to the {col}", "detail": f"from the {s['col']}", **base})
                s["col"] = col
        for c, s in self.state.items():
            if c in best:
                continue
            s["seen"] = 0
            s["miss"] += 1
            if s["present"] and s["miss"] >= self.leave_frames:
                s["present"], s["n"] = False, 0
                ev.append({"label": f"{c} left", "detail": f"last seen on the {s['col']}", "cls": c, "cx": 0, "cy": 0, "size": 0, "score": 0})
        return ev
