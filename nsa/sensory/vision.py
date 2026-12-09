"""Vision perception on the backend: gray frames in, plain-language percepts out. No model, numpy only.

``VisionPerception().analyse(gray)`` takes a 60x80 grayscale frame (floats 0..1) and returns where things changed (centroid and share of an 8x6 cell grid), what
stands out against a slowly learned background (foreground box, centroid, velocity), and a label: still scene, lights got brighter/darker (the whole image shifts
the same way), scene changed completely, repeated side-to-side / up-and-down / irregular movement, or movement in a named region with a direction.
It is a port of the dashboard's original JavaScript, checked frame by frame against it (tests/test_vision.py), so any camera, file or stream can feed it.
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

AW, AH, GX, GY = 80, 60, 8, 6
RN = ("upper-left", "upper-middle", "upper-right", "middle-left", "centre", "middle-right", "lower-left", "lower-middle", "lower-right")
_YS, _XS = np.mgrid[0:AH, 0:AW]


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """RGB(A) uint8 frame of shape (60, 80, 3|4) -> float gray 0..1."""
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32) / 255.0


def thumbnail(gray: np.ndarray) -> list[float]:
    """16x12 block means scaled to -1..1: what the neural core receives as numbers."""
    return np.round((gray.reshape(12, 5, 16, 5).mean(axis=(1, 3), dtype=np.float64) * 2 - 1), 3).ravel().tolist()


def event_meta(r: dict[str, Any]) -> dict[str, Any]:
    lab = r["label"]
    return {"label": lab, "detail": r["detail"], "amount": r["motion"], "discrete": lab.startswith(("lights", "scene changed"))}


def _reversals(hist: list, k: int = 2) -> int:
    v = [e[k] for e in hist if e is not None and abs(e[k]) > 0.02]
    return sum(1 for i in range(1, len(v)) if (v[i] > 0) - (v[i] < 0) != (v[i - 1] > 0) - (v[i - 1] < 0))


def _extent(hist: list, k: int) -> float:
    v = [e[k] for e in hist if e is not None]
    return max(v) - min(v) if v else 0.0


def _js_round(x: float) -> int:
    return int(math.floor(x + 0.5))


class VisionPerception:
    """``warmup``: for the first frames, a whole-image brightness change means the camera is still adjusting its exposure, so the background is relearned.
    ``refresh_every``: the background is relearned this often (in frames), at the next calm moment; ``still_frames``: and also once nothing has moved for this long
    while a large part of the picture still counts as foreground (a ghost left by an object that was there when the background was learned, or that has settled)."""

    def __init__(self, warmup: int = 15, refresh_every: int = 150, still_frames: int = 25) -> None:
        self.warmup, self.refresh_every, self.still_frames = warmup, refresh_every, still_frames
        self.reset()

    def reset(self) -> None:
        self.prev: Optional[np.ndarray] = None
        self.prev_mean = 0.0
        self.bg: Optional[np.ndarray] = None
        self.fg_hist: list = []
        self.vel = [0.0, 0.0]
        self.seen = self.calm = self.since_refresh = self.settling = 0

    def _relearn(self, g: np.ndarray) -> None:
        self.bg = g.copy()
        self.fg_hist, self.vel, self.since_refresh = [], [0.0, 0.0], 0

    def analyse(self, gray: np.ndarray) -> dict[str, Any]:
        g = np.asarray(gray, dtype=np.float32).reshape(AH, AW)
        mean = float(g.mean())
        r: dict[str, Any] = {"label": "still scene", "detail": "", "motion": 0.0, "cells": None, "box": None, "fg": None, "v": [0, 0]}
        if self.prev is None:
            self.prev, self.bg, self.prev_mean = g, g.copy(), mean
            return r
        N = AW * AH
        db = mean - self.prev_mean
        self.seen += 1
        self.since_refresh += 1
        rose, fell = int((g - self.prev > 0.005).sum()), int((self.prev - g > 0.005).sum())
        if self.seen <= self.warmup and 0.008 < abs(db) <= 0.1 and max(rose, fell) >= 0.35 * N and min(rose, fell) <= 0.05 * N:      # much of the picture shifting one way only (dark areas barely change)
            self._relearn(g)                                           # exposure still settling: not an event, and not the background yet
            self.prev, self.prev_mean = g, mean
            return r
        if abs(db) > 0.1:
            self.bg = g.copy()
            self.settling = 1                                          # that frame may be mid-flash: relearn again once the brightness holds still
        elif self.settling:
            self.settling = self.settling + 1 if abs(db) < 0.01 else 1
            if self.settling > 5:
                self._relearn(g)
                self.settling = 0
        sd = g - self.prev
        up, dn = int((sd > 0.04).sum()), int((sd < -0.04).sum())
        df = np.abs(sd)
        tot = float(df.sum())
        sx, sy = float((_XS * df).sum()), float((_YS * df).sum())
        cells = df.reshape(GY, 10, GX, 10).sum(axis=(1, 3)).ravel()
        diff = g - self.bg
        isfg = np.abs(diff) > 0.1
        n = int(isfg.sum())
        if n:
            fx, fy = float(_XS[isfg].sum()), float(_YS[isfg].sum())
            x0, x1, y0, y1 = int(_XS[isfg].min()), int(_XS[isfg].max()), int(_YS[isfg].min()), int(_YS[isfg].max())
        self.bg = self.bg + np.where(isfg, 0.003, 0.05).astype(np.float32) * diff
        r["motion"] = tot / N
        r["cells"] = (cells / 100).tolist()
        hist = self.fg_hist
        vel = self.vel
        if n >= 0.01 * N:
            cxn, cyn = fx / n / AW, fy / n / AH
            last = hist[-1] if hist else None
            dx, dy = (cxn - last[0], cyn - last[1]) if last else (0.0, 0.0)
            vel = [0.5 * vel[0] + 0.5 * dx, 0.5 * vel[1] + 0.5 * dy] if last else [0.0, 0.0]
            r["fg"] = {"cx": round(cxn, 2), "cy": round(cyn, 2), "frac": round(n / N, 3)}
            r["box"] = [x0 / AW, y0 / AH, (x1 + 1) / AW, (y1 + 1) / AH]
            hist.append([cxn, cyn, dx, dy])
        else:
            hist.append(None)
            vel = [0.0, 0.0]
        if len(hist) > 14:
            hist.pop(0)
        f0 = hist[-6] if len(hist) >= 6 else None                      # slow walkers move under a pixel per frame: average displacement over 5 frames too
        f1 = hist[-1]
        if f0 is not None and f1 is not None:
            lv = [(f1[0] - f0[0]) / 5, (f1[1] - f0[1]) / 5]
            if math.hypot(*lv) > math.hypot(*vel):
                vel = lv
        self.vel = vel
        r["v"] = [round(vel[0], 3) + 0.0, round(vel[1], 3) + 0.0]
        active = int((cells / 100 > 0.05).sum())
        dcx, dcy = (sx / tot / AW, sy / tot / AH) if tot > 0 else (0.5, 0.5)
        name = RN[min(2, int(dcy * 3)) * 3 + min(2, int(dcx * 3))]
        sp = math.hypot(*vel)
        dirw = ("moving right" if vel[0] > 0 else "moving left") if abs(vel[0]) >= abs(vel[1]) else ("moving down" if vel[1] > 0 else "moving up")
        dirw = dirw if sp > 0.006 else ""
        where = f"x {dcx:.2f}, y {dcy:.2f} - {_js_round(active / (GX * GY) * 100)}% of frame"
        m = r["motion"]
        if abs(db) > 0.1 and max(up, dn) >= 0.5 * N:
            r["label"], r["detail"] = ("lights got brighter" if db > 0 else "lights got darker"), f"{abs(db) * 100:.0f}% change"
        elif m > 0.2:
            r["label"], r["detail"] = "scene changed completely", f"{m * 100:.0f}% of pixels"
        elif m > 0.01 and _reversals(hist) >= 3 and _reversals(hist, 3) >= 3 and min(_extent(hist, 0), _extent(hist, 1)) > 0.12:
            r["label"], r["detail"] = "repeated irregular movement", "back and forth in both directions, " + where
        elif m > 0.01 and _reversals(hist, 3) >= 3 and _extent(hist, 1) >= 1.5 * _extent(hist, 0):
            r["label"], r["detail"] = "repeated up-and-down movement", "bouncing, " + where
        elif m > 0.01 and _reversals(hist) >= 3:
            r["label"], r["detail"] = "repeated side-to-side movement", "like waving, " + where
        elif active >= 0.6 * GX * GY:
            r["label"], r["detail"] = "movement across the whole frame", f"{m * 100:.0f}% change"
        elif active >= 1 or (r["fg"] and sp > 0.008):
            fgn = RN[min(2, int(r["fg"]["cy"] * 3)) * 3 + min(2, int(r["fg"]["cx"] * 3))] if r["fg"] else name
            r["label"] = "movement in the " + (name if active >= 1 else fgn)
            r["detail"] = (where if active >= 1 else f"x {r['fg']['cx']:.2f}, y {r['fg']['cy']:.2f} - slow") + (" - " + dirw if dirw else "")
        self.prev, self.prev_mean = g, mean
        self.calm = self.calm + 1 if r["label"] == "still scene" else 0
        ghost = r["fg"] is not None and r["fg"]["frac"] > 0.08 and self.calm >= self.still_frames
        if ghost or (self.since_refresh >= self.refresh_every and self.calm >= 5):
            self._relearn(g)
        return r
