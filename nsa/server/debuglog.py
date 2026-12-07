"""Append-only JSONL session log so a developer (or Claude Code) can watch the system react while someone uses it.

``logs/operating/session-<time>.jsonl`` plus a ``latest.jsonl`` symlink. Everything stays on this computer. Snapshots (single small JPEGs) are only written when
the user presses the button on the page.
"""
from __future__ import annotations

import base64
import json
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any


class DebugLog:
    def __init__(self, directory: str | os.PathLike = "logs/operating", max_bytes: int = 30_000_000) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"session-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        self.max_bytes, self._lock, self._still = max_bytes, threading.Lock(), 0.0
        self.path.touch()
        latest = self.dir / "latest.jsonl"
        try:
            if latest.is_symlink() or latest.exists():
                latest.unlink()
            latest.symlink_to(self.path.name)
        except OSError:
            pass

    def write(self, kind: str, **data: Any) -> None:
        line = json.dumps({"t": round(time.time(), 3), "kind": kind, **data}, default=str)[:8000]
        with self._lock:
            if self.path.stat().st_size > self.max_bytes:
                return
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def write_frame(self, t: float, gray: bytes, max_bytes: int = 150_000_000) -> None:
        """Raw 80x60 gray frames (8-byte timestamp + 4800 bytes each) beside the session log, so a real session can be replayed through perception later."""
        path = self.path.with_suffix(".frames")
        with self._lock:
            if path.exists() and path.stat().st_size > max_bytes:
                return
            with path.open("ab") as fh:
                fh.write(struct.pack("<d", t) + gray)

    def sample_still(self, every: float = 1.0) -> bool:
        """Calm 'still scene' events arrive 5-10 times a second; log about one a second."""
        now = time.time()
        if now - self._still >= every:
            self._still = now
            return True
        return False

    def tail(self, n: int = 100) -> list[str]:
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        return lines[-max(1, min(n, 1000)):]

    def save_snapshot(self, data_url: str) -> str:
        prefix = "data:image/jpeg;base64,"
        if not data_url.startswith(prefix) or len(data_url) > 600_000:
            raise ValueError("expected a JPEG data URL under 600 KB")
        raw = base64.b64decode(data_url[len(prefix):], validate=True)
        folder = self.dir / "snapshots"
        folder.mkdir(exist_ok=True)
        out = folder / f"{time.strftime('%Y%m%d-%H%M%S')}.jpg"
        out.write_bytes(raw)
        return str(out)
