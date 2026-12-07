"""Small Python client for the NSA sensory server, so another project can feed it sensors and read its thoughts.

    from nsa.client import NSAClient
    nsa = NSAClient("http://127.0.0.1:8766")
    nsa.start()
    nsa.frame(gray_uint8_60x80)          # perception runs on the server
    nsa.detections([{"class": "person", "score": 0.9, "bbox": [x, y, w, h]}], width, height)
    nsa.audio(bands32, level)
    for t in nsa.thoughts(): print(t["text"])

``http`` can be any ``httpx.Client``-compatible object (a FastAPI ``TestClient`` works), which is how the tests use it.
"""
from __future__ import annotations

import base64
import time
from typing import Any, Optional, Sequence


class NSAClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8766", token: Optional[str] = None, http: Any = None) -> None:
        if http is None:
            import httpx
            http = httpx.Client(base_url=base_url, timeout=30.0)
        self.http, self.token = http, token
        self._seq = {"vision": 0, "audio": 0}
        self._since = 0
        self._fresh = True

    def _call(self, method: str, path: str, **kw: Any) -> Any:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        r = self.http.request(method, path, headers=headers, **kw)
        r.raise_for_status()
        return r.json()

    def start(self) -> Any:
        return self._call("POST", "/runtime/start")

    def stop(self) -> Any:
        return self._call("POST", "/runtime/stop")

    def frame(self, gray: Any, source: str = "camera", timestamp: Optional[float] = None) -> dict[str, Any]:
        """One 60x80 grayscale frame (uint8 array); returns the percept (label, detail, motion, box, ...)."""
        import numpy as np
        raw = np.asarray(gray, dtype=np.uint8).reshape(60, 80).tobytes()
        self._seq["vision"] += 1
        body = {"source": source, "frame": base64.b64encode(raw).decode(), "timestamp": timestamp or time.time(), "sequence": self._seq["vision"], "reset": self._fresh}
        self._fresh = False
        return self._call("POST", "/frames", json=body)

    def detections(self, predictions: Sequence[dict[str, Any]], width: float, height: float, source: str = "objects", timestamp: Optional[float] = None) -> list[dict[str, Any]]:
        return self._call("POST", "/detections", json={"source": source, "predictions": list(predictions), "width": width, "height": height, "timestamp": timestamp or time.time()})["events"]

    def audio(self, bands: Sequence[float], level: float, source: str = "microphone", timestamp: Optional[float] = None) -> dict[str, Any]:
        self._seq["audio"] += 1
        return self._call("POST", "/audio", json={"source": source, "bands": list(bands), "level": level, "timestamp": timestamp or time.time(), "sequence": self._seq["audio"]})

    def thoughts(self) -> list[dict[str, Any]]:
        """New thoughts since the last call."""
        out = self._call("GET", "/thoughts", params={"since": self._since})
        items = out["thoughts"] if isinstance(out, dict) else out
        if items:
            self._since = max(t["id"] for t in items)
        return items

    def ask(self, question: str) -> dict[str, Any]:
        return self._call("POST", "/ask", json={"question": question})

    def teach(self, name: str) -> dict[str, Any]:
        return self._call("POST", "/teach", json={"phrase": name})

    def watch(self, phrase: str) -> dict[str, Any]:
        return self._call("POST", "/watches", json={"phrase": phrase})
