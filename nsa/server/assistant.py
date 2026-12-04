"""Language layer for the sensory core: turns labelled sensor events into NSA memory and answers questions about them.

The sensory core (always on, no model) decides which signals matter. Browser-side perception attaches a short
human-readable ``label`` to each signal (e.g. "movement in the upper-left"). This module compresses runs of identical
labels into *episodes*, writes each finished episode into an ordinary ``NSARuntime`` as an untrusted ``sensor`` observation,
and, only when a question is asked, calls the language model with (a) the most recent episodes and (b) older lines NSA
retrieves for the question. The model never sees raw frames and is never called per signal.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Optional

from nsa.agent import NSARuntime, RuntimeConfig

SYSTEM_HINT = (
    "You are the language layer of a sensor system. The log below was written by its sensors "
    "(webcam motion, microphone level, typed text). Answer the question using only this log. "
    "If the log does not contain the answer, say you did not observe it. Be brief."
)


def _clock(ts: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(ts))


class SensoryAssistant:
    """Compresses sensor events into episodes, stores them in NSA memory, and answers questions about them."""

    def __init__(self, backend: Any, *, recent_seconds: float = 120.0, recent_max: int = 15, retrieve: int = 6, clock: Callable[[], float] = time.time) -> None:
        self.backend = backend
        self.model = str(getattr(backend, "model", getattr(backend, "model_name", "unknown")))
        self.recent_seconds, self.recent_max, self.retrieve, self._clock = recent_seconds, recent_max, retrieve, clock
        self.runtime = NSARuntime(backend, config=RuntimeConfig(auto_tune=True, retrieve_lines=retrieve, untrusted_sources=("sensor",)))
        self.episodes: deque[dict[str, Any]] = deque(maxlen=2000)     # finished episodes, oldest first
        self._open: Optional[dict[str, Any]] = None
        self._pending: deque[dict[str, Any]] = deque(maxlen=20000)    # events waiting for the lock (a question may be in progress)
        self._lock = threading.Lock()
        self.questions_answered = 0

    # ---- ingest (cheap, never blocks on a model call) ----
    def record(self, entry: dict[str, Any]) -> None:
        """Called for every processed signal that carries a label. Safe to call from the event loop."""
        if not entry.get("label"):
            return
        self._pending.append(entry)
        if self._lock.acquire(blocking=False):
            try:
                self._flush()
            finally:
                self._lock.release()

    def _flush(self) -> None:
        while self._pending:
            e = self._pending.popleft()
            key = (e["source"], e["label"])
            cur = self._open
            if cur is not None and not e.get("discrete") and cur["key"] == key and e["t"] - cur["end"] < 5.0:
                cur["end"] = e["t"]
                cur["count"] += 1
                cur["attended"] += 1 if e.get("selected") else 0
                cur["surprise"] = max(cur["surprise"], float(e.get("prediction_error", 0.0)))
                if e.get("detail") and len(str(e["detail"])) and (cur["detail"] == "" or e.get("amount", 0) >= cur["amount"]):
                    cur["detail"], cur["amount"] = str(e["detail"]), float(e.get("amount", 0.0))
                continue
            self._close_open()
            self._open = {"key": key, "source": e["source"], "label": e["label"], "detail": str(e.get("detail") or ""), "amount": float(e.get("amount", 0.0)),
                          "start": e["t"], "end": e["t"], "count": 1, "attended": 1 if e.get("selected") else 0, "surprise": float(e.get("prediction_error", 0.0)),
                          "discrete": bool(e.get("discrete"))}
            if self._open["discrete"]:
                self._close_open()

    def _close_open(self) -> None:
        if self._open is None:
            return
        ep, self._open = self._open, None
        ep["line"] = self._line(ep)
        self.episodes.append(ep)
        self.runtime.observe(ep["line"], source="sensor", extract=False, index_lines=True)

    @staticmethod
    def _line(ep: dict[str, Any]) -> str:
        detail = f" ({ep['detail']})" if ep["detail"] else ""
        span = ep["end"] - ep["start"]
        dur = f" for {span:.0f}s" if span >= 2 else ""
        return f"[{_clock(ep['start'])}] {ep['source']}: {ep['label']}{detail}{dur}"

    # ---- read ----
    def log(self, limit: int = 20) -> list[str]:
        """Most recent episode lines, newest last (includes the episode still in progress)."""
        with_open = list(self.episodes)[-limit:]
        lines = [e["line"] for e in with_open]
        cur = self._open
        if cur is not None:
            lines.append(self._line(cur) + " (now)")
        return lines[-limit:]

    def status(self) -> dict[str, Any]:
        return {"enabled": True, "model": self.model, "episodes": len(self.episodes) + (1 if self._open else 0), "pending": len(self._pending),
                "questions_answered": self.questions_answered, "log": self.log(12)}

    def recent_lines(self) -> list[str]:
        now = self._clock()
        out = [e["line"] for e in self.episodes if now - e["end"] <= self.recent_seconds]
        if self._open is not None:
            out.append(self._line(self._open) + " (now)")
        return out[-self.recent_max:]

    def ask(self, question: str) -> dict[str, Any]:
        question = question.strip()
        started = time.perf_counter()
        with self._lock:
            self._flush()
            recent = self.recent_lines()
            retrieved = [ln for ln in self.runtime.lines_for(question, self.retrieve) if ln not in recent]
            prompt = "\n".join([
                SYSTEM_HINT,
                "Recent log (newest last):", *(recent or ["(nothing observed in the last two minutes)"]),
                *(["Older log lines related to the question:", *retrieved] if retrieved else []),
                f"Question: {question}",
            ])
            result = self.runtime.step(prompt, auto_memory=False, remember_prompt=False)
            self.questions_answered += 1
        return {"answer": result.text.strip(), "model": self.model, "seconds": round(time.perf_counter() - started, 2), "recent_log": recent, "retrieved": retrieved,
                "blocked": bool(result.blocked)}


class LazyOllamaBackend:
    """Connects to Ollama on the first question, so the server starts (and the sensory core runs) even when Ollama is not up yet.

    A failed connection is retried on the next question instead of being remembered.
    """

    def __init__(self, model: str) -> None:
        self.model = self.model_name = model
        self._real: Any = None

    def generate(self, prompt: str, *, state: Any = None, **kwargs: Any) -> str:
        if self._real is None:
            from nsa.runtime.inference.ollama import OllamaInferenceBackend

            self._real = OllamaInferenceBackend(model_name=self.model, num_thread="auto", keep_alive="10m")
        return self._real.generate(prompt, state=state, **kwargs)


def build_ollama_assistant(model: str) -> SensoryAssistant:
    """Assistant on a local Ollama model; Ollama is only contacted when a question is asked."""
    return SensoryAssistant(LazyOllamaBackend(model))


__all__ = ["LazyOllamaBackend", "SensoryAssistant", "build_ollama_assistant"]
