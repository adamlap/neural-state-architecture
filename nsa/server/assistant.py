"""Language layer for the sensory core: turns labelled sensor events into NSA memory and answers questions about them.

The sensory core (always on, no model) decides which signals matter. Browser-side perception attaches a short
human-readable ``label`` to each signal (e.g. "movement in the upper-left"). This module compresses runs of identical
labels into *episodes*, writes each finished episode into an ordinary ``NSARuntime`` as an untrusted ``sensor`` observation,
and, only when a question is asked, calls the language model with (a) the most recent episodes and (b) older lines NSA
retrieves for the question. The model never sees raw frames and is never called per signal.
"""
from __future__ import annotations

import re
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


THINK_HINT = (
    "You are the inner voice of a sensor system that was just startled by something. Using only the log below, "
    "write one or two short first-person sentences: what changed, what you think it means, and whether it needs attention. "
    "Do not invent details that are not in the log. If this is the same as your previous thought, say it is unchanged. "
    "Only if something specific should be watched for next, add a last line of the form 'WATCH: <two to five words>' (for example 'WATCH: person left')."
)

_STOP = {"the", "a", "an", "to", "in", "on", "of", "is", "are", "if", "when", "again", "for", "any", "it", "that", "and", "or", "at", "frame", "scene"}
_SYN = {"leaves": "left", "leave": "left", "leaving": "left", "gone": "left", "exits": "left", "exit": "left", "appears": "appeared", "appear": "appeared", "arrives": "appeared", "arrive": "appeared",
        "enters": "appeared", "enter": "appeared", "new": "appeared", "moves": "moved", "move": "moved", "moving": "moved", "movement": "moved", "motion": "moved"}
MAX_WATCHES = 5
MODEL_WATCH_TTL = 300.0


def _canon(word: str) -> str:
    word = _SYN.get(word, word)
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _content_words(text: str) -> list[str]:
    return [_canon(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


class ThoughtTrigger:
    """Leaky integrate-and-fire unit that decides *when* the language model should think.

    Every labelled sensor event adds ``drive`` (surprise above a dead zone, plus a bonus when the sensor's label changes).
    The potential leaks away with ``half_life`` seconds; when it crosses ``threshold`` the unit fires once and then stays
    silent for ``min_interval`` seconds (refractory period). A still scene adds nothing, so nothing fires and the model is not called.
    """

    def __init__(self, threshold: float = 1.0, half_life: float = 2.0, min_interval: float = 20.0) -> None:
        self.threshold, self.half_life, self.min_interval = threshold, half_life, min_interval
        self.potential, self._last, self.blocked_until = 0.0, None, 0.0

    def level(self, now: float) -> float:
        return self.potential if self._last is None else self.potential * 0.5 ** (max(0.0, now - self._last) / self.half_life)

    def drive(self, amount: float, now: float) -> bool:
        self.potential = min(2 * self.threshold, self.level(now) + max(0.0, amount))
        self._last = now
        if self.potential >= self.threshold and now >= self.blocked_until:
            self.potential, self.blocked_until = 0.0, now + self.min_interval
            return True
        return False

    def hold(self, until: float) -> None:
        self.blocked_until = max(self.blocked_until, until)


def _clock(ts: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(ts))


class SensoryAssistant:
    """Compresses sensor events into episodes, stores them in NSA memory, and answers questions about them."""

    def __init__(self, backend: Any, *, recent_seconds: float = 120.0, recent_max: int = 15, retrieve: int = 6, clock: Callable[[], float] = time.time,
                 autonomous: bool = True, think_min_interval: float = 20.0, spawn: Optional[Callable[[Callable[[], None]], None]] = None) -> None:
        self.backend = backend
        self.model = str(getattr(backend, "model", getattr(backend, "model_name", "unknown")))
        self.recent_seconds, self.recent_max, self.retrieve, self._clock = recent_seconds, recent_max, retrieve, clock
        self.runtime = NSARuntime(backend, config=RuntimeConfig(auto_tune=True, retrieve_lines=retrieve, untrusted_sources=("sensor", "thought")))
        self.episodes: deque[dict[str, Any]] = deque(maxlen=2000)     # finished episodes, oldest first
        self._open: Optional[dict[str, Any]] = None
        self._pending: deque[dict[str, Any]] = deque(maxlen=20000)    # events waiting for the lock (a question may be in progress)
        self._lock = threading.Lock()
        self.questions_answered = 0
        self.autonomous = autonomous
        self.trigger = ThoughtTrigger(min_interval=think_min_interval)
        self.thoughts: deque[dict[str, Any]] = deque(maxlen=200)
        self.thinking_error = ""
        self._thinking = False
        self._thought_id = 0
        self._last_label: dict[str, str] = {}
        self.watches: dict[int, dict[str, Any]] = {}
        self._watch_id = 0
        self._spawn = spawn or (lambda fn: threading.Thread(target=fn, daemon=True, name="nsa-thought").start())

    # ---- ingest (cheap, never blocks on a model call) ----
    def record(self, entry: dict[str, Any]) -> None:
        """Called for every processed signal that carries a label. Safe to call from the event loop."""
        if not entry.get("label"):
            return
        self._pending.append(entry)
        self._maybe_think(entry)
        if self._lock.acquire(blocking=False):
            try:
                self._flush()
            finally:
                self._lock.release()

    # ---- autonomous thought: the core decides when the model is worth waking ----
    def _maybe_think(self, e: dict[str, Any]) -> None:
        changed = self._last_label.get(e["source"]) not in (None, e["label"])
        self._last_label[e["source"]] = e["label"]
        surprise = max(float(e.get("prediction_error", 0.0)), float(e.get("novelty", 0.0)))
        drive = max(0.0, surprise - 0.3) + (0.25 if changed else 0.0)
        if e.get("discrete") and e["source"] != "keyboard":       # perception already decided this is an event ("person appeared"); typed text goes to /ask instead
            drive += 1.0
        watch = self.match_watch(e["label"], str(e.get("detail", "")))
        if watch is not None:
            watch["hits"] += 1
            drive += 0.7
        if drive <= 0.0 or not self.trigger.drive(drive, self._clock()) or not self.autonomous or self._thinking:
            return
        self._thinking = True
        reason = f"{e['label']} ({e['source']})" + (f", watching for: {watch['phrase']}" if watch is not None else "")
        self._spawn(lambda: self.think(reason))

    # ---- watches: what the model (or the user) asked the sensors to pay extra attention to ----
    def add_watch(self, phrase: str, by: str = "user") -> dict[str, Any]:
        """Register a watch. NSA-side limits apply to every requester: short plain phrases, at most ``MAX_WATCHES`` active, and a watch the
        model asked for expires after ``MODEL_WATCH_TTL`` seconds. A watch can only raise attention for matching labels; it cannot do anything else."""
        phrase = " ".join(phrase.strip().lower().split())
        now = self._clock()
        self._prune_watches(now)
        if not re.fullmatch(r"[a-z0-9][a-z0-9 \-]{2,59}", phrase) or len(phrase.split()) > 6:
            return {"accepted": False, "phrase": phrase[:60], "reason": "must be 3-60 plain characters (letters, digits, spaces), at most 6 words"}
        words = _content_words(phrase)
        if not words:
            return {"accepted": False, "phrase": phrase, "reason": "no content words to match"}
        if any(w["words"] == words for w in self.watches.values()):
            return {"accepted": False, "phrase": phrase, "reason": "already watching for this"}
        if len(self.watches) >= MAX_WATCHES:
            return {"accepted": False, "phrase": phrase, "reason": f"already {MAX_WATCHES} active watches"}
        self._watch_id += 1
        w = {"id": self._watch_id, "phrase": phrase, "words": words, "by": by, "created": now, "expires": now + MODEL_WATCH_TTL if by == "model" else None, "hits": 0}
        self.watches[w["id"]] = w
        return {"accepted": True, **{k: w[k] for k in ("id", "phrase", "by", "expires")}}

    def remove_watch(self, watch_id: int) -> bool:
        return self.watches.pop(watch_id, None) is not None

    def _prune_watches(self, now: float) -> None:
        for wid in [i for i, w in self.watches.items() if w["expires"] is not None and now >= w["expires"]]:
            del self.watches[wid]

    def match_watch(self, label: str, detail: str = "") -> Optional[dict[str, Any]]:
        """The first active watch whose content words (at least half, and at least one) all appear in the event text."""
        self._prune_watches(self._clock())
        have = set(_content_words(f"{label} {detail}"))
        for w in self.watches.values():
            need = w["words"]
            if sum(1 for x in need if x in have) >= max(1, (len(need) + 1) // 2) and need[0] in have:
                return w
        return None

    def digest(self, window: float, now: Optional[float] = None) -> list[str]:
        """What each sensor reported in the last ``window`` seconds, as counts (robust to flickering labels)."""
        now = self._clock() if now is None else now
        eps = [e for e in self.episodes if now - e["end"] <= window] + ([self._open] if self._open is not None and now - self._open["end"] <= window else [])
        by: dict[str, dict[str, int]] = {}
        for e in eps:
            by.setdefault(e["source"], {})
            by[e["source"]][e["label"]] = by[e["source"]].get(e["label"], 0) + e["count"]
        return [f"{src}: " + ", ".join(f"{lab} x{n}" for lab, n in sorted(c.items(), key=lambda kv: -kv[1])[:5]) for src, c in by.items()]

    def think(self, reason: str) -> Optional[dict[str, Any]]:
        """Write one short thought about what just happened and remember it. Called in a worker thread when the trigger fires."""
        started = time.perf_counter()
        try:
            with self._lock:
                self._flush()
                recent = self.digest(30.0)
                mine = [t["text"] for t in list(self.thoughts)[-3:]]
                prompt = "\n".join([THINK_HINT, f"What startled you: {reason}", "Last 30 seconds (what each sensor reported, with counts):", *(recent or ["(nothing)"]),
                                    *(["Your previous thoughts:", *mine] if mine else []), "Your thought:"])
                text = self.runtime.step(prompt, auto_memory=False, remember_prompt=False).text
                text = (text.rsplit("Your thought:", 1)[-1] if "Your thought:" in text else text).strip()      # some models echo the prompt
                request = None
                kept = []
                for ln in text.splitlines():
                    m = re.match(r"\s*WATCH:\s*(.+)", ln, re.I)
                    if m and request is None:
                        request = self.add_watch(m.group(1).strip(" .'\""), by="model")
                    elif not m:
                        kept.append(ln)
                text = "\n".join(kept).strip()
                if not text:
                    return None
                now = self._clock()
                self._thought_id += 1
                thought = {"id": self._thought_id, "t": now, "reason": reason, "text": text, "seconds": round(time.perf_counter() - started, 2)}
                if request is not None:
                    thought["watch"] = request
                self.thoughts.append(thought)
                self.runtime.observe(f"[{_clock(now)}] thought: {text}", source="thought", extract=False, index_lines=True)
                self.thinking_error = ""
                return thought
        except Exception as exc:  # model server down or missing: stay quiet for a minute instead of retrying on every spike
            lines = [ln.strip() for ln in str(exc).splitlines() if any(c.isalpha() for c in ln)]
            self.thinking_error = (lines[0] if lines else exc.__class__.__name__)[:200]
            self.trigger.hold(self._clock() + 60.0)
            return None
        finally:
            self._thinking = False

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
                "questions_answered": self.questions_answered, "log": self.log(12), "autonomous": self.autonomous, "thinking": self._thinking,
                "potential": round(self.trigger.level(self._clock()), 3), "threshold": self.trigger.threshold, "thinking_error": self.thinking_error,
                "thoughts": len(self.thoughts),
                "watches": [{k: w[k] for k in ("id", "phrase", "by", "hits", "expires")} for w in self.watches.values()]}

    def thoughts_since(self, since: int = 0) -> list[dict[str, Any]]:
        return [t for t in list(self.thoughts) if t["id"] > since]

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
                "Summary of the last minute (counts per sensor):", *(self.digest(60.0) or ["(nothing)"]),
                "Recent log (newest last):", *(recent or ["(nothing observed in the last two minutes)"]),
                *(["Your own recent thoughts:", *[t["text"] for t in list(self.thoughts)[-2:]]] if self.thoughts else []),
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
