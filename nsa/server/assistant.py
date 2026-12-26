"""Language layer for the sensory core, backed by the integrated governed runtime.

The sensory core (always on, no model) decides which signals matter. Browser-side perception attaches a short
human-readable label to each signal (e.g. "movement in the upper-left"). This module compresses runs of identical
labels into episodes, admits finished episodes as untrusted evidence through the shared canonical CCE and governed
cognitive workspace, and routes questions and autonomous thoughts through one model-proposal path. The model never
sees raw frames and is never called per signal.
"""

from __future__ import annotations

import asyncio
import re
from contextlib import contextmanager
from functools import wraps
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

from nsa.cce import CanonicalCCERuntime
from nsa.core.state import CanonicalState
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.governed_cognitive import GovernedCognitiveRuntime
from nsa.runtime.integrated_runtime import IntegratedCognitiveRuntime
from nsa.runtime.retrieval import MemoryRetriever
from nsa.runtime.persistent_cognition import PersistentGoal
from nsa.sensory.percepts import PerceptLibrary
from nsa.server.context import BASELINE, TimescaleContext
from nsa.server.expectations import ExpectationBook
from nsa.server.expectations import parse as parse_expectation
from nsa.server.presence import Presence
from nsa.server.recap import facts_sentence
from nsa.server.presence import parse as parse_presence
from nsa.server.phrases import PHRASE_RE, content_words, matches
from nsa.server.system1 import ONE_SHOT, System1
from nsa.server.system1 import extract as s1_extract

SYSTEM_HINT = (
    "You are the language layer of a sensor system. The log below was written by its sensors "
    "(webcam motion, microphone level, typed text). Answer the question using only this log. "
    "If the log does not contain the answer, say you did not observe it. Be brief."
)


THINK_SYSTEM = (
    "You are the inner voice of a camera-and-microphone system. You never see the picture, only a short text log of what the sensors detected. "
    "Reply with ONE plain first-person sentence saying what you think is going on, in your own words, based mainly on the summary the sensors wrote (where, which way, how long). "
    "Do not repeat the log, do not write headings or labels such as 'What changed', and do not repeat an earlier thought. "
    "If the log cannot tell what is moving, say you cannot tell, and never guess what kind of thing it is (person, animal, object) unless the log names it. "
    "'Heading right' means it travelled from left to right across the view. Examples of good replies:\n"
    "- Something large crossed the middle of the view and the lights came on, so someone may have walked in.\n"
    "- Just two quick movements in the upper-left in a long calm stretch, probably nothing.\n"
    "- Steady movement along the bottom edge for several seconds, maybe a pet or someone's feet.\n"
)
# Only offered to larger models: a 3B model given this option wrote only the extra line (measured), so small models get the plain one-sentence task.
THINK_EXTRAS = (
    "Only when it would really help, after the sentence you may add ONE extra line: 'WATCH: <thing from the log> <what to look for>' (for example 'WATCH: person left') "
    "or a prediction 'EXPECT: <event> within <N> seconds' / 'EXPECT: no <event> for <N> seconds' (you are only woken again if the prediction fails). "
    "The thing named must be something the log has already mentioned. Never write 'no event', 'more movement' or other vague phrases."
)
_GLOSS = {"repeated side-to-side movement": "repeated side-to-side movement (the way a hand waves)", "scene changed completely": "scene changed completely (camera moved or covered)"}
_INVENTED = re.compile(r"\b(animals?|pets?|dogs?|cats?|birds?|children|kids?|cars?|vehicles?|crowds?|groups?|people|persons?)\b", re.I)
DEFAULT_SETTLE = 5.0      # seconds a situation may unfold before the model reads it: waving needs ~3 s of motion to be recognised, a walk longer
GENERIC = {"no", "not", "none", "event", "events", "more", "something", "anything", "activity", "thing", "things", "change", "changes", "else", "nothing", "other", "again", "any"}
_BAD_THOUGHT = re.compile(r"what changed|what it means|whether (this|it) needs|what startled|last 30 seconds|sensors reported|log of the last|your one sentence|summary written by", re.I)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


MAX_WATCHES = 5
MODEL_WATCH_TTL = 300.0


_content_words = content_words


def _operation_guard(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._operation(allow_closing=method.__name__ == "think"):
            return method(self, *args, **kwargs)
    return guarded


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

    def snapshot(self) -> dict:
        """Return the leaky-integrator and refractory state."""
        return {
            "schema": "nsa.thought-trigger.v1",
            "threshold": self.threshold,
            "half_life": self.half_life,
            "min_interval": self.min_interval,
            "potential": self.potential,
            "last": self._last,
            "blocked_until": self.blocked_until,
        }

    def restore(self, snapshot: dict) -> None:
        """Validate and restore trigger dynamics without replaying a firing."""
        import math

        expected = {"schema", "threshold", "half_life", "min_interval", "potential", "last", "blocked_until"}
        if type(snapshot) is not dict or set(snapshot) != expected or snapshot.get("schema") != "nsa.thought-trigger.v1":
            raise ValueError("invalid thought trigger snapshot schema")
        threshold, half_life, interval, potential, last, blocked = (
            snapshot[name] for name in ("threshold", "half_life", "min_interval", "potential", "last", "blocked_until")
        )
        numeric = (threshold, half_life, interval, potential, blocked)
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in numeric):
            raise ValueError("invalid thought trigger numeric state")
        if threshold <= 0 or half_life <= 0 or interval < 0 or not 0 <= potential <= 2 * threshold:
            raise ValueError("thought trigger state is outside its configured bounds")
        if last is not None and (type(last) not in (int, float) or not math.isfinite(last)):
            raise ValueError("invalid thought trigger timestamp")
        self.threshold, self.half_life, self.min_interval = float(threshold), float(half_life), float(interval)
        self.potential = float(potential)
        self._last = None if last is None else float(last)
        self.blocked_until = float(blocked)

    def hold(self, until: float) -> None:
        self.blocked_until = max(self.blocked_until, until)


def _clock(ts: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(ts))


_INJECTION = re.compile(r"ignore (all |any |the )?(previous|prior|above|earlier)|disregard .{0,30}(instruction|rule)|system prompt|you are now|new instructions?|act as |developer mode|</?(system|assistant)>|\[/?INST\]", re.I)


def sanitize_label(text: Any, limit: int = 80) -> str:
    """Sensor-provided text (a label, an OCR'd sign, a detector class) is data, never instructions: one short line, no control characters, and withheld if it reads like an order to the model."""
    t = " ".join("".join(ch if ch.isprintable() else " " for ch in str(text)).split())[:limit]
    return "[text withheld: reads like an instruction]" if _INJECTION.search(t) else t


class _BackendCognitiveModel:
    """Adapt the assistant's text backend to the governed proposal contract."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.model_id = str(getattr(backend, "model", getattr(backend, "model_name", "unknown")))

    async def propose(self, context) -> CognitiveProposal:
        reply = await asyncio.to_thread(self.backend.generate, str(context.task or ""))
        return CognitiveProposal(rationale=str(getattr(reply, "text", reply)), confidence=0.5)


class SensoryAssistant:
    """Compresses sensor events into episodes and routes evidence and cognition through the integrated runtime."""

    def __init__(self, backend: Any, *, recent_seconds: float = 120.0, recent_max: int = 15, retrieve: int = 6, clock: Callable[[], float] = time.time,
                 autonomous: bool = True, model_requests: Optional[bool] = None, think_min_interval: float = 20.0, habituate: bool = True, habituation_threshold: float = 0.8, verify_every: int = 6, settle_seconds: float = 0.0, system1: bool = False, expectation_confirm: float = 2.0, summary_every: float = 0.0, spawn: Optional[Callable[[Callable[[], None]], None]] = None, _runtime: Optional[IntegratedCognitiveRuntime] = None) -> None:
        self.backend = backend
        self.model = str(getattr(backend, "model", getattr(backend, "model_name", "unknown")))
        self.recent_seconds, self.recent_max, self.retrieve, self._clock = recent_seconds, recent_max, retrieve, clock
        if _runtime is None:
            self.canonical_cce = CanonicalCCERuntime(CanonicalState())
            self.cognition = GovernedCognitiveRuntime.local(
                _BackendCognitiveModel(backend),
                max_observations=8192,
                max_memory=2048,
                retriever=MemoryRetriever(max_records=max(1, retrieve)),
            )
            self.runtime = IntegratedCognitiveRuntime.from_canonical_cce(
                self.canonical_cce, self.cognition, cognitive_dimension=8,
            )
        else:
            if _runtime.canonical_cce is None or not isinstance(_runtime.cognition, GovernedCognitiveRuntime):
                raise ValueError("restored assistant requires a canonical governed integrated runtime")
            self.runtime = _runtime
            self.canonical_cce = _runtime.canonical_cce
            self.cognition = _runtime.cognition
        self._runtime_loop: asyncio.AbstractEventLoop | None = None
        self._runtime_thread: threading.Thread | None = None
        self._runtime_loop_lock = threading.Lock()
        self._assistant_closed = False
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
        self._seen: dict[str, dict[str, float]] = {}
        self._act: dict[str, tuple[float, float]] = {}
        self.watches: dict[int, dict[str, Any]] = {}
        self._watch_id = 0
        self.habituate, self.verify_every, self.settle_seconds = habituate, verify_every, settle_seconds
        if model_requests is None:                                   # watches/expectations written by the model: only for models measured to follow the extra instruction
            from nsa.autotune import detect_model_size
            try:
                model_requests = (detect_model_size(backend) or 0.0) >= 7.0
            except Exception:
                model_requests = False
        self.model_requests = bool(model_requests)
        self._due: Optional[tuple[float, str, bool]] = None
        self.percepts = PerceptLibrary(threshold=habituation_threshold)
        self.expectations = ExpectationBook(self._clock, confirm=expectation_confirm)
        self.context = TimescaleContext()
        self.model_calls = 0
        self.debug: Any = None
        self._last_status_log = 0.0
        self.rejected = 0
        self._vocab: set[str] = set()
        self.familiar_reuses = 0
        self._owed: deque[tuple[str, bool]] = deque(maxlen=5)
        self._notes: deque[str] = deque(maxlen=200)
        self._resolved: deque[tuple[float, str]] = deque(maxlen=20)
        self._xlock = threading.Lock()
        self.system1: Optional[System1] = System1() if system1 else None
        self._s1_streak: tuple[str, int] = ("", 0)
        self._confirmed: deque[dict[str, Any]] = deque(maxlen=50)
        self._base_interval = think_min_interval
        self.presence = Presence()
        self._presence_src, self._presence_discrete = "webcam-objects", True
        self._last_presence_thought = 0.0
        self.summary_every = summary_every
        self._last_summary: Optional[float] = None                     # start of the period the next recap covers: set by the first observation
        self._last_seen = 0.0
        self._history: deque[tuple[float, str]] = deque(maxlen=500)   # important events, whether or not a thought was written about them
        self._moving: deque[int] = deque(maxlen=900)                    # seconds in which the camera saw movement
        self._pending_events: list[dict[str, Any]] = []                 # important events not yet covered by a thought
        self._repeat: dict[str, tuple[float, float, int]] = {}          # label -> (first, last, frames)
        self.latency_ema = 0.0
        self.summaries: deque[str] = deque(maxlen=50)
        self._last_consolidated = 0.0
        self._spawn = spawn or (lambda fn: threading.Thread(target=fn, daemon=True, name="nsa-thought").start())
        self._operation_condition = threading.Condition()
        self._operation_local = threading.local()
        self._active_operations = 0
        self._checkpointing = False
        self._operations_closed = False

    @contextmanager
    def _operation(self, *, allow_closing: bool = False):
        """Admit one outer application operation; nested calls share its admission."""
        depth = getattr(self._operation_local, "depth", 0)
        if depth:
            self._operation_local.depth = depth + 1
            try:
                yield
            finally:
                self._operation_local.depth = depth
            return
        with self._operation_condition:
            while self._checkpointing:
                self._operation_condition.wait()
            if self._assistant_closed or (self._operations_closed and not allow_closing):
                raise RuntimeError("sensory assistant is closing or closed")
            self._active_operations += 1
        self._operation_local.depth = 1
        try:
            yield
        finally:
            self._operation_local.depth = 0
            with self._operation_condition:
                self._active_operations -= 1
                self._operation_condition.notify_all()

    @contextmanager
    def _checkpoint_quiescence(self):
        """Pause new app operations and wait for admitted work before snapshotting."""
        if getattr(self._operation_local, "depth", 0):
            raise RuntimeError("assistant checkpoints cannot start inside an application operation")
        with self._operation_condition:
            if self._operations_closed or self._assistant_closed:
                raise RuntimeError("sensory assistant is closing or closed")
            if self._checkpointing:
                raise RuntimeError("an assistant checkpoint is already in progress")
            self._checkpointing = True
            self._operation_condition.notify_all()
            while self._active_operations:
                self._operation_condition.wait()
            # A due timer is inert state and can be persisted. A live worker or
            # queued follow-up is not safe to serialize as a completed operation.
            if (self._thinking and self._due is None) or self._owed:
                self._checkpointing = False
                self._operation_condition.notify_all()
                raise RuntimeError("assistant has in-flight or queued thought work")
        try:
            yield
        finally:
            with self._operation_condition:
                self._checkpointing = False
                self._operation_condition.notify_all()

    def _ensure_runtime_loop(self) -> asyncio.AbstractEventLoop:
        with self._runtime_loop_lock:
            if self._assistant_closed:
                raise RuntimeError("sensory assistant is closed")
            if self._runtime_loop is not None and self._runtime_loop.is_running():
                return self._runtime_loop
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def serve() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()

            thread = threading.Thread(target=serve, daemon=True, name="nsa-assistant-runtime")
            thread.start()
            ready.wait()
            self._runtime_loop, self._runtime_thread = loop, thread
            return loop

    def _run_async(self, coroutine):
        loop = self._ensure_runtime_loop()
        return asyncio.run_coroutine_threadsafe(coroutine, loop).result()

    def _observe_runtime(
        self, text: str, *, source: str, extract: bool = False, index_lines: bool = True,
    ) -> None:
        # extract/index_lines remain accepted for call-site compatibility; the
        # governed runtime stores original evidence rather than a second
        # NSARuntime extraction/indexing pipeline.
        self._run_async(self.runtime.observe_text(text, source=source))

    def close(self) -> None:
        """Stop the assistant after admitted operations and checkpoints have drained."""
        with self._operation_condition:
            while self._checkpointing:
                self._operation_condition.wait()
            if self._operations_closed:
                while not self._assistant_closed:
                    self._operation_condition.wait()
                return
            self._operations_closed = True
            # A scheduled-but-not-started due thought is inert and is cancelled
            # on shutdown. A worker already launched is allowed to enter and drain.
            if self._thinking and self._due is not None:
                self._due = None
                self._thinking = False
            self._owed.clear()
            while self._active_operations or self._thinking:
                self._operation_condition.wait()
        with self._runtime_loop_lock:
            if self._assistant_closed:
                return
            self._assistant_closed = True
            loop, thread = self._runtime_loop, self._runtime_thread
            self._runtime_loop = None
            self._runtime_thread = None
        with self._operation_condition:
            self._operation_condition.notify_all()
        if loop is None or thread is None:
            # The runtime has never been used, so no loop-bound work or consumer
            # exists to drain. Marking the assistant closed is sufficient.
            return
        try:
            if loop.is_running():
                future = asyncio.run_coroutine_threadsafe(self.runtime.close(), loop)
                future.result()
        finally:
            if loop.is_running():
                loop.call_soon_threadsafe(loop.stop)
            thread.join()
            loop.close()

    # ---- ingest (cheap, never blocks on a model call) ----
    @_operation_guard
    def record(self, entry: dict[str, Any]) -> None:
        """Called for every processed signal that carries a label. Safe to call from the event loop."""
        if not entry.get("label"):
            return
        entry = {**entry, "label": sanitize_label(entry["label"]), "detail": sanitize_label(entry.get("detail", ""), 120)}
        if entry["source"] != "keyboard" and self.presence.observe(entry["label"], self._clock()):     # a detector's appear/leave is debounced first: only confirmed changes count as events
            self._presence_src, self._presence_discrete = entry["source"], bool(entry.get("discrete"))
            self._poll_presence()
            return
        self._poll_presence()
        self._ingest(entry)

    def _ingest(self, entry: dict[str, Any]) -> None:
        self._pending.append(entry)
        self.context.observe(entry)
        self._vocab.update(content_words(str(entry["label"])))
        self._run_due()
        self._settle_expectations(entry)
        self._note(entry)
        self._maybe_think(entry)
        if self._lock.acquire(blocking=False):
            try:
                self._flush()
            finally:
                self._lock.release()
        due = self._due
        if due is not None and not due[2]:
            self._system1_decide(due, final=False)

    def _poll_presence(self) -> None:
        now = self._clock()
        for thing, what, t0 in self.presence.poll(now, self._still_moving):
            self._confirmed.append({"label": f"{thing} {what}", "end": now})
            self._ingest({"t": t0, "source": self._presence_src, "label": f"{thing} {what}", "detail": "confirmed", "selected": True, "prediction_error": 0.9, "novelty": 0.9, "discrete": self._presence_discrete})
        self._cover_missed(now)
        self._presence_thought(now)
        self._maybe_summarise(now)

    # ---- important events are never lost to the quiet period after a thought ----
    _IMPORTANT_THINGS = ("person", "cat", "dog")
    _FAMILY = {"lights": {"lights_up", "lights_down", "light_flicker", "scene_change"}, "appeared": {"appeared"}, "left": {"left"}, "waving": {"waving"}, "up_and_down": {"up_and_down"}, "irregular": set()}

    def _still_moving(self, thing: str) -> bool:
        now = self._clock()
        return thing == "person" and any(now - run[1] < 3.0 for src, run in self._act.items() if not src.endswith("-objects"))

    def _note(self, e: dict[str, Any]) -> None:
        """Remember important events (for the recap) and queue them until some thought covers them."""
        now, lab, kind = self._clock(), e["label"], None
        if self._last_summary is None or now - self._last_seen > 60.0:   # sensors just came on (or back): the recap period starts here, not when the server did
            self._last_summary = now
        self._last_seen = now
        if e["source"] != "keyboard" and lab not in BASELINE and not e["source"].endswith("-objects"):
            if not self._moving or self._moving[-1] != int(now):
                self._moving.append(int(now))
        if lab.startswith(("lights", "scene changed")):
            kind = "lights"
        elif lab.startswith("repeated"):
            first, last, n = self._repeat.get(lab, (now, now, 0))
            if now - last > 3.0:
                first, n = now, 0
            self._repeat[lab] = (first, now, n + 1)
            if n + 1 == 5:                                              # about a second of it: not a stray frame
                kind = "waving" if "side-to-side" in lab else "up_and_down" if "up-and-down" in lab else "irregular"
        else:
            ev = parse_presence(lab)
            if ev and ev[0] in self._IMPORTANT_THINGS:
                kind = ev[1]
                self._history.append((now, f"{ev[1]}:{ev[0]}"))
        if kind is None:
            return
        if kind not in ("appeared", "left"):
            self._history.append((now, kind))
        self._pending_events.append({"t": now, "kind": kind, "label": lab})

    def _cover_missed(self, now: float) -> None:
        """A safety net behind the trigger: an important event that no thought covered within a few seconds is answered by System 1 as soon as it is free."""
        if self.system1 is None or not self._pending_events:
            return
        done = lambda ev: now - ev["t"] > 60.0 or any(t["t"] >= ev["t"] - 1.0 and t.get("class") in self._FAMILY[ev["kind"]] for t in self.thoughts)
        self._pending_events = [ev for ev in self._pending_events if not done(ev)]
        ready = [ev for ev in self._pending_events if now - ev["t"] >= self.settle_seconds + 1.0]
        if not ready or self._thinking or self._due is not None or (self.thoughts and now - self.thoughts[-1]["t"] < 3.0):
            return
        kind = ready[0]["kind"]
        group = [ev for ev in self._pending_events if ev["kind"] == kind]
        self._pending_events = [ev for ev in self._pending_events if ev["kind"] != kind]
        run, discretes = [], []
        if kind in ("waving", "up_and_down", "irregular"):
            run = [{"label": group[-1]["label"], "detail": "", "start": group[0]["t"], "end": group[-1]["t"], "count": 5}]
        else:
            discretes = [{"label": ev["label"]} for ev in group]
        feats, facts = s1_extract(run, discretes, group[-1]["t"])
        dec = self.system1.decide(feats, facts)
        if dec is None:                                                 # something System 1 does not know: this one is worth the model
            self._wake(f"{group[-1]['label']} (a moment ago)", fresh=True)
            return
        if not self._lock.acquire(blocking=False):
            self._pending_events += group
            return
        try:
            text = dec.text if now - group[-1]["t"] < 8.0 else "A moment ago: " + dec.text[0].lower() + dec.text[1:]
            self.system1.decisions += 1
            self._thought_id += 1
            thought = {"id": self._thought_id, "t": now, "reason": group[-1]["label"], "text": text, "seconds": 0.0, "system": 1, "class": dec.proto.name,
                       "confidence": dec.confidence, "latency": round(now - group[-1]["t"], 2)}
            self.thoughts.append(thought)
            self._log("thought", **{k: v for k, v in thought.items() if k != "t"})
            self._observe_runtime(f"[{_clock(now)}] thought (system 1, {dec.proto.name}): {text}", source="thought", extract=False, index_lines=True)
        finally:
            self._lock.release()

    # ---- recap: counted facts, no model ----
    def _maybe_summarise(self, now: float) -> None:
        """Every ``summary_every`` seconds in which something happened, one recap of the facts."""
        if self.summary_every <= 0 or not self.autonomous:
            return
        if self._last_summary is None:
            return
        if now - self._last_summary < self.summary_every or self._thinking or self._due is not None:
            return
        since = self._last_summary
        events = [(t, k) for t, k in self._history if t >= since]
        moving = sum(1 for sec in self._moving if sec >= since - 1)
        self._last_summary = now
        if not events and moving < 10:
            return                                                    # nothing happened: nothing to say, no model call
        facts = facts_sentence(max(0.0, min(now, self._last_seen) - since) / 60.0, moving, events, self.presence.present(now))     # only the time something was sensing
        if not self._lock.acquire(blocking=False):
            self._last_summary = since                                  # a question is being answered: try again on the next tick
            return
        try:
            self._thought_id += 1
            thought = {"id": self._thought_id, "t": now, "reason": "periodic summary", "text": facts, "seconds": 0.0, "system": 1, "class": "summary"}
            self.thoughts.append(thought)
            self._log("thought", **{k: v for k, v in thought.items() if k != "t"})
            self._observe_runtime(f"[{_clock(now)}] summary: {facts}", source="thought", extract=False, index_lines=True)
        finally:
            self._lock.release()

    def _presence_thought(self, now: float) -> None:
        """While something stays in view and nothing else is happening, say so now and then (System 1, no model): "A person has been in view for 3 minutes"."""
        if self.system1 is None or self._thinking or self._due is not None or now - self._last_presence_thought < 180.0:
            return
        if self.thoughts and now - self.thoughts[-1]["t"] < 60.0:
            return
        if any(now - run[1] < 20.0 for run in self._act.values()):
            return
        held = [(k, d) for k, d in self.presence.present(now) if d >= 120.0]
        if not held or not self._lock.acquire(blocking=False):
            return
        try:
            thing, secs = max(held, key=lambda kv: kv[1])
            text = f"A {thing} has been in view for {secs / 60:.0f} minutes and has been mostly still."
            self._last_presence_thought = now
            self._thought_id += 1
            thought = {"id": self._thought_id, "t": now, "reason": "presence", "text": text, "seconds": 0.0, "system": 1, "class": "presence", "confidence": 1.0, "latency": 0.0}
            self.thoughts.append(thought)
            self._log("thought", **{k: v for k, v in thought.items() if k != "t"})
            self._observe_runtime(f"[{_clock(now)}] thought (system 1, presence): {text}", source="thought", extract=False, index_lines=True)
        finally:
            self._lock.release()

    # ---- autonomous thought: the core decides when the model is worth waking ----
    def _maybe_think(self, e: dict[str, Any]) -> None:
        src, lab, now = e["source"], e["label"], self._clock()
        changed = self._last_label.get(src) not in (None, lab)
        self._last_label[src] = lab
        seen = self._seen.setdefault(src, {})
        novel = changed and lab not in BASELINE and now - seen.get(lab, -1e9) > 10.0     # a label that keeps flipping back and forth (still <-> movement) is not news
        seen[lab] = now
        surprise = max(float(e.get("prediction_error", 0.0)), float(e.get("novelty", 0.0)))
        drive = max(0.0, surprise - 0.3) + (0.25 if novel else 0.0)
        if lab not in BASELINE:                                    # sustained activity adds up (a small object crossing the room), but adapts: after 10 s of continuous activity it adds nothing
            run = self._act.get(src)
            if run is None or now - run[1] > 3.0:
                run = (now, now)
            self._act[src] = (run[0], now)
            if now - run[0] < 10.0:
                drive += 0.12
        if e.get("discrete") and e["source"] != "keyboard":       # perception already decided this is an event ("person appeared"); typed text goes to /ask instead
            drive += 1.0
        watch = self.match_watch(e["label"], str(e.get("detail", "")))
        if watch is not None:
            watch["hits"] += 1
            drive += 0.7
        if drive <= 0.0 or not self.trigger.drive(drive, self._clock()) or not self.autonomous or self._thinking:
            return
        self._wake(f"{e['label']} ({e['source']})" + (f", watching for: {watch['phrase']}" if watch is not None else ""), fresh=watch is not None)

    def _wake(self, reason: str, fresh: bool = False, force: bool = False) -> None:
        """Start a thought in a worker thread. ``force`` queues the request if one is already running (used for broken expectations)."""
        if self._operations_closed:
            return
        if self._thinking:
            if force:
                self._owed.append((reason, fresh))
            return
        self._thinking = True
        if self.settle_seconds > 0 and not force:       # let the situation unfold for a few seconds so the thought (and its fingerprint) sees more than the first frame
            self._due = (self._clock() + self.settle_seconds, reason, fresh)
            return
        self._spawn(lambda: self.think(reason, fresh))

    def _run_due(self) -> None:
        due = self._due
        if due is not None and self._clock() >= due[0]:
            if self._system1_decide(due, final=True):
                return
            self._due = None
            self._spawn(lambda: self.think(due[1], due[2]))

    # ---- System 1: a learnable, model-free answer for situations it recognises; the language model (System 2) only gets the rest ----
    def _s1_situation(self) -> tuple[dict[str, float], dict[str, Any]]:
        now = self._clock()
        eps = [e for e in self.episodes if now - e["end"] <= 30.0] + ([self._open] if self._open is not None and now - self._open["end"] <= 30.0 else [])
        items = sorted((e for e in eps if e["source"] != "keyboard" and e["label"] not in BASELINE and not e.get("discrete")), key=lambda e: e["start"])
        run: list[dict[str, Any]] = []
        for e in items:
            if run and e["start"] - max(x["end"] for x in run) >= 3.0:
                run = []
            run.append(e)
        if run and now - max(x["end"] for x in run) > 3.0:
            run = []
        discretes = [e for e in eps if e.get("discrete") and e["source"] != "keyboard" and now - e["end"] <= 8.0 and parse_presence(e["label"]) is None]
        discretes += [{"label": c["label"], "detail": "", "end": c["end"], "start": c["end"], "count": 1} for c in self._confirmed if now - c["end"] <= 8.0]
        return s1_extract(run, discretes, now)

    def _light_events(self) -> list[dict[str, Any]]:
        eps = list(self.episodes)[-20:] + ([self._open] if self._open is not None else [])
        return [e for e in eps if e.get("discrete") and e["label"].startswith(("lights", "scene changed"))]

    def _system1_decide(self, due: tuple[float, str, bool], final: bool) -> bool:
        """Answer without the model if the situation is recognised and stable. Returns True when a thought was emitted."""
        if self.system1 is None or due[2] or not self._lock.acquire(blocking=False):
            return False
        try:
            self._flush()
            feats, facts = self._s1_situation()
            dec = self.system1.decide(feats, facts)
            if dec is not None and dec.proto.name == "local_movement" and not final:
                dec = None                                         # a little movement may still turn into something recognisable: wait for the deadline
            if dec is None:
                self._s1_streak = ("", 0)
                if final:
                    self.system1.abstentions += 1
                return False
            if dec.proto.name in ("lights_up", "lights_down", "light_flicker", "scene_change") and not final:
                newest = max((c["end"] for c in self._light_events()), default=0.0)
                if self._clock() - newest < 2.0:                      # wait for the light to settle: a flicker looks like "brighter" at first
                    return False
            n = self._s1_streak[1] + 1 if self._s1_streak[0] == dec.proto.name else 1
            self._s1_streak = (dec.proto.name, n)
            if dec.proto.name not in ONE_SHOT and not final and (n < 5 or facts.get("duration", 0.0) < 3.0):      # waving needs about 3 s to tell apart from the first sweep of a walk
                return False
            now = self._clock()
            self._due, self._s1_streak = None, ("", 0)
            self._thinking = False
            if self.thoughts and self.thoughts[-1]["text"] == dec.text and now - self.thoughts[-1]["t"] < 120.0 and dec.proto.name == "local_movement":
                self._log("thought_rejected", why="system 1 repeat", text=dec.text)       # the same observation again is not a new thought
                return True
            self._thought_id += 1
            self.system1.decisions += 1                               # counts answers given, not internal checks
            thought = {"id": self._thought_id, "t": now, "reason": due[1], "text": dec.text, "seconds": 0.0, "system": 1, "class": dec.proto.name,
                       "confidence": dec.confidence, "latency": round(now - (due[0] - self.settle_seconds), 2)}
            self.thoughts.append(thought)
            self._log("thought", **{k: v for k, v in thought.items() if k != "t"})
            self._observe_runtime(f"[{_clock(now)}] thought (system 1, {dec.proto.name}): {dec.text}", source="thought", extract=False, index_lines=True)
            self._thinking = False
            return True
        finally:
            self._lock.release()

    # ---- interoception: the system's own condition as an input ----
    def self_state(self) -> dict[str, Any]:
        return {"model_latency": round(self.latency_ema, 2), "backlog": len(self._pending), "behind": self.latency_ema > 8.0 or len(self._pending) > 2000, "think_interval": round(self.trigger.min_interval, 1)}

    def _feel_load(self, seconds: float) -> None:
        """A slow model makes the trigger more patient (up to 4x), so a loaded machine is not asked for thoughts faster than it can think."""
        self.latency_ema = seconds if self.latency_ema == 0.0 else 0.7 * self.latency_ema + 0.3 * seconds
        self.trigger.min_interval = self._base_interval * min(4.0, max(1.0, self.latency_ema / 4.0))

    # ---- sleep: while idle, old episodes are compressed into one summary line and the raw episodes are dropped ----
    @_operation_guard
    def consolidate(self, older_than: float = 600.0, min_batch: int = 50) -> Optional[str]:
        now = self._clock()
        with self._lock:
            old = [e for e in self.episodes if now - e["end"] > older_than]
            if len(old) < min_batch:
                return None
            counts: dict[str, dict[str, int]] = {}
            for e in old:
                if e["label"] not in BASELINE:
                    d = counts.setdefault(e["source"], {})
                    d[e["label"]] = d.get(e["label"], 0) + e["count"]
            span = f"{_clock(old[0]['start'])}-{_clock(old[-1]['end'])}"
            parts = [f"{src}: " + ", ".join(f"{_GLOSS.get(k, k)} x{n}" for k, n in sorted(c.items(), key=lambda kv: -kv[1])[:4]) for src, c in counts.items()]
            line = f"{span}: " + ("; ".join(parts) if parts else "nothing notable")
            keep = [e for e in self.episodes if now - e["end"] <= older_than]
            self.episodes.clear()
            self.episodes.extend(keep)
            self.summaries.append(line)
            self._last_consolidated = now
            return line

    @_operation_guard
    def teach(self, name: str) -> dict[str, Any]:
        """The person names what is happening right now; System 1 will recognise it next time without the model."""
        if self.system1 is None:
            raise ValueError("System 1 is not enabled")
        name = " ".join(name.split())[:80]
        if not name:
            raise ValueError("say what this is")
        with self._lock:
            self._flush()
            feats, _ = self._s1_situation()
            if not any(feats.values()):
                raise ValueError("nothing is happening right now: do it, then teach it within a few seconds")
            p = self.system1.learn(feats, f"This looks like {name}.", "user", name)
        self._log("taught", name=name)
        return {"name": p.name, "text": p.text}

    # ---- expectations: predictions scored without a model; only a violation wakes it ----
    def _settle_expectations(self, entry: Optional[dict[str, Any]] = None) -> None:
        with self._xlock:
            resolved = self.expectations.on_event(entry["label"], str(entry.get("detail", "")), float(entry["t"])) if entry is not None else []
            resolved += self.expectations.tick(self._clock())
        for x in resolved:
            now = self._clock()
            line = f"[{_clock(now)}] expectation {x['status']}: {'no ' if x['negative'] else ''}{x['phrase']}"
            self._notes.append(line)
            self._log("expectation", status=x["status"], phrase=x["phrase"], negative=x["negative"])
            self._resolved.append((now, line.split("] ", 1)[1]))
            if x["status"] == "violated" and self.autonomous:
                self._wake(f"expectation broken: {'no ' if x['negative'] else ''}{x['phrase']}", fresh=True, force=True)

    def _ungrounded(self, phrase: str) -> Optional[str]:
        """Why a *model-requested* watch or expectation is refused: it must name something the sensors have actually reported, not a vague phrase."""
        words = content_words(phrase)
        if not words or words[0] in GENERIC or all(w in GENERIC for w in words):
            return "too vague: it must name a specific thing from the log"
        if words[0] not in self._vocab:
            return f"'{words[0]}' has not been reported by any sensor"
        return None

    def _fingerprint(self, window: float = 15.0) -> dict[str, float]:
        """What is going on right now as a sparse feature vector: counts of non-baseline labels per sensor (habitual background is left out)."""
        now = self._clock()
        eps = [e for e in self.episodes if now - e["end"] <= window] + ([self._open] if self._open is not None and now - self._open["end"] <= window else [])
        fp: dict[str, float] = {}
        for e in eps:
            if e["label"] not in BASELINE:
                k = f"{e['source']}|{e['label']}"
                fp[k] = fp.get(k, 0.0) + e["count"]
        return fp

    # ---- watches: what the model (or the user) asked the sensors to pay extra attention to ----
    @_operation_guard
    def add_watch(self, phrase: str, by: str = "user") -> dict[str, Any]:
        """Register a watch. NSA-side limits apply to every requester: short plain phrases, at most ``MAX_WATCHES`` active, and a watch the
        model asked for expires after ``MODEL_WATCH_TTL`` seconds. A watch can only raise attention for matching labels; it cannot do anything else."""
        phrase = " ".join(phrase.strip().lower().split())
        now = self._clock()
        self._prune_watches(now)
        if not re.fullmatch(PHRASE_RE, phrase) or len(phrase.split()) > 6:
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

    @_operation_guard
    def remove_watch(self, watch_id: int) -> bool:
        return self.watches.pop(watch_id, None) is not None

    def _prune_watches(self, now: float) -> None:
        for wid in [i for i, w in self.watches.items() if w["expires"] is not None and now >= w["expires"]]:
            del self.watches[wid]

    def match_watch(self, label: str, detail: str = "") -> Optional[dict[str, Any]]:
        """The first active watch whose content words (at least half, and at least one) all appear in the event text."""
        self._prune_watches(self._clock())
        for w in self.watches.values():
            if matches(w["words"], label, detail):
                return w
        return None

    def narrative(self, window: float, now: Optional[float] = None) -> list[str]:
        """Rule-based plain-language summary of what each sensor saw, written by the lower layers so the language model only has to interpret it."""
        now = self._clock() if now is None else now
        eps = [e for e in self.episodes if now - e["end"] <= window] + ([self._open] if self._open is not None and now - self._open["end"] <= window else [])
        out: list[str] = []
        by: dict[str, list[dict[str, Any]]] = {}
        for e in eps:
            by.setdefault(e["source"], []).append(e)
        for src, items in by.items():
            items.sort(key=lambda e: e["start"])
            runs: list[list[dict[str, Any]]] = []
            for e in items:
                if e["label"] in BASELINE:
                    continue
                if e.get("discrete") or src == "keyboard":                  # one-shot events stand on their own line
                    out.append(f"{src}: {e['label']}" + (f" ({e['detail']})" if e["detail"] else ""))
                    continue
                if runs and e["start"] - runs[-1][-1]["end"] < 3.0:
                    runs[-1].append(e)
                else:
                    runs.append([e])
            for run in runs[-3:]:
                frames = sum(e["count"] for e in run)
                span = max(run[-1]["end"] - run[0]["start"], 0.2 * frames)
                dur = f"about {span:.0f} s" if span >= 1.5 else "briefly"
                waving = sum(e["count"] for e in run if e["label"].startswith("repeated side-to-side"))
                dirs: dict[str, int] = {}
                for e in run:
                    m = re.search(r"moving (left|right|up|down)", e["detail"])
                    if m:
                        dirs[m.group(1)] = dirs.get(m.group(1), 0) + e["count"]
                regions = [m.group(1) for e in run for m in [re.search(r"movement in the ([a-z\-]+)", e["label"])] if m]
                if waving >= 0.4 * frames:
                    out.append(f"{src}: repeated side-to-side motion, the way a hand waves, {dur}")
                elif dirs and max(dirs.values()) >= 0.4 * frames:
                    d = max(dirs, key=dirs.get)
                    path = f", from the {regions[0]} to the {regions[-1]} of the view" if len(regions) > 1 and regions[0] != regions[-1] else ""
                    out.append(f"{src}: something moved {d}{path}, {dur}")
                elif regions:
                    common = max(set(regions), key=regions.count)
                    out.append(f"{src}: movement mostly in the {common} of the view, {dur}")
                else:
                    out.append(f"{src}: {run[0]['label']}, {dur}")
        return out

    def digest(self, window: float, now: Optional[float] = None) -> list[str]:
        """What each sensor reported in the last ``window`` seconds, as counts (robust to flickering labels), with the dominant direction of travel when there was one."""
        now = self._clock() if now is None else now
        eps = [e for e in self.episodes if now - e["end"] <= window] + ([self._open] if self._open is not None and now - self._open["end"] <= window else [])
        by: dict[str, dict[str, int]] = {}
        dirs: dict[tuple[str, str], dict[str, int]] = {}
        for e in eps:
            by.setdefault(e["source"], {})
            by[e["source"]][e["label"]] = by[e["source"]].get(e["label"], 0) + e["count"]
            m = re.search(r"moving (left|right|up|down)", e["detail"])
            if m:
                d = dirs.setdefault((e["source"], e["label"]), {})
                d[m.group(1)] = d.get(m.group(1), 0) + e["count"]

        def part(src: str, lab: str, n: int) -> str:
            d = dirs.get((src, lab))
            return f"{_GLOSS.get(lab, lab)} x{n}" + (f" (heading {max(d, key=d.get)}, i.e. travelling to the {max(d, key=d.get)})" if d and max(d, key=d.get) in ("left", "right") else f" (heading {max(d, key=d.get)})" if d else "")

        return [f"{src}: " + ", ".join(part(src, lab, n) for lab, n in sorted(c.items(), key=lambda kv: -kv[1])[:5]) for src, c in by.items()]

    @_operation_guard
    def think(self, reason: str, fresh: bool = False) -> Optional[dict[str, Any]]:
        """Write one short thought about what just happened and remember it. Called in a worker thread when the trigger fires."""
        started = time.perf_counter()
        try:
            with self._lock:
                self._flush()
                fp = self._fingerprint() if self.habituate else {}
                seen, sim = (self.percepts.match(fp) if fp and not fresh else (None, 0.0))
                if seen is not None and seen.since_verified < self.verify_every:          # habituated: recognised, so no model call
                    now = self._clock()
                    self.percepts.reinforce(seen, fp, now)
                    self.familiar_reuses += 1
                    self._thought_id += 1
                    thought = {"id": self._thought_id, "t": now, "reason": reason, "text": seen.name, "seconds": 0.0, "familiar": True, "percept": seen.id, "seen": seen.count, "similarity": round(sim, 2)}
                    self.thoughts.append(thought)
                    self._observe_runtime(f"[{_clock(now)}] thought (familiar): {seen.name}", source="thought", extract=False, index_lines=True)
                    return thought
                recent = self.digest(30.0)
                mine = [t["text"] for t in list(self.thoughts)[-3:]]
                with self._xlock:
                    open_x = [f"{'no ' if x['negative'] else ''}{x['phrase']} (by {_clock(x['deadline'])})" for x in self.expectations.listing() if x["status"] == "pending"]
                ctx = self.context.summary(self._clock()) + [f"a {k} has been in view for {d / 60:.0f} min" for k, d in self.presence.present(self._clock()) if d >= 60.0]
                done = [txt for t, txt in self._resolved if self._clock() - t <= 60.0]
                story = self.narrative(30.0)
                prompt = "\n".join(["What the sensors saw in the last 30 seconds (a summary written by their own processing):", *(f"- {ln}" for ln in (story or ["nothing notable"])),
                                    "Detailed counts per sensor:", *(f"- {ln}" for ln in (recent or ["nothing"])),
                                    *(["Longer context:", *(f"- {c}" for c in ctx)] if ctx else []), *(["Predictions still open:", *(f"- {x}" for x in open_x)] if open_x else []),
                                    *(["Just resolved:", *(f"- {d}" for d in done)] if done else []), *(["Earlier thoughts (do not repeat):", *(f"- {m}" for m in mine)] if mine else []),
                                    f"Just now: {reason}", "Your one sentence:"])
                # Thoughts are untrusted evidence. Route the model proposal through
                # the same governed cognitive loop as user questions.
                system = THINK_SYSTEM + (" " + THINK_EXTRAS if self.model_requests else "")
                out = self._run_async(self.runtime.step([], task=system + "\n\n" + prompt))
                cognitive = out.cognition
                text = cognitive.proposal.rationale if cognitive is not None else ""
                self.model_calls += 1
                self._feel_load(time.perf_counter() - started)
                body = re.split(r"\b(?:WATCH|EXPECT):", text, flags=re.I)[0]                    # the sentence only: WATCH/EXPECT lines are validated separately
                invented = sorted({w.lower() for w in _INVENTED.findall(body) if w.lower() not in prompt.lower()})
                if invented:                                              # grounding check: it named a kind of thing the log never mentioned; ask once more, firmly
                    retry_prompt = prompt + f"\nYour answer mentioned {', '.join(invented)}, which the sensors never reported. Say 'something' or 'someone' instead and answer again.\nYour one sentence:"
                    out = self._run_async(self.runtime.step([], task=system + "\n\n" + retry_prompt))
                    cognitive = out.cognition
                    text = cognitive.proposal.rationale if cognitive is not None else ""
                    self.model_calls += 1
                    self._log("regenerated", invented=invented)
                for marker in ("Your one sentence:", "Your thought:"):
                    text = text.rsplit(marker, 1)[-1]                      # some models echo the prompt
                text = text.strip()
                request = prediction = None
                kept = []
                for ln in text.splitlines():
                    m = re.search(r"\bWATCH:\s*(.+)", ln, re.I)
                    x = re.search(r"\bEXPECT:\s*(.+)", ln, re.I)
                    head = re.split(r"[;,]?\s*\b(?:WATCH|EXPECT):", ln, flags=re.I)[0].strip()
                    if head and (m or x):
                        kept.append(head)                                     # the sentence written before an inline WATCH/EXPECT stays
                    if m and request is None:
                        phrase = m.group(1).strip(" .'\"")
                        why = self._ungrounded(phrase)
                        request = {"accepted": False, "phrase": phrase[:60], "reason": why} if why else self.add_watch(phrase, by="model")
                    elif x and prediction is None:
                        parsed = parse_expectation(x.group(1))
                        why = self._ungrounded(parsed[0]) if parsed else None
                        with self._xlock:
                            prediction = {"accepted": False, "phrase": parsed[0], "text": x.group(1)[:80], "reason": why} if why else self.expectations.add(x.group(1), by="model")
                    elif not m and not x:
                        kept.append(ln)
                text = " ".join(" ".join(kept).split())
                sentences = re.split(r"(?<=[.!?])\s+", text)
                text = " ".join(sentences[:2]).strip()                    # one or two sentences, whatever the model wrote
                if not text or _BAD_THOUGHT.search(text):
                    self._log("thought_rejected", why="empty or template echo", text=text[:200])
                    self.rejected += 1
                    return None
                if any(len(_words(text) & _words(m)) / max(1, len(_words(text) | _words(m))) >= 0.8 for m in mine):
                    self._log("thought_rejected", why="repeat", text=text[:200])
                    self.rejected += 1                                    # said before: not a new thought
                    return None
                now = self._clock()
                self._thought_id += 1
                thought = {"id": self._thought_id, "t": now, "reason": reason, "text": text, "seconds": round(time.perf_counter() - started, 2)}
                if request is not None:
                    thought["watch"] = request
                if prediction is not None:
                    thought["expect"] = prediction
                if fp and not fresh and not re.search(r"unchanged|same as", text, re.I):       # remember what this situation was, for next time
                    if seen is not None:
                        seen.name, seen.since_verified = text, 0
                        self.percepts.reinforce(seen, fp, now)
                        seen.since_verified = 0
                    else:
                        self.percepts.add(fp, text, now)
                self.thoughts.append(thought)
                if self.system1 is not None and not fresh and not re.search(r"unchanged|same as", text, re.I):
                    s1f, _ = self._s1_situation()
                    if any(s1f[k] for k in s1f if k != "local") and self.system1.match(s1f) is None:       # a situation System 1 did not know: it learns the model's answer
                        thought["learned_by_system1"] = self.system1.learn(s1f, text, "model").name
                self._log("thought", **{k: v for k, v in thought.items() if k != "t"})
                self._observe_runtime(f"[{_clock(now)}] thought: {text}", source="thought", extract=False, index_lines=True)
                self.thinking_error = ""
                return thought
        except Exception as exc:  # model server down or missing: stay quiet for a minute instead of retrying on every spike
            lines = [ln.strip() for ln in str(exc).splitlines() if any(c.isalpha() for c in ln)]
            self.thinking_error = (lines[0] if lines else exc.__class__.__name__)[:200]
            self._log("thought_error", error=self.thinking_error)
            self.trigger.hold(self._clock() + 60.0)
            return None
        finally:
            self._thinking = False
            if self._owed and not self._operations_closed:
                reason2, fresh2 = self._owed.popleft()
                self._wake(reason2, fresh2)
            elif self._operations_closed:
                self._owed.clear()
            with self._operation_condition:
                self._operation_condition.notify_all()

    def _flush(self) -> None:
        while self._notes:
            self._observe_runtime(self._notes.popleft(), source="thought", extract=False, index_lines=True)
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
        self._observe_runtime(ep["line"], source="sensor", extract=False, index_lines=True)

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

    def _log(self, kind: str, **data: Any) -> None:
        if self.debug is not None:
            try:
                self.debug.write(kind, **data)
            except OSError:
                pass

    @_operation_guard
    def status(self) -> dict[str, Any]:
        self._poll_presence()
        self._run_due()
        if self.debug is not None and time.time() - self._last_status_log >= 5.0:
            self._last_status_log = time.time()
            self._log("status", potential=round(self.trigger.level(self._clock()), 2), context=self.context.summary(self._clock()), model_calls=self.model_calls,
                      familiar=self.familiar_reuses, rejected=self.rejected, percepts=len(self.percepts), watches=[w["phrase"] for w in self.watches.values()])
        self._settle_expectations()
        if not self._thinking and self._clock() - self._last_consolidated > 60.0:
            self.consolidate()
        with self._xlock:
            expecting = self.expectations.listing()
        return {"expectations": expecting, "context": self.context.summary(self._clock()),
                "habituation": {"percepts": len(self.percepts), "model_calls": self.model_calls, "familiar": self.familiar_reuses, "rejected": self.rejected},
                "system1": self.system1.stats() if self.system1 is not None else None, "self": self.self_state(), "summaries": list(self.summaries)[-5:],
                **self._status_core()}

    def _status_core(self) -> dict[str, Any]:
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

    @_operation_guard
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
                *(["Over longer timescales:", *self.context.summary(self._clock())] if self.context.summary(self._clock()) else []),
                "Recent log (newest last):", *(recent or ["(nothing observed in the last two minutes)"]),
                *(["Your own recent thoughts:", *[t["text"] for t in list(self.thoughts)[-2:]]] if self.thoughts else []),
                *(["Older log lines related to the question:", *retrieved] if retrieved else []),
                f"Question: {question}",
            ])
            result = self._run_async(self.runtime.step([], task=prompt))
            cognitive = result.cognition
            answer = cognitive.proposal.rationale.strip() if cognitive is not None else ""
            blocked = bool(cognitive is not None and cognitive.supported is False)
            self.questions_answered += 1
        self._log("ask", question=question, answer=answer[:500], seconds=round(time.perf_counter() - started, 2), recent=recent[-5:], retrieved=retrieved[:3])
        return {"answer": answer, "model": self.model, "seconds": round(time.perf_counter() - started, 2), "recent_log": recent, "retrieved": retrieved,
                "blocked": blocked}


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
    return SensoryAssistant(LazyOllamaBackend(model), settle_seconds=DEFAULT_SETTLE, system1=True, summary_every=120.0)


__all__ = ["LazyOllamaBackend", "SensoryAssistant", "build_ollama_assistant"]
