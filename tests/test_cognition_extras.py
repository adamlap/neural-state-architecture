"""Habituation (percept library), expectations and multi-timescale context."""
import pytest

import nsa.runtime  # noqa: F401  (import order: nsa.sensory has a pre-existing circular import when imported first)

from nsa.sensory.percepts import PerceptLibrary
from nsa.server.assistant import SensoryAssistant
from nsa.server.context import TimescaleContext
from nsa.server.expectations import ExpectationBook, parse


# ---- percept library ----
def test_percepts_match_by_cosine_adapt_and_evict():
    lib = PerceptLibrary(threshold=0.8, max_percepts=2)
    a = lib.add({"x": 3, "y": 1}, "walk", now=1)
    b = lib.add({"p": 2, "q": 2}, "pet", now=2)
    hit, sim = lib.match({"x": 5, "y": 2, "z": 0.2})
    assert hit is a and sim > 0.95
    assert lib.match({"u": 1})[0] is None
    lib.reinforce(a, {"x": 1, "y": 1}, now=3)
    assert a.count == 2 and a.since_verified == 1 and a.last_seen == 3
    lib.add({"m": 1}, "new", now=4)                       # full: the least recently seen (b) goes
    assert b.id not in lib.percepts and len(lib) == 2
    with pytest.raises(ValueError):
        PerceptLibrary(threshold=0)


# ---- expectations ----
def test_parse_expectations():
    assert parse("person left within 30 seconds") == ("person left", False, 30.0)
    assert parse("no person appeared for 2 minutes.") == ("person appeared", True, 120.0)
    assert parse("dog appeared in 10") == ("dog appeared", False, 10.0)
    assert parse("something vague") is None


def test_expectation_met_violated_and_limits():
    now = [100.0]
    book = ExpectationBook(lambda: now[0], confirm=0.0)
    ok = book.add("person left within 30 seconds")
    neg = book.add("no dog appeared for 20 seconds")
    assert ok["accepted"] and neg["accepted"]
    assert [x["status"] for x in book.on_event("person left", "", 110.0)] == ["met"]
    now[0] = 121.0
    assert [(x["phrase"], x["status"]) for x in book.tick(now[0])] == [("dog appeared", "met")]          # held: nothing happened in time
    assert not book.add("x within 30 seconds")["accepted"] and not book.add("person left within 1 seconds")["accepted"] and not book.add("person left within 9999 seconds")["accepted"]
    book.add("cat appeared within 5 seconds")
    assert [x["status"] for x in book.on_event("cat appeared", "", 200.0)] == []                          # after its deadline: cannot be met any more
    now[0] = 130.0
    assert [(x["phrase"], x["status"]) for x in book.tick(now[0])] == [("cat appeared", "violated")]
    book2 = ExpectationBook(lambda: 0.0, confirm=0.0)
    book2.add("no person appeared for 60 seconds")
    assert [x["status"] for x in book2.on_event("person appeared", "left", 5.0)] == ["violated"]
    for i in range(4):
        r = book2.add(f"thing{i} appeared within 30 seconds")
    assert not r["accepted"] and "open expectations" in r["reason"]


# ---- context ----
def test_context_reports_activity_over_timescales_and_recurring_events():
    c = TimescaleContext()
    for t in range(0, 600):                                          # ten calm minutes
        c.observe({"t": 1000.0 + t, "label": "still scene", "source": "cam"})
    for t in range(0, 8):                                            # then 8 busy seconds
        c.observe({"t": 1600.0 + t, "label": "movement in the centre", "source": "cam"})
    c.observe({"t": 1601.0, "label": "person appeared", "source": "objects", "discrete": True})
    c.observe({"t": 1300.0, "label": "person appeared", "source": "objects", "discrete": True})
    c.observe({"t": 1601.0, "label": "typed text", "source": "keyboard", "discrete": True})          # typed text is not a world event
    a = c.activity(1608.0)
    assert a["now"] >= 0.7 and a["last minute"] < 0.25 and a["last 10 minutes"] < 0.05
    text = "\n".join(c.summary(1608.0))
    assert "busy now" in text and "calm last 10 minutes" in text and "picking up" in text
    assert "person appeared: 2 in the last 10 minutes" in text and "typed text" not in text
    assert TimescaleContext().summary(5.0) == []


# ---- assistant integration ----
class Scripted:
    model = "scripted"

    def __init__(self, reply="Someone walked past.", replies=None):
        self.reply, self.replies, self.prompts = reply, replies, []

    def generate(self, prompt, *, state=None, **kw):
        self.prompts.append(prompt)
        return self.replies[min(len(self.prompts) - 1, len(self.replies) - 1)] if self.replies else self.reply


def burst(a, now, labels, start):
    for i, lab in enumerate(labels):
        a.record({"t": start + i * 0.2, "source": "cam", "label": lab, "detail": "", "selected": True, "prediction_error": 0.9, "novelty": 0.8})
        now[0] = start + i * 0.2


def calm(a, now, start, seconds):
    for i in range(int(seconds * 5)):
        a.record({"t": start + i * 0.2, "source": "cam", "label": "still scene", "detail": "", "selected": True, "prediction_error": 0.01, "novelty": 0.0})
        now[0] = start + i * 0.2


def make(backend=None, **kw):
    now = [100.0]
    a = SensoryAssistant(backend or Scripted(), clock=lambda: now[0], spawn=lambda fn: fn(), think_min_interval=20.0, **({"expectation_confirm": 0.0} | kw))
    a._vocab.update({"person", "left", "appeared", "dog"})         # things the sensors have "already reported"
    return a, now


def test_habituation_second_time_is_free_and_changed_situation_calls_the_model():
    a, now = make(Scripted(replies=["Someone walked past.", "The lights changed near the door."]))
    walk = ["movement in the left", "movement in the centre", "movement in the right"] * 8
    door = ["lights got brighter", "movement in the upper-right"] * 12
    burst(a, now, walk, 100.0); calm(a, now, 110.0, 40)
    assert a.model_calls == 1 and a.familiar_reuses == 0 and len(a.percepts) == 1
    burst(a, now, walk, 160.0); calm(a, now, 170.0, 40)
    assert a.model_calls == 1 and a.familiar_reuses == 1                       # recognised: no second call
    assert a.thoughts[-1]["familiar"] and a.thoughts[-1]["text"] == "Someone walked past."
    burst(a, now, door, 220.0)
    assert a.model_calls == 2 and len(a.percepts) == 2                         # a different situation: the model is asked


def test_habituation_reverifies_and_can_be_off():
    a, now = make(Scripted(replies=["Someone walked past.", "Someone strolled by.", "Somebody crossed the room."]), verify_every=2)
    walk = ["movement in the left", "movement in the centre", "movement in the right"] * 8
    t = 100.0
    for _ in range(6):
        burst(a, now, walk, t); calm(a, now, t + 10, 40); t += 60
    assert a.model_calls == 2 and a.familiar_reuses == 4                       # call, reuse, reuse, call (re-verify), reuse, reuse
    b, now = make(Scripted(replies=["Someone walked past.", "Someone strolled by.", "Somebody crossed the room."]), habituate=False)
    t = 100.0
    for _ in range(3):
        burst(b, now, walk, t); calm(b, now, t + 10, 40); t += 60
    assert b.model_calls == 3 and b.familiar_reuses == 0


def test_model_can_set_an_expectation_and_a_broken_one_wakes_it():
    backend = Scripted("Someone is leaving.\nEXPECT: person left within 20 seconds")
    a, now = make(backend)
    burst(a, now, ["movement in the left", "movement in the centre"] * 6, 100.0)
    t = a.thoughts[0]
    assert t["expect"]["accepted"] and t["text"] == "Someone is leaving." and "EXPECT" not in t["text"]
    backend.reply = "It did not happen."
    calls_before = a.model_calls
    calm(a, now, 105.0, 30)                                                    # 20 s pass with no "person left"
    assert a.model_calls == calls_before + 1
    assert a.thoughts[-1]["reason"].startswith("expectation broken: person left")
    assert a.status()["expectations"][0]["status"] == "violated"


def test_met_expectation_costs_nothing_and_negative_one_is_violated_by_the_event():
    a, now = make(Scripted("Watching.\nEXPECT: person left within 30 seconds"))
    burst(a, now, ["movement in the left", "movement in the centre"] * 6, 100.0)
    n = a.model_calls
    a.record({"t": 110.0, "source": "objects", "label": "person left", "detail": "", "selected": True, "prediction_error": 0.0, "novelty": 0.0})
    now[0] = 140.0
    calm(a, now, 140.0, 5)
    assert a.status()["expectations"][0]["status"] == "met" and a.model_calls == n
    b, now = make(Scripted("Quiet.\nEXPECT: no person appeared for 60 seconds"))
    burst(b, now, ["movement in the left", "movement in the centre"] * 6, 100.0)
    n = b.model_calls
    b.record({"t": 112.0, "source": "objects", "label": "person appeared", "detail": "left", "selected": True, "prediction_error": 0.0, "novelty": 0.0, "discrete": True})
    now[0] = 118.0                                                              # the detector's "appeared" is confirmed 3 s later, if it stays
    assert b.status()["expectations"][0]["status"] == "violated" and b.model_calls > n
    assert b.status()["expectations"][0]["status"] == "violated"


def test_context_reaches_the_prompt_and_status():
    backend = Scripted()
    a, now = make(backend)
    burst(a, now, ["movement in the left", "movement in the centre"] * 6, 100.0)
    assert "Longer context:" in backend.prompts[0]
    st = a.status()
    assert st["context"] and st["habituation"]["model_calls"] == 1 and st["habituation"]["percepts"] == 1


def test_vague_or_invented_requests_from_the_model_are_refused_but_grounded_ones_pass():
    backend = Scripted(replies=["Something moved.\nWATCH: no event for 30 seconds", "Again.\nWATCH: unicorn appeared", "Someone left?\nWATCH: person left"])
    a, now = make(backend, habituate=False)
    t = 100.0
    for i in range(3):
        burst(a, now, ["movement in the left", "movement in the centre", "movement in the right"] * 8, t)
        calm(a, now, t + 10, 40)
        t += 60
    reasons = [x.get("watch", {}) for x in a.thoughts]
    assert [w["accepted"] for w in reasons] == [False, False, True]
    assert "vague" in reasons[0]["reason"] and "unicorn" in reasons[1]["reason"]


def test_template_echoes_and_repeats_are_rejected_not_stored():
    backend = Scripted(replies=["What changed: nothing. What it means: x.", "Someone waved at the camera.", "Someone waved at the camera!"])
    a, now = make(backend, habituate=False)
    t = 100.0
    for i in range(3):
        burst(a, now, ["movement in the left", "movement in the centre", "movement in the right"] * 8, t)
        calm(a, now, t + 10, 40)
        t += 60
    assert [x["text"] for x in a.thoughts] == ["Someone waved at the camera."] and a.rejected == 2


def test_narrative_summarises_waving_direction_and_discrete_events():
    a, now = make()
    t = 100.0
    for i in range(30):                                                    # a person walking right across three regions
        lab = ["movement in the middle-left", "movement in the centre", "movement in the middle-right"][i // 10]
        a.record({"t": t + i * 0.2, "source": "webcam", "label": lab, "detail": "x 0.4, y 0.5 - 10% of frame - moving right", "selected": True, "prediction_error": 0.1, "novelty": 0.0})
        now[0] = t + i * 0.2
    story = a.narrative(30.0)
    assert any("moved right, from the middle-left to the middle-right" in s for s in story)
    t += 20
    for i in range(20):
        a.record({"t": t + i * 0.2, "source": "webcam", "label": "repeated side-to-side movement", "detail": "like waving", "selected": True, "prediction_error": 0.1, "novelty": 0.0})
        now[0] = t + i * 0.2
    a.record({"t": now[0] + 1, "source": "webcam", "label": "lights got brighter", "detail": "40% change", "selected": True, "prediction_error": 0.1, "novelty": 0.0, "discrete": True})
    now[0] += 1
    story = a.narrative(60.0)
    assert any("repeated side-to-side motion, the way a hand waves" in s for s in story) and any("lights got brighter" in s for s in story)
    assert a.narrative(1.0, now=now[0] + 500) == []


def test_flickering_detector_neither_meets_nor_violates():
    now = [100.0]
    book = ExpectationBook(lambda: now[0], confirm=2.0)
    book.add("person left within 30 seconds")
    book.add("no person appeared for 60 seconds")
    assert book.on_event("person left", "", 101.0) == []          # tentative
    assert book.on_event("person appeared", "", 101.8) == []      # taken back: flicker (and the negative one is only tentative now)
    now[0] = 105.0
    assert [x["status"] for x in book.tick(105.0)] == ["violated"]  # "person left" was retracted, so it is not met; the person who stayed does violate "no person appeared"
