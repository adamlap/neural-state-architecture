import nsa.runtime  # noqa: F401  (import order: avoids a pre-existing circular import)
import pytest

from nsa.server.assistant import SensoryAssistant
from nsa.server.system1 import System1, extract


def ep(label, start, end, count=5, detail=""):
    return {"label": label, "start": start, "end": end, "count": count, "detail": detail}


def test_extract_and_decide_wave_and_direction():
    s1 = System1()
    f, facts = extract([ep("repeated side-to-side movement", 0, 3, 15)], [], 3.0)
    assert s1.decide(f, facts).proto.name == "waving"
    run = [ep("movement in the middle-left", 0, 1, 5, "x - moving right"), ep("movement in the middle-right", 2, 3, 5, "x - moving right")]
    f, facts = extract(run, [], 3.0)
    d = s1.decide(f, facts)
    assert d.proto.name == "moving_right" and "middle-left to the middle-right" in d.text


def test_abstains_on_novel_and_empty():
    s1 = System1()
    assert s1.decide({k: 0.0 for k in ("wave",)}, {}) is None
    f, facts = extract([ep("repeated irregular movement", 0, 3, 15)], [], 3.0)
    assert s1.decide(f, facts) is None


def test_learn_then_recognise_and_user_overrides():
    s1 = System1()
    f, facts = extract([ep("repeated irregular movement", 0, 3, 15)], [], 3.0)
    s1.learn(f, "Someone is moving in circles.", "model")
    assert s1.decide(f, facts).text == "Someone is moving in circles."
    f2, facts2 = extract([ep("movement in the centre", 0, 1, 5)], [], 1.0)
    s1.learn(f2, "This looks like making coffee.", "user", "making coffee")
    assert "coffee" in s1.decide(f2, facts2).text
    with pytest.raises(ValueError):
        s1.learn({}, "x", "user")


def feed(a, now, items):
    for label, detail, t, discrete in items:
        now[0] = t
        a.record({"t": t, "source": "webcam", "label": label, "detail": detail, "selected": True, "prediction_error": 0.9, "novelty": 0.9, "discrete": discrete})


class Boom:
    model = "boom"
    calls = 0

    def generate(self, *a, **k):
        Boom.calls += 1
        return "Someone is moving around."


def test_assistant_answers_lights_and_teach_without_model():
    now = [100.0]
    a = SensoryAssistant(Boom(), clock=lambda: now[0], spawn=lambda fn: fn(), settle_seconds=5.0, system1=True)
    feed(a, now, [("lights got brighter", "30% change", 100.0, True)])
    th = list(a.thoughts)
    assert th and th[0]["system"] == 1 and "brighter" in th[0]["text"] and Boom.calls == 0
    with pytest.raises(ValueError):
        a.teach("")
    now[0] = 200.0
    with pytest.raises(ValueError):
        a.teach("anything")          # nothing is happening
    assert a.status()["system1"]["decisions"] == 1
