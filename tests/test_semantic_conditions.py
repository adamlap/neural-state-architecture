import pytest

np = pytest.importorskip("numpy")

from nsa.cognition.conditions import CachedEmbedder, Rule, SemanticCondition
from nsa.cognition.trust import TrustLedger, TrustPolicy

CALLS: list[list[str]] = []


def embed(texts):
    """A toy embedder: the words "up" and "down" are the two directions."""
    CALLS.append(list(texts))
    return [[t.split().count("up") + 0.01, t.split().count("down") + 0.01, 0.1 * (len(t) % 3)] for t in texts]


def embedder():
    return CachedEmbedder(embed, "toy-1")


def seeded(**kwargs):
    c = SemanticCondition("rising", embedder(), **kwargs)
    for i in range(8):
        c.add_example(f"up reading {i}", True)
        c.add_example(f"down reading {i}", False)
    return c


def easy_ledger():
    return TrustLedger(TrustPolicy(min_samples=5, window=20, min_lower_bound=0.0, spot_check_every=4))


def test_without_enough_examples_it_knows_nothing():
    c = SemanticCondition("rising", embedder())
    c.add_example("up", True)
    assert c.evaluate("up again").value is None


def test_it_asks_the_teacher_until_trusted_then_answers_alone():
    asked = []
    c = seeded(ledger=easy_ledger(), teacher=lambda name, text: asked.append(text) or "up" in text.split())
    sources = [c.evaluate(f"it went {'up' if i % 2 else 'down'} {i}").source for i in range(20)]
    assert sources[:5] == ["teacher"] * 5 and sources.count("learned") >= 10
    assert len(asked) < 10 and len(c.examples) == 16 + len(asked)


def test_untrusted_text_is_judged_but_never_teaches():
    c = seeded(ledger=easy_ledger(), teacher=lambda name, text: False)
    before = c.examples
    assert c.evaluate("up it goes", trusted=False).value is False
    assert c.examples == before and not c.ledger.report()


def test_a_teacher_cannot_overrule_a_person():
    c = seeded()
    c.correct("a flat reading", True)
    assert not c.add_example("a flat reading", False, "teacher")
    assert c.evaluate("a flat reading").value is True


def test_examples_survive_a_restart_and_the_oldest_teacher_label_is_dropped_first(tmp_path):
    path = tmp_path / "rising.json"
    c = SemanticCondition("rising", embedder(), path=path, max_examples=3)
    c.add_example("mine", True, "human")
    for text in ("a", "b", "c"):
        c.add_example(text, False, "teacher")
    again = SemanticCondition("rising", embedder(), path=path, max_examples=3)
    assert [t for t, _, _ in again.examples] == ["mine", "b", "c"]


def test_each_text_is_embedded_once():
    e = embedder()
    CALLS.clear()
    e(["x", "y"])
    e(["y", "x"])
    assert CALLS == [["x", "y"]]


def test_three_valued_logic_skips_what_cannot_matter():
    seen = []
    yes, no = Rule(lambda t: True), Rule(lambda t: False)
    unknown, spy = Rule(lambda t: None), Rule(lambda t: seen.append(t) or True)
    assert (no & spy).evaluate("t").value is False and (yes | spy).evaluate("t").value is True and not seen
    assert (unknown & no).evaluate("t").value is False
    assert (unknown | yes).evaluate("t").value is True
    assert (unknown & yes).evaluate("t").value is None
    assert (~unknown).evaluate("t").value is None and (~no).evaluate("t").value is True
