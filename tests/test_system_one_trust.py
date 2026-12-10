import pytest

from nsa.cognition.system_one_runtime import CallableSystemOneBackend, DecisionQuestion, SystemOneController
from nsa.cognition.trust import TrustLedger, TrustPolicy, decide_with_trust
from nsa.core.state import CanonicalState

POLICY = TrustPolicy(min_confidence=0.8, min_samples=10, min_agreement=0.9, window=20, spot_check_every=5)
QUESTION = DecisionQuestion("colour", "which colour?", ("red", "blue"))


def earn(ledger, n=10, model="m1"):
    for _ in range(n):
        ledger.record("colour", 0.95, True, model=model)


def fast(probability):
    return SystemOneController(CallableSystemOneBackend(lambda **_: {"red": probability, "blue": 1 - probability}, name="m1"))


def test_trust_needs_enough_confident_agreement():
    ledger = TrustLedger(POLICY)
    for _ in range(50):
        ledger.record("colour", 0.5, True)          # unconfident answers never count
    earn(ledger, 9, model="")
    assert not ledger.trusted("colour")
    earn(ledger, 1, model="")
    assert ledger.trusted("colour")


def test_drift_loses_trust_and_a_person_counts_for_more():
    by_teacher, by_person = TrustLedger(POLICY), TrustLedger(POLICY)
    earn(by_teacher)
    earn(by_person)
    by_teacher.record("colour", 0.95, False, model="m1")
    by_person.record("colour", 0.95, False, model="m1", human=True)
    assert by_teacher.trusted("colour", model="m1")
    assert not by_person.trusted("colour", model="m1")


def test_another_model_starts_from_nothing():
    ledger = TrustLedger(POLICY)
    earn(ledger)
    assert not ledger.trusted("colour", model="m2")
    ledger.record("colour", 0.95, True, model="m2")
    assert not ledger.trusted("colour", model="m1")


def test_trusted_answers_are_still_spot_checked():
    ledger = TrustLedger(POLICY)
    earn(ledger)
    asked = [ledger.needs_teacher("colour", 0.95, model="m1") for _ in range(10)]
    assert asked.count(True) == 2
    assert ledger.needs_teacher("colour", 0.5, model="m1")


def test_it_survives_a_restart_and_a_damaged_file_means_no_trust(tmp_path):
    path = tmp_path / "trust.json"
    earn(TrustLedger(POLICY, path))
    assert TrustLedger(POLICY, path).trusted("colour", model="m1")
    path.write_text("{broken")
    assert not TrustLedger(POLICY, path).trusted("colour", model="m1")


def test_decisions_move_from_teacher_to_system_one():
    ledger = TrustLedger(POLICY)
    sources = [decide_with_trust(ledger, fast(0.95), QUESTION, CanonicalState(), lambda q, s: "red").source for _ in range(12)]
    assert sources[:10] == ["teacher"] * 10 and sources[10:] == ["system1"] * 2


def test_without_trust_or_teacher_nothing_is_relied_on():
    answer = decide_with_trust(TrustLedger(POLICY), fast(0.95), QUESTION, CanonicalState(), lambda q, s: None)
    assert (answer.choice, answer.source) == (None, "none")


def test_a_policy_that_could_never_work_is_rejected():
    with pytest.raises(ValueError):
        TrustPolicy(min_samples=200, window=100)
