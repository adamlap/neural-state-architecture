"""The held-out generator and statistics, without any model."""
import asyncio
import json
import sys
from io import StringIO
from types import SimpleNamespace

import pytest

from experiments.cognitive_allocation import run_evaluation as ev
from nsa.cognition.interfaces import Prediction
from nsa.cognition.model import CognitiveProposal


def proposal(answer):
    return CognitiveProposal(predictions=(Prediction(answer),))


def test_offline_matched_development(monkeypatch, tmp_path):
    path = tmp_path / "offline.json"
    arms = ["plain_deep", "retrieval_deep", "react", *ev.PERSISTENT_ARMS]
    monkeypatch.setattr(ev, "generate", lambda *args: pytest.fail("online generation"))
    monkeypatch.setattr(ev, "prepare_model", lambda *args: pytest.fail("online preparation"))
    monkeypatch.setattr(sys, "argv", ["eval", "--offline", "--governed", "--out", str(path),
                                      "--per-shape", "1", "--arms", *arms, "--seeds", "1"])
    asyncio.run(ev.main())
    report = json.loads(path.read_text())
    assert report["split"] == "development" and report["config"]["offline"]
    assert [run["arm"] for run in report["runs"]] == arms
    for run in report["runs"]:
        assert [row["id"] for row in run["rows"]] == [f"1-{index}" for index in range(4)]
        assert all(row["correct"] and row["lookups"] for row in run["rows"] if row["shape"] != "two_hop")
    with pytest.raises(SystemExit):
        asyncio.run(ev.main())
    assert json.loads(path.read_text()) == report
    monkeypatch.setattr(sys, "argv", ["eval", "--offline", "--out", str(tmp_path / "held.json")])
    with pytest.raises(SystemExit):
        asyncio.run(ev.main())


def test_cases_are_reproducible_balanced_and_answerable():
    cases = ev.build_cases(1, 3)

    assert cases == ev.build_cases(1, 3)
    assert [c["shape"] for c in cases].count("stale") == 3
    for case in cases:
        lines = " ".join(case["records"])
        if case["expected"] == ev.NO_FAULT:
            assert case["shape"] == "healthy"
        else:
            assert case["expected"] in lines and case["expected"] in case["faults"]
        if case["shape"] == "two_hop":
            direct = [l for l in case["records"] if l.startswith(f"The {case['service']} service ")]
            assert len(direct) == 1 and direct[0].endswith(" service.")


def test_evidence_check_needs_a_report_for_the_answer():
    seen = [{"result": "amber-cache: healthy; elm-queue: UNHEALTHY, disk is full"}]
    healthy = [{"result": "a-db: healthy; b-db: healthy"}, {"result": "c-db: healthy"}]

    assert ev.lookup_supports(proposal("elm-queue"), seen)
    assert not ev.lookup_supports(proposal("amber-cache"), seen)
    assert ev.lookup_supports(proposal(ev.NO_FAULT), healthy)
    assert not ev.lookup_supports(proposal(ev.NO_FAULT), healthy[:1])
    assert ev.lookup_supports(proposal(""), seen) is None


def test_every_arm_runs_a_case_with_a_scripted_model(monkeypatch):
    case = ev.build_cases(1, 1)[0]
    parts = [l.split()[-1].rstrip(".") for l in case["records"]
             if l.startswith(f"The {case['service']} service depends")]

    def generate(base_url, model, prompt, *args):
        if f"{case['expected']}: UNHEALTHY" in prompt:
            return {"answer": case["expected"]}, {}
        return {"lookup": " ".join(parts), "expected_information_gain": 1, "reasoning": "check"}, {}

    monkeypatch.setattr(ev, "generate", generate)
    args = SimpleNamespace(base_url="", fast="f", deep="d", num_ctx=1, max_steps=5)

    for name in ev.ARMS:
        router = ev.RandomAllocator(0.5, 0) if name == "random_routing" else None
        row, _ = asyncio.run(ev.run_case(name, case, args, {}, lambda texts: [[1.0]] * len(texts), router))
        assert row["correct"] and row["lookups"] >= 1, (name, row)
    args.governed = True
    for name in ("retrieval_deep", "full", *ev.PERSISTENT_ARMS):
        row, _ = asyncio.run(ev.run_case(name, case, args, {}, lambda texts: [[1.0]] * len(texts), None))
        assert row["correct"] and row["lookups"] >= 1, (name, row)
        if name in ev.PERSISTENT_ARMS:
            assert row["goal_status"] == "completed"
            assert row["steps"] == row["deep_calls"] == 2
    assert row["unique_reports"] == 3
    json.dumps(row)


def test_persistent_arms_share_budget_and_only_reward_distinct_reports(monkeypatch):
    case = ev.build_cases(1, 1)[0]
    prompts = []

    def generate(base_url, model, prompt, *args):
        prompts.append(prompt)
        return {"lookup": case["components"][0]}, {}

    monkeypatch.setattr(ev, "generate", generate)
    args = SimpleNamespace(base_url="", fast="f", deep="d", num_ctx=1, max_steps=3, governed=True)
    for name in ev.PERSISTENT_ARMS:
        prompts.clear()
        row, _ = asyncio.run(ev.run_case(name, case, args, {}, lambda texts: [[1.0]] * len(texts), None))
        assert row["steps"] == row["deep_calls"] == row["lookups"] == 3
        assert row["goal_status"] == "budget_exhausted" and not row["answer"]
        assert "prefer checking" not in prompts[0]
        assert ("prefer checking" in prompts[1]) == (name == "persistent_adaptive")
    assert row["unique_reports"] == 1


def test_anomaly_reaches_incident_prompt(monkeypatch):
    prompts = []

    def generate(base_url, model, prompt, *args):
        prompts.append(prompt)
        return {}, {}

    monkeypatch.setattr(ev, "generate", generate)
    model = ev.Diagnoser(SimpleNamespace(base_url="", num_ctx=1), "d", [], reason=True, plain=True)
    context = SimpleNamespace(task="check", state=ev.CognitiveRuntimeState(), observations=(),
                              metadata={"anticipation": {"anomalous": True}})
    asyncio.run(model.propose(context))
    assert "Recheck the dependencies" in prompts[0]


def test_deep_low_gain_arms_keep_retry_delay_and_check_evidence_separately(monkeypatch):
    case = ev.build_cases(2, 1)[0]
    args = SimpleNamespace(base_url="", fast="f", deep="d", num_ctx=1, max_steps=3, governed=True)
    calls = []

    def generate(base_url, model, prompt, *args):
        calls.append(model)
        if len(calls) == 3:
            return {"answer": case["expected"]}, {}
        return {"lookup": "unknown component", "expected_information_gain": 0.0}, {}

    monkeypatch.setattr(ev, "generate", generate)
    for name in ev.SEEKER_ARMS:
        calls.clear()
        row, _ = asyncio.run(ev.run_case(name, case, args, {}, lambda texts: [[1.0]] * len(texts), None))
        assert calls == ["d"] * 3
        assert row["lookups"] == 1
        assert row["rejections"] == int(name.endswith("_checked"))
        assert row["answer"] == ("" if name.endswith("_checked") else case["expected"])


def recorded_run(arm, seed=1):
    return {"arm": arm, "seed": seed, "rows": [
        {"id": f"{seed}-{index}", "shape": "direct", "expected": "x", "answer": answer,
         "correct": answer == "x", "fast_calls": 1, "deep_calls": 2, "seconds": 0.5}
        for index, answer in enumerate(("x", "y", ""))
    ]}


@pytest.mark.parametrize("change", [
    {"id": "1-1"}, {"id": "other"}, {"shape": "stale"}, {"expected": "z"}, {"correct": False},
])
def test_summary_rejects_invalid_cases(change):
    candidate = recorded_run("full")
    candidate["rows"][0].update(change)
    with pytest.raises(ValueError):
        ev.summarize([recorded_run("plain_deep"), candidate])


def test_summary_reports_partial_seed_coverage_and_paired_costs():
    candidate = recorded_run("full")
    candidate["rows"].reverse()
    candidate["rows"][0].update(answer="x", correct=True)
    runs = [recorded_run("plain_deep"), candidate, recorded_run("full", 2)]
    report = ev.evaluation_report({}, runs)
    assert report["split"] == "development"
    baseline, arm = report["summary"]
    assert baseline["no_answer"] == baseline["wrong_answers"] == 1
    assert arm["cases"] == 6 and arm["calls"] == 18 and arm["seconds"] == 3
    paired = arm["vs_baseline"]
    assert paired["paired_cases"] == 3 and paired["paired_seeds"] == [1]
    assert paired["arm_only_seeds"] == [2] and paired["baseline_only_seeds"] == []
    assert paired["wins"] == 1 and paired["losses"] == 0
    assert paired["arm_metrics"]["calls"] == 9 and paired["arm_metrics"]["seconds"] == 1.5
    assert paired["baseline_metrics"]["no_answer"] == 1


def test_summary_separates_splits_and_exposes_disjoint_seeds():
    baseline = recorded_run("plain_deep", 101)
    report = ev.evaluation_report({}, [baseline, recorded_run("full", 102)])
    assert report["split"] == "held_out"
    reference, candidate = report["summary"]
    assert reference["missing_seeds"] == [102] and candidate["missing_seeds"] == [101]
    assert candidate["comparison_unavailable"] == "no shared seeds"
    assert "vs_baseline" not in candidate
    with pytest.raises(ValueError, match="development"):
        ev.summarize([baseline, recorded_run("full", 99)])
    with pytest.raises(ValueError, match="duplicate run"):
        ev.summarize([baseline, baseline])
    with pytest.raises(ValueError, match="duplicate case"):
        ev.summarize([baseline, dict(baseline, seed=102)])


def test_summary_requires_complete_matching_suites():
    baseline = recorded_run("plain_deep")
    candidate = recorded_run("full")
    candidate["rows"][1]["expected"] = "other"
    with pytest.raises(ValueError, match="mismatched"):
        ev.summarize([baseline, candidate])
    candidate["rows"].pop(1)
    with pytest.raises(ValueError, match="mismatched"):
        ev.summarize([baseline, candidate])
    with pytest.raises(ValueError, match="incomplete"):
        ev.evaluation_report({"per_shape": 1}, [baseline])


def test_resume_rejects_mixed_seeds_before_model_setup(monkeypatch, capsys):
    config = {"base_url": "http://localhost:11434", "fast": "qwen2.5:0.5b", "deep": "qwen2.5:3b",
              "num_ctx": 4096, "per_shape": 10, "max_steps": 5}
    checkpoint = json.dumps({"config": config, "runs": [recorded_run("plain_deep")]})
    monkeypatch.setattr(sys, "argv", ["evaluation", "--out", "in-memory"])
    monkeypatch.setattr(ev, "os", SimpleNamespace(path=SimpleNamespace(exists=lambda path: True)))
    monkeypatch.setattr(ev, "open", lambda path: StringIO(checkpoint), raising=False)
    monkeypatch.setattr(ev, "prepare_model", lambda *args: pytest.fail("unexpected model setup"))
    with pytest.raises(SystemExit) as error:
        asyncio.run(ev.main())
    assert error.value.code == 2 and "development" in capsys.readouterr().err


def test_summary_pairs_each_arm_with_the_baseline():
    def run(arm, results):
        return {"arm": arm, "seed": 1, "rows": [
            {"id": str(i), "shape": "direct", "answer": "x", "correct": ok,
             "fast_calls": 0, "deep_calls": 1, "seconds": 1.0}
            for i, ok in enumerate(results)
        ]}

    baseline, better = ev.summarize([run("plain_deep", [False] * 20), run("full", [True] * 20)])

    assert "vs_baseline" not in baseline
    assert better["vs_baseline"]["difference"] == (1.0, 1.0, 1.0)
    assert better["vs_baseline"]["p_holm"] < 0.001

    report = ev.evaluation_report({}, [run("retrieval_deep", [False] * 20),
                                       run("persistent_adaptive", [True] * 20)])
    assert report["baseline"] == "retrieval_deep"
    assert report["summary"][1]["vs_baseline"] == better["vs_baseline"]


def test_diagnosis_variants_run_and_keep_held_out_seeds_out(monkeypatch):
    from experiments.cognitive_allocation import run_diagnosis as diag

    case = ev.build_cases(1, 1)[0]
    models = []

    def generate(base_url, model, prompt, *args):
        models.append(model)
        parts = [l.split()[-1].rstrip(".") for l in case["records"]
                 if l.startswith(f"The {case['service']} service depends")]
        if model == "f":
            return {"answer": case["expected"]}, {}
        if f"{case['expected']}: UNHEALTHY" in prompt:
            return {"answer": case["expected"]}, {}
        return {"lookup": " ".join(parts), "expected_information_gain": 0.1}, {}

    monkeypatch.setattr(ev, "generate", generate)
    args = SimpleNamespace(base_url="", fast="f", deep="d", num_ctx=1, max_steps=5)
    embed = lambda texts: [[1.0]] * len(texts)

    base, overrides = diag.VARIANTS["fast_never_answers_eager_seeker"]
    row, _ = asyncio.run(ev.run_case(base, case, args, {}, embed, None, overrides()))

    # The fast model's ready answer is never accepted; a lookup comes first.
    assert row["correct"] and row["lookups"] >= 1 and row["depths"][-1] == "deep"

    base, overrides = diag.VARIANTS["short_circuit_eager_seeker"]
    cheaper, _ = asyncio.run(ev.run_case(base, case, args, {}, embed, None, overrides()))
    assert cheaper["answer"] == row["answer"] and cheaper["depths"] == row["depths"]
    assert cheaper["fast_calls"] * 2 == row["fast_calls"]

    for name, expected_lookups in (("fast_never_answers_low_gain", 1),
                                   ("fast_never_answers_short_retry", 0),
                                   ("always_deep_eager_seeker", 1)):
        base, overrides = diag.VARIANTS[name]
        row, _ = asyncio.run(ev.run_case(base, case, args, {}, embed, None, overrides()))
        assert row["lookups"] == expected_lookups, name
        assert row["correct"] == bool(expected_lookups)
        assert (row["fast_calls"] == 0) == (name == "always_deep_eager_seeker")
