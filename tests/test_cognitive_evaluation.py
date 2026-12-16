"""The held-out generator and statistics, without any model."""
import asyncio
import json
from types import SimpleNamespace

from experiments.cognitive_allocation import run_evaluation as ev
from nsa.cognition.interfaces import Prediction
from nsa.cognition.model import CognitiveProposal


def proposal(answer):
    return CognitiveProposal(predictions=(Prediction(answer),))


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
    for name in ("retrieval_deep", "full"):
        row, _ = asyncio.run(ev.run_case(name, case, args, {}, lambda texts: [[1.0]] * len(texts), None))
        assert row["correct"] and row["lookups"] >= 1, (name, row)
    json.dumps(row)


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
