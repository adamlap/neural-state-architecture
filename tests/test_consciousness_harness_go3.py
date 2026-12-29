import json

import pytest

from nsa.cognition.substrate import CognitiveSwitches
from research.consciousness_harness import (
    ConsciousnessResearchHarness,
    ExperimentConfig,
    paired_effect,
    reproducibility_record,
)


def test_theory_cell_is_deterministic():
    h=ConsciousnessResearchHarness(); c=ExperimentConfig(theory="gwt",steps=5); obs=[1.,1.,2.,2.,1.]
    assert h.run_cell(c,obs)==h.run_cell(c,obs)


def test_forecast_selection_never_uses_future_observations():
    from research.feedback_evaluation import evaluate, route_forecasts

    def forecast(last):
        values = [0.0, 0.5, 0.9, last]
        arms = {"feedback": evaluate(values, CognitiveSwitches()),
                "no_feedback": evaluate(values, CognitiveSwitches(recurrence=False))}
        row = route_forecasts(arms, values)["trajectory"][-1]
        return row["choice"], row["forecast"]

    assert forecast(0.0) == forecast(1.0)


def test_feedback_experiment_matches_inputs_and_controls():
    from research.feedback_evaluation import experiment

    for scenario in experiment((1, 2)).values():
        for run in scenario["runs"]:
            arms = run["arms"]
            assert arms["no_feedback"]["trajectory"] == arms["silent_workspace"]["trajectory"]
            assert len(run["routing"]["trajectory"]) == 127

def test_ablation_matrix_has_full_and_single_controls():
    m=ConsciousnessResearchHarness.ablation_matrix(ExperimentConfig())
    assert len(m)==6 and m[0].switches==CognitiveSwitches() and not m[1].switches.workspace and not m[2].switches.recurrence and not m[3].switches.predictive_processing and not m[4].switches.self_model and not m[5].switches.integration

def test_paired_effect():
    r=paired_effect([1,2,3,4],[2,3,4,5]); assert r["mean_difference"]==1.0 and r["n"]==4.0

def test_reproducibility_record():
    r=ConsciousnessResearchHarness().run_cell(ExperimentConfig(theory="higher_order",steps=2),[0.,1.]); x=reproducibility_record(r)
    assert x["theory"]=="higher_order" and "self_model" in x["mechanisms"] and len(x["trajectory"])==2
    assert json.loads(json.dumps(x))["config"]["switches"]["self_model"]


def test_runtime_rejects_mislabeled_control_before_observing():
    from types import SimpleNamespace

    from nsa.cognition.substrate import CognitiveState, CognitiveSubstrate

    runtime = SimpleNamespace(cognitive=CognitiveSubstrate(), cognitive_state=CognitiveState())
    control = ExperimentConfig(switches=CognitiveSwitches(recurrence=False))
    with pytest.raises(ValueError, match="switches"):
        ConsciousnessResearchHarness().run_runtime(runtime, control, [1.0])
    with pytest.raises(ValueError, match="embodiment"):
        ConsciousnessResearchHarness().run_runtime(runtime, ExperimentConfig(embodied=True), [1.0])
