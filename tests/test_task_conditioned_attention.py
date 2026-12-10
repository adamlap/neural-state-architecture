from __future__ import annotations

from experiments.task_conditioned_attention import run_experiment


def test_goal_conditioned_prediction_error_ignores_transient_distractor() -> None:
    report = run_experiment(seeds=[19, 31, 43], gaps=[6, 14], trials_per_seed=20)
    rows = {
        (item["gap"], item["condition"]): item
        for item in report["results"]
    }
    for gap in (6, 14):
        conditioned = rows[(gap, "goal_conditioned_prediction_error")]
        assert conditioned["target_cue_selection_rate"] == 1.0
        assert conditioned["target_label_accuracy_unconditional"] == 1.0
        assert conditioned["distractor_offset_selection_rate"] == 0.0
        pure_error = rows[(gap, "prediction_error")]
        assert pure_error["distractor_offset_selection_rate"] > 0.9
        assert pure_error["target_cue_selection_rate"] == 0.0


def test_task_conditioned_benchmark_has_matched_update_budgets() -> None:
    report = run_experiment(seeds=[101], gaps=[6, 14], trials_per_seed=8)
    for gap in (6, 14):
        rows = [item for item in report["results"] if item["gap"] == gap]
        assert len(rows) == 6
        assert {item["mean_local_observation_updates"] for item in rows} == {2 * (gap + 2)}
        assert {item["mean_governed_global_updates"] for item in rows} == {1.0}


def test_task_context_does_not_supply_cue_position_or_label() -> None:
    report = run_experiment(seeds=[307], gaps=[6], trials_per_seed=10)
    assert report["task"]["cue_indices_and_labels"].endswith("never supplied to attention")
    assert report["task"]["goal_prior"] == "source-level relevance: target source=1, distractor source=0"
