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
    assert report["task"]["goal_prior"]["base_target_source_relevance"] == 1.0
    assert report["task"]["goal_prior"]["base_distractor_source_relevance"] == 0.0
    assert report["task"]["goal_prior"]["noise_std"] == 0.0



def test_goal_prior_contrast_exposes_ambiguous_and_misleading_context() -> None:
    correct = run_experiment(
        seeds=[401], gaps=[6], trials_per_seed=20, goal_prior_contrast=1.0
    )
    ambiguous = run_experiment(
        seeds=[401], gaps=[6], trials_per_seed=20, goal_prior_contrast=0.0
    )
    misleading = run_experiment(
        seeds=[401], gaps=[6], trials_per_seed=20, goal_prior_contrast=-1.0
    )

    def conditioned(report):
        return next(
            row for row in report["results"]
            if row["condition"] == "goal_conditioned_prediction_error"
        )

    assert conditioned(correct)["target_cue_selection_rate"] == 1.0
    assert conditioned(ambiguous)["target_cue_selection_rate"] == 0.0
    assert conditioned(ambiguous)["distractor_offset_selection_rate"] > 0.9
    assert conditioned(misleading)["target_cue_selection_rate"] == 0.0
    assert conditioned(misleading)["distractor_offset_selection_rate"] > 0.9


def test_goal_prior_contrast_is_validated() -> None:
    import pytest

    with pytest.raises(ValueError, match="between -1 and 1"):
        run_experiment(seeds=[1], gaps=[6], trials_per_seed=1, goal_prior_contrast=1.1)



def test_trial_varying_prior_noise_is_reproducible_and_measured() -> None:
    first = run_experiment(
        seeds=[503, 509], gaps=[6, 14], trials_per_seed=30,
        goal_prior_noise_std=0.5,
    )
    second = run_experiment(
        seeds=[503, 509], gaps=[6, 14], trials_per_seed=30,
        goal_prior_noise_std=0.5,
    )

    def stable(report):
        return [
            {key: value for key, value in row.items() if key != "mean_latency_ms"}
            for row in report["results"]
        ]

    assert stable(first) == stable(second)
    rows = [
        row for row in first["results"]
        if row["condition"] == "goal_conditioned_prediction_error"
    ]
    assert all(0.0 < row["prior_correct_order_rate"] < 1.0 for row in rows)
    assert all(0.0 < row["target_cue_selection_rate"] < 1.0 for row in rows)
    assert all(row["mean_governed_global_updates"] == 1.0 for row in rows)


def test_zero_noise_preserves_the_original_correct_prior_result() -> None:
    report = run_experiment(
        seeds=[19, 31, 43], gaps=[6, 14], trials_per_seed=12,
        goal_prior_contrast=1.0, goal_prior_noise_std=0.0,
    )
    rows = [
        row for row in report["results"]
        if row["condition"] == "goal_conditioned_prediction_error"
    ]
    assert all(row["prior_correct_order_rate"] == 1.0 for row in rows)
    assert all(row["target_cue_selection_rate"] == 1.0 for row in rows)


def test_prior_noise_standard_deviation_is_validated() -> None:
    import pytest

    for value in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and >= 0"):
            run_experiment(
                seeds=[1], gaps=[6], trials_per_seed=1,
                goal_prior_noise_std=value,
            )
