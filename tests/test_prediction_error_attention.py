from __future__ import annotations

from experiments.prediction_error_attention import run_experiment


def test_prediction_error_selects_hidden_equal_magnitude_change_point() -> None:
    report = run_experiment(seeds=[13, 29, 47], gaps=[4, 12], trials_per_seed=20)
    results = {
        (item["gap"], item["condition"]): item
        for item in report["results"]
    }

    for gap in (4, 12):
        prediction = results[(gap, "prediction_error_attention")]
        magnitude = results[(gap, "magnitude_attention")]
        assert prediction["cue_selection_rate"] == 1.0
        assert prediction["decoded_label_accuracy"] == 1.0
        assert magnitude["cue_selection_rate"] == 0.0
        assert magnitude["decoded_label_accuracy"] == 0.0


def test_all_attention_conditions_have_identical_update_budgets() -> None:
    report = run_experiment(seeds=[101, 211], gaps=[4, 12, 24], trials_per_seed=8)
    for gap in (4, 12, 24):
        rows = [item for item in report["results"] if item["gap"] == gap]
        assert len(rows) == 4
        assert {item["mean_local_observation_updates"] for item in rows} == {gap + 2}
        assert {item["mean_governed_global_updates"] for item in rows} == {1.0}


def test_random_attention_is_reproducible_and_not_cue_conditioned() -> None:
    first = run_experiment(seeds=[307], gaps=[4, 12], trials_per_seed=40)
    second = run_experiment(seeds=[307], gaps=[4, 12], trials_per_seed=40)

    def projection(report):
        return [
            {
                key: value
                for key, value in row.items()
                if key != "mean_latency_ms"
            }
            for row in report["results"]
        ]

    assert projection(first) == projection(second)
    random_rows = [
        item for item in first["results"]
        if item["condition"] == "random_attention"
    ]
    assert all(0.0 < item["cue_selection_rate"] < 1.0 for item in random_rows)

def test_paired_comparisons_account_for_every_trial() -> None:
    report = run_experiment(seeds=[401, 409], gaps=[4, 12], trials_per_seed=10)
    comparisons = report["paired_comparisons"]
    assert len(comparisons) == 2 * 3
    for comparison in comparisons:
        for outcome in ("cue_selection", "decoded_label"):
            counts = comparison[outcome]
            assert sum(counts.values()) == comparison["trials"]
    magnitude = next(
        item for item in comparisons
        if item["gap"] == 4 and item["comparison"] == "prediction_error_vs_magnitude_attention"
    )
    assert magnitude["cue_selection"]["prediction_error_only"] == magnitude["trials"]
    assert magnitude["cue_selection"]["control_only"] == 0

def test_transient_cue_falsifies_constant_velocity_error_selection() -> None:
    report = run_experiment(
        seeds=[13, 29, 47],
        gaps=[4, 12],
        trials_per_seed=12,
        cue_mode="transient",
    )
    prediction_rows = [
        item for item in report["results"]
        if item["condition"] == "prediction_error_attention"
    ]
    assert len(prediction_rows) == 2
    # The return-to-baseline event has greater prediction error than the
    # transient cue onset under this constant-velocity update rule.
    assert all(item["cue_selection_rate"] == 0.0 for item in prediction_rows)
    assert all(item["offset_selection_rate"] == 1.0 for item in prediction_rows)
    assert all(item["decoded_label_accuracy"] == 0.0 for item in prediction_rows)
