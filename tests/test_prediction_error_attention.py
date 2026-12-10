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
