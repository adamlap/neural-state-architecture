from __future__ import annotations

from experiments.temporal_attention_budget import run_experiment


def test_event_driven_and_periodic_arms_have_identical_update_budgets() -> None:
    report = run_experiment(seeds=[7, 17], gaps=[2, 8], trials_per_seed=12)
    results = {
        (item["gap"], item["condition"]): item
        for item in report["results"]
    }

    for gap in (2, 8):
        event = results[(gap, "event_driven_attention")]
        periodic = results[(gap, "periodic_attention")]
        assert event["trials"] == periodic["trials"]
        assert event["mean_local_observation_updates"] == periodic["mean_local_observation_updates"]
        assert event["mean_governed_global_updates"] == periodic["mean_governed_global_updates"] == 1.0
        assert event["accuracy"] == 1.0


def test_experiment_is_reproducible_except_for_wall_clock_latency() -> None:
    first = run_experiment(seeds=[37], gaps=[3], trials_per_seed=10)
    second = run_experiment(seeds=[37], gaps=[3], trials_per_seed=10)

    def stable_projection(report):
        return [
            {
                key: value
                for key, value in row.items()
                if key != "mean_latency_ms"
            }
            for row in report["results"]
        ]

    assert stable_projection(first) == stable_projection(second)


def test_probe_baseline_has_no_direct_access_to_cue_label() -> None:
    report = run_experiment(seeds=[7, 17, 37], gaps=[2], trials_per_seed=100)
    stateless = next(
        item for item in report["results"]
        if item["condition"] == "stateless_probe"
    )
    event_driven = next(
        item for item in report["results"]
        if item["condition"] == "event_driven_attention"
    )
    assert 0.25 <= stateless["accuracy"] <= 0.75
    assert event_driven["accuracy"] == 1.0

def test_high_noise_sweep_respects_signal_salience_contract() -> None:
    report = run_experiment(
        seeds=[101],
        gaps=[2, 8],
        trials_per_seed=8,
        distractor_noise=1.2,
    )
    results = {
        (item["gap"], item["condition"]): item
        for item in report["results"]
    }
    for gap in (2, 8):
        event = results[(gap, "event_driven_attention")]
        periodic = results[(gap, "periodic_attention")]
        assert event["mean_local_observation_updates"] == periodic["mean_local_observation_updates"]
        assert event["mean_governed_global_updates"] == periodic["mean_governed_global_updates"] == 1.0

