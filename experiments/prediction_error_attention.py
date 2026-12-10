"""Prediction-error attention under a matched global-update budget.

The task is a controlled change-point detection experiment. Every observation
has identical absolute magnitude. A stream begins at a randomly chosen sign
(+1 or -1), then flips sign once at a hidden random position and stays there.
The flip direction is the label. Prediction-error attention should select the
change point; magnitude-only attention cannot distinguish any event.

This tests the existing constant-velocity predictor and governed CCE path. It
does not test learned prediction, semantic understanding, or general cognition.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict
from math import sqrt
from pathlib import Path
from typing import Any

from nsa.runtime.cce_governed_feedback import GovernedCognitiveFeedback
from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.sensory.attention import AttentionCandidate, AttentionResult, SalienceCompetition
from nsa.sensory.bus import NeuralEventBus
from nsa.sensory.cce_bridge import SensoryCCEProposalBridge
from nsa.sensory.runtime import SensoryRuntime
from nsa.sensory.signals import Modality, NeuralSignal


CONDITIONS = (
    "prediction_error_attention",
    "periodic_attention",
    "random_attention",
    "magnitude_attention",
)


def _sign(value: float) -> int:
    return 1 if value >= 0.0 else -1


def _wilson(successes: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    z = 1.96
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * sqrt((p * (1.0 - p) / total) + (z * z / (4.0 * total * total))) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _make_signals(
    values: list[float],
    *,
    selection: str,
    random_priorities: list[float],
) -> list[NeuralSignal]:
    periodic_index = min(3, len(values) - 1)
    signals = []
    for index, value in enumerate(values):
        if selection == "periodic":
            salience = 1.0 if index == periodic_index else 0.0
        elif selection == "random":
            salience = random_priorities[index]
        else:
            # All observations have |value| == 1, so this policy ties and
            # stable ordering selects the earliest event.
            salience = min(1.0, abs(value))
        signals.append(NeuralSignal(
            source="prediction-error-change-point",
            modality=Modality.INTERNAL,
            values=(value,),
            timestamp=float(index),
            confidence=1.0,
            salience=salience,
            sequence=index,
            metadata={"event_index": index},
        ))
    return signals


def _run_condition(
    values: list[float],
    *,
    selection: str,
    random_priorities: list[float],
) -> tuple[int, int, int, int]:
    state = PersistentCognitiveState(1, decay=0.0, learning_rate=0.5)
    bus = NeuralEventBus(default_capacity=max(8, len(values)))
    subscription = bus.subscribe(capacity=max(8, len(values)))

    if selection == "prediction_error":
        attention = SalienceCompetition(
            capacity=1,
            salience_weight=0.0,
            prediction_weight=1.0,
            goal_weight=0.0,
            novelty_weight=0.0,
        )
    else:
        attention = SalienceCompetition(
            capacity=1,
            salience_weight=1.0,
            prediction_weight=0.0,
            goal_weight=0.0,
            novelty_weight=0.0,
        )

    bridge = SensoryCCEProposalBridge(1)
    sensory = SensoryRuntime(
        subscription,
        attention=attention,
        cce_bridge=bridge,
        time_constant=12.0,
    )
    batch = sensory.process_batch(_make_signals(
        values,
        selection=selection,
        random_priorities=random_priorities,
    ))
    selected = [
        int(item.candidate.signal.metadata["event_index"])
        for item in batch.attention
        if item.selected
    ]
    if len(selected) != 1 or len(batch.proposals) != 1:
        raise RuntimeError("each condition must select exactly one event and emit one proposal")

    # Calibrate the fixed signed-hash bridge orientation without using the
    # trial label or cue location.
    reference = NeuralSignal(
        source="prediction-error-change-point",
        modality=Modality.INTERNAL,
        values=(1.0,),
        timestamp=-1.0,
        confidence=1.0,
        salience=1.0,
    )
    reference_result = AttentionResult(
        candidate=AttentionCandidate(reference),
        score=1.0,
        rank=1,
        selected=True,
    )
    polarity = _sign(bridge.propose(reference_result).working_delta[0])

    feedback = GovernedCognitiveFeedback(state, max_norm=0.25)
    feedback.apply(batch.proposals[0], dt=0.1)
    decoded_label = _sign(float(state.snapshot().working[0].item()) * polarity)
    return (
        selected[0],
        decoded_label,
        len(batch.observations),
        len(batch.proposals),
    )


def run_experiment(
    *,
    seeds: list[int] | tuple[int, ...] = (13, 29, 47),
    gaps: list[int] | tuple[int, ...] = (4, 12, 24),
    trials_per_seed: int = 100,
    cue_mode: str = "step",
) -> dict[str, Any]:
    if not seeds or not gaps or trials_per_seed < 1:
        raise ValueError("seeds and gaps must be non-empty; trials_per_seed must be >= 1")
    if any(gap < 2 for gap in gaps):
        raise ValueError("every gap must be >= 2 so the cue is interior")
    if cue_mode not in {"step", "transient"}:
        raise ValueError("cue_mode must be step or transient")

    rows: dict[tuple[int, str], list[dict[str, float | int]]] = defaultdict(list)
    for seed in seeds:
        data_rng = random.Random(seed)
        for gap in gaps:
            event_count = gap + 2
            for trial_index in range(trials_per_seed):
                baseline_sign = 1 if data_rng.random() >= 0.5 else -1
                cue_index = data_rng.randrange(1, event_count - 1)
                label = -baseline_sign
                values = [float(baseline_sign)] * event_count
                if cue_mode == "step":
                    for index in range(cue_index, event_count):
                        values[index] = float(label)
                else:
                    values[cue_index] = float(label)

                # Independent RNG stream: random allocation is not coupled to
                # label, cue position, or data-generation draw order.
                priority_seed = (seed * 1_000_003 + gap * 10_007 + trial_index) ^ 0x5EED5EED
                priority_rng = random.Random(priority_seed)
                random_priorities = [priority_rng.random() for _ in values]

                for condition in CONDITIONS:
                    started = time.perf_counter()
                    selection = {
                        "prediction_error_attention": "prediction_error",
                        "periodic_attention": "periodic",
                        "random_attention": "random",
                        "magnitude_attention": "magnitude",
                    }[condition]
                    selected_index, decoded, processed, updates = _run_condition(
                        values,
                        selection=selection,
                        random_priorities=random_priorities,
                    )
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    rows[(gap, condition)].append({
                        "selected_cue": int(selected_index == cue_index),
                        "selected_offset": int(cue_mode == "transient" and selected_index == cue_index + 1),
                        "decoded_correct": int(decoded == label),
                        "latency_ms": latency_ms,
                        "local_updates": processed,
                        "global_updates": updates,
                    })

    summaries = []
    for gap in gaps:
        for condition in CONDITIONS:
            samples = rows[(gap, condition)]
            selected = sum(int(item["selected_cue"]) for item in samples)
            decoded = sum(int(item["decoded_correct"]) for item in samples)
            offsets = sum(int(item["selected_offset"]) for item in samples)
            low, high = _wilson(selected, len(samples))
            summaries.append({
                "gap": gap,
                "condition": condition,
                "trials": len(samples),
                "cue_selection_rate": selected / len(samples),
                "offset_selection_rate": offsets / len(samples),
                "cue_selection_wilson_95": [low, high],
                "decoded_label_accuracy": decoded / len(samples),
                "mean_latency_ms": statistics.mean(float(item["latency_ms"]) for item in samples),
                "mean_local_observation_updates": statistics.mean(int(item["local_updates"]) for item in samples),
                "mean_governed_global_updates": statistics.mean(int(item["global_updates"]) for item in samples),
            })

    for gap in gaps:
        arms = [rows[(gap, condition)] for condition in CONDITIONS]
        for trial_rows in zip(*arms):
            budgets = {
                (int(row["local_updates"]), int(row["global_updates"]))
                for row in trial_rows
            }
            if len(budgets) != 1 or next(iter(budgets))[1] != 1:
                raise AssertionError("all attention conditions must have identical budgets and one global update")

    paired_comparisons = []
    for gap in gaps:
        prediction_rows = rows[(gap, "prediction_error_attention")]
        for control in ("periodic_attention", "random_attention", "magnitude_attention"):
            control_rows = rows[(gap, control)]
            if len(prediction_rows) != len(control_rows):
                raise AssertionError("paired attention conditions have unequal trial counts")
            cue_counts = {
                "prediction_error_only": 0,
                "control_only": 0,
                "both_correct": 0,
                "both_incorrect": 0,
            }
            decode_counts = {
                "prediction_error_only": 0,
                "control_only": 0,
                "both_correct": 0,
                "both_incorrect": 0,
            }
            for prediction_row, control_row in zip(prediction_rows, control_rows):
                for key, field in (("cue", "selected_cue"), ("decode", "decoded_correct")):
                    counts = cue_counts if key == "cue" else decode_counts
                    prediction_correct = bool(prediction_row[field])
                    control_correct = bool(control_row[field])
                    if prediction_correct and control_correct:
                        counts["both_correct"] += 1
                    elif prediction_correct:
                        counts["prediction_error_only"] += 1
                    elif control_correct:
                        counts["control_only"] += 1
                    else:
                        counts["both_incorrect"] += 1
            paired_comparisons.append({
                "gap": gap,
                "comparison": f"prediction_error_vs_{control}",
                "trials": len(prediction_rows),
                "cue_selection": cue_counts,
                "decoded_label": decode_counts,
            })

    return {
        "experiment": "NSA prediction-error attention on equal-magnitude temporal change points",
        "version": 1,
        "scientific_scope": (
            "Synthetic change-point selection benchmark for the existing constant-velocity "
            "predictor and governed CCE path. Not a learned predictor, semantic-understanding "
            "test, or general-intelligence benchmark."
        ),
        "task": {
            "label": (
                "sign of the transient pulse"
                if cue_mode == "transient"
                else "sign after a single hidden persistent sign-flip change point"
            ),
            "cue_mode": cue_mode,
            "stream": (
                "constant sign, then one sign flip held through the end"
                if cue_mode == "step"
                else "constant sign with one opposite-sign pulse at a random interior index, then immediate return"
            ),
            "cue_index": "uniform random interior index; never supplied to attention",
            "cue_label": "post-change sign; never supplied to attention",
            "observation_magnitude": "exactly 1.0 for every event; magnitude alone is non-informative",
            "gaps": list(gaps),
            "trials_per_seed": trials_per_seed,
            "seeds": list(seeds),
        },
        "budget_contract": {
            "all_conditions": "identical observations and exactly one governed global update per trial",
            "prediction_error_policy": "select highest existing PredictiveRegion error-derived candidate score",
            "periodic_policy": "select fixed event index 3 (or final event if shorter)",
            "random_policy": "select by independent per-event random priorities",
            "magnitude_policy": "select highest absolute signal magnitude; all events tie, stable ordering chooses first",
            "limitations": "host latency is descriptive; constant-velocity prediction error is a transparent hand-designed baseline",
        },
        "results": summaries,
        "paired_comparisons": paired_comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 29, 47])
    parser.add_argument("--gaps", nargs="+", type=int, default=[4, 12, 24])
    parser.add_argument("--trials-per-seed", type=int, default=100)
    parser.add_argument("--cue-mode", choices=["step", "transient"], default="step")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_experiment(
        seeds=args.seeds,
        gaps=args.gaps,
        trials_per_seed=args.trials_per_seed,
        cue_mode=args.cue_mode,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
