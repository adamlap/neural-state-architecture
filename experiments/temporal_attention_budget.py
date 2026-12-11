"""Controlled temporal cue-retention and attention-budget experiment.

This is a narrow synthetic systems benchmark, not a general cognition test.
Each trial contains one labelled cue at a random temporal position, noisy
distractors, and a final probe whose value is independent of the cue label.
Event-driven and periodic conditions process the same observations and each
apply exactly one governed global-state update; only the selected event differs.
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
from nsa.sensory.dynamics import PredictiveRegion, TrailingField
from nsa.sensory.runtime import SensoryRuntime
from nsa.sensory.signals import Modality, NeuralSignal


CONDITIONS = ("stateless_probe", "region_temporal", "event_driven_attention", "periodic_attention")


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


def _signals(
    values: list[float],
    *,
    selection: str,
) -> list[NeuralSignal]:
    result = []
    for index, value in enumerate(values):
        if selection == "event":
            # Salience is computed from the observable signal magnitude. The
            # selector is not given the hidden cue index or the cue label.
            salience = min(1.0, abs(value))
        elif selection == "periodic":
            periodic_index = min(3, len(values) - 1)
            salience = 1.0 if index == periodic_index else 0.1
        else:
            salience = 0.5
        result.append(NeuralSignal(
            source="temporal-cue-stream",
            modality=Modality.INTERNAL,
            values=(value,),
            timestamp=float(index),
            confidence=1.0,
            salience=salience,
            sequence=index,
            metadata={"event_index": index},
        ))
    return result


def _run_attention_condition(
    values: list[float],
    cue_index: int,
    *,
    selection: str,
    field_time_constant: float,
) -> tuple[int, int, int]:
    """Run the canonical sensory -> attention -> proposal -> governed CCE path."""
    state = PersistentCognitiveState(1, decay=0.0, learning_rate=0.5)
    bus = NeuralEventBus(default_capacity=max(8, len(values)))
    subscription = bus.subscribe(capacity=max(8, len(values)))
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
        time_constant=field_time_constant,
    )
    batch = sensory.process_batch(_signals(values, selection=selection))
    selected = [
        int(item.candidate.signal.metadata["event_index"])
        for item in batch.attention
        if item.selected
    ]
    if len(selected) != 1 or len(batch.proposals) != 1:
        raise RuntimeError("attention condition must emit exactly one selected proposal")

    # Calibrate the bridge's fixed signed-hash orientation with a label-free
    # +1 reference. Without this, an arbitrary hash sign could invert the
    # classifier even when the selected cue is perfectly retained.
    reference = NeuralSignal(
        source="temporal-cue-stream",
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
    bridge_polarity = _sign(bridge.propose(reference_result).working_delta[0])

    feedback = GovernedCognitiveFeedback(state, max_norm=0.25)
    feedback.apply(batch.proposals[0], dt=0.1)
    if selection == "event":
        # Magnitude salience is a heuristic, not an oracle: at high noise a
        # distractor may legitimately outrank the cue. Assert the implemented
        # policy, not the hidden cue position.
        expected_index = max(range(len(values)), key=lambda index: min(1.0, abs(values[index])))
    else:
        expected_index = min(3, len(values) - 1)
    if selected[0] != expected_index:
        raise RuntimeError(f"{selection} selector chose {selected[0]}, expected policy index {expected_index}")
    decoded = float(state.snapshot().working[0].item()) * bridge_polarity
    return _sign(decoded), len(batch.observations), len(batch.proposals)


def run_experiment(
    *,
    seeds: list[int] | tuple[int, ...] = (7,  17, 37),
    gaps: list[int] | tuple[int, ...] = (2, 8, 24),
    trials_per_seed: int = 100,
    distractor_noise: float = 0.2,
    field_time_constant: float = 12.0,
) -> dict[str, Any]:
    if not seeds or not gaps or trials_per_seed < 1:
        raise ValueError("seeds and gaps must be non-empty; trials_per_seed must be >= 1")
    if any(gap < 1 for gap in gaps):
        raise ValueError("every gap must be >= 1")
    if distractor_noise < 0.0 or field_time_constant <= 0.0:
        raise ValueError("noise must be >= 0 and field_time_constant must be > 0")

    rows: dict[tuple[int, str], list[dict[str, float | int]]] = defaultdict(list)
    for seed in seeds:
        rng = random.Random(seed)
        for gap in gaps:
            event_count = gap + 2  # cue/distractors plus an independent final probe
            for _ in range(trials_per_seed):
                label = 1 if rng.random() >= 0.5 else -1
                cue_index = rng.randrange(event_count - 1)
                values = [rng.uniform(-distractor_noise, distractor_noise) for _ in range(event_count)]
                values[cue_index] = float(label)
                # The probe is independent of the cue and cannot reveal the label.
                values[-1] = rng.uniform(-distractor_noise, distractor_noise)

                predictions: dict[str, int] = {}
                timings: dict[str, float] = {}
                budgets: dict[str, tuple[int, int]] = {}

                started = time.perf_counter()
                predictions["stateless_probe"] = _sign(values[-1])
                timings["stateless_probe"] = (time.perf_counter() - started) * 1000.0
                budgets["stateless_probe"] = (1, 0)

                started = time.perf_counter()
                # Region-only condition uses the same fixed temporal filter as
                # the operating sensory runtime; the predictor is retained as
                # an explicit baseline component, not used as a semantic decoder.
                local_field = TrailingField(1, time_constant=field_time_constant)
                local_predictor = PredictiveRegion(1)
                for value in values:
                    local_predictor.observe((value,), dt=1.0)
                    local_field.update((value,), dt=1.0)
                predictions["region_temporal"] = _sign(local_field.snapshot().values[0])
                timings["region_temporal"] = (time.perf_counter() - started) * 1000.0
                budgets["region_temporal"] = (len(values), 0)

                for condition, selection in (
                    ("event_driven_attention", "event"),
                    ("periodic_attention", "periodic"),
                ):
                    started = time.perf_counter()
                    prediction, processed, global_updates = _run_attention_condition(
                        values, cue_index, selection=selection,
                        field_time_constant=field_time_constant,
                    )
                    predictions[condition] = prediction
                    timings[condition] = (time.perf_counter() - started) * 1000.0
                    budgets[condition] = (processed, global_updates)

                for condition in CONDITIONS:
                    local_updates, global_updates = budgets[condition]
                    rows[(gap, condition)].append({
                        "correct": int(predictions[condition] == label),
                        "latency_ms": timings[condition],
                        "local_updates": local_updates,
                        "global_updates": global_updates,
                    })

    summaries = []
    for gap in gaps:
        for condition in CONDITIONS:
            samples = rows[(gap, condition)]
            correct = sum(int(item["correct"]) for item in samples)
            low, high = _wilson(correct, len(samples))
            summaries.append({
                "gap": gap,
                "condition": condition,
                "trials": len(samples),
                "accuracy": correct / len(samples),
                "accuracy_wilson_95": [low, high],
                "mean_latency_ms": statistics.mean(float(item["latency_ms"]) for item in samples),
                "mean_local_observation_updates": statistics.mean(int(item["local_updates"]) for item in samples),
                "mean_governed_global_updates": statistics.mean(int(item["global_updates"]) for item in samples),
            })

    # The event-driven and periodic arms must consume exactly the same per-trial
    # local-observation and global-update budgets.
    for gap in gaps:
        event_rows = rows[(gap, "event_driven_attention")]
        periodic_rows = rows[(gap, "periodic_attention")]
        if len(event_rows) != len(periodic_rows):
            raise AssertionError("budget arms have unequal trial counts")
        for event, periodic in zip(event_rows, periodic_rows):
            if (event["local_updates"], event["global_updates"]) != (
                periodic["local_updates"], periodic["global_updates"]
            ):
                raise AssertionError("event-driven and periodic arms have unequal update budgets")

    return {
        "experiment": "NSA temporal cue retention and matched attention-update budget",
        "version": 1,
        "scientific_scope": (
            "Synthetic temporal cue-retention benchmark only. It tests whether salience-based "
            "selection of one global update beats a fixed periodic update under identical "
            "observation and global-update counts. It is not a general intelligence or "
            "semantic-understanding benchmark."
        ),
        "task": {
            "label": "sign of one cue inserted at a random position before the final probe",
            "cue_values": [-1.0, 1.0],
            "distractor_distribution": f"Uniform(-{distractor_noise}, {distractor_noise})",
            "probe": "independent noise; contains no cue label information",
            "gaps": list(gaps),
            "trials_per_seed": trials_per_seed,
            "seeds": list(seeds),
            "field_time_constant": field_time_constant,
        },
        "budget_contract": {
            "event_driven_vs_periodic": "identical observations processed and exactly one governed global update per trial",
            "periodic_policy": "allocate the single global update to the first fixed four-event sampling tick (index 3; final available event for shorter sequences)",
            "event_driven_policy": "allocate the single global update to the highest-magnitude observable event; cue index and label are not supplied to the selector",
            "limitations": "latency is measured on the same host but is not a hardware-independent compute measure",
        },
        "results": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 37])
    parser.add_argument("--gaps", nargs="+", type=int, default=[2, 8, 24])
    parser.add_argument("--trials-per-seed", type=int, default=100)
    parser.add_argument("--distractor-noise", type=float, default=0.2)
    parser.add_argument("--field-time-constant", type=float, default=12.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_experiment(
        seeds=args.seeds,
        gaps=args.gaps,
        trials_per_seed=args.trials_per_seed,
        distractor_noise=args.distractor_noise,
        field_time_constant=args.field_time_constant,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
