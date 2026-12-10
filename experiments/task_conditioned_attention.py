"""Task-conditioned attention with a persistent target and transient distractor.

This benchmark asks whether an explicit task-relevance prior can prevent the
current prediction-error selector from spending its single global update on a
distractor's return-to-baseline offset. It uses the canonical SensoryRuntime,
source-local PredictiveRegion state, attention competition, CCE proposal bridge,
and governed feedback path. The task prior identifies the relevant source
channel only; cue positions and labels remain hidden from the selector.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict
from math import sqrt
from pathlib import Path
from typing import Any

from nsa.runtime.cce_governed_feedback import GovernedCognitiveFeedback
from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.sensory.attention import SalienceCompetition
from nsa.sensory.bus import NeuralEventBus
from nsa.sensory.cce_bridge import SensoryCCEProposalBridge
from nsa.sensory.runtime import SensoryRuntime
from nsa.sensory.signals import Modality, NeuralSignal

TARGET_SOURCE = "task-target"
DISTRACTOR_SOURCE = "task-distractor"
CONDITIONS = (
    "prediction_error",
    "goal_conditioned_prediction_error",
    "goal_only",
    "periodic",
    "random",
    "magnitude",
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
    margin = z * sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _signals(
    target_values: list[float],
    distractor_values: list[float],
    *,
    random_priorities: list[float],
    condition: str,
    goal_prior: tuple[float, float],
) -> list[NeuralSignal]:
    signals: list[NeuralSignal] = []
    ordinal = 0
    for index, (target, distractor) in enumerate(zip(target_values, distractor_values)):
        for source, value in ((TARGET_SOURCE, target), (DISTRACTOR_SOURCE, distractor)):
            if condition == "periodic":
                salience = 1.0 if ordinal == 3 else 0.0
            elif condition == "random":
                salience = random_priorities[ordinal]
            else:
                salience = 1.0
            signals.append(NeuralSignal(
                source=source,
                modality=Modality.INTERNAL,
                values=(value,),
                timestamp=float(index),
                confidence=1.0,
                salience=salience,
                sequence=ordinal,
                metadata={
                    "event_index": index,
                    "stream_ordinal": ordinal,
                    "goal_relevance": goal_prior[0] if source == TARGET_SOURCE else goal_prior[1],
                },
            ))
            ordinal += 1
    return signals


def _run_condition(
    target_values: list[float],
    distractor_values: list[float],
    *,
    condition: str,
    random_priorities: list[float],
    goal_prior: tuple[float, float],
    goal_weight: float,
) -> dict[str, int | float]:
    state = PersistentCognitiveState(1, decay=0.0, learning_rate=0.5)
    bus = NeuralEventBus(default_capacity=max(8, len(target_values) * 2))
    subscription = bus.subscribe(capacity=max(8, len(target_values) * 2))
    weights = {
        "prediction_error": (0.0, 1.0, 0.0, 0.0),
        "goal_conditioned_prediction_error": (0.0, 1.0 - goal_weight, goal_weight, 0.0),
        "goal_only": (0.0, 0.0, 1.0, 0.0),
        "periodic": (1.0, 0.0, 0.0, 0.0),
        "random": (1.0, 0.0, 0.0, 0.0),
        "magnitude": (1.0, 0.0, 0.0, 0.0),
    }[condition]
    attention = SalienceCompetition(
        capacity=1,
        salience_weight=weights[0],
        prediction_weight=weights[1],
        goal_weight=weights[2],
        novelty_weight=weights[3],
    )
    bridge = SensoryCCEProposalBridge(1)
    sensory = SensoryRuntime(
        subscription,
        attention=attention,
        cce_bridge=bridge,
        time_constant=12.0,
        goal_relevance=lambda signal: float(signal.metadata["goal_relevance"]),
    )
    batch = sensory.process_batch(_signals(
        target_values,
        distractor_values,
        random_priorities=random_priorities,
        condition=condition,
        goal_prior=goal_prior,
    ))
    selected = [item for item in batch.attention if item.selected]
    if len(selected) != 1 or len(batch.proposals) != 1:
        raise RuntimeError("each condition must select exactly one event and emit one proposal")
    choice = selected[0].candidate.signal
    feedback = GovernedCognitiveFeedback(state, max_norm=0.25)
    feedback.apply(batch.proposals[0], dt=0.1)

    reference = NeuralSignal(
        source=TARGET_SOURCE,
        modality=Modality.INTERNAL,
        values=(1.0,),
        timestamp=-1.0,
        confidence=1.0,
        salience=1.0,
    )
    from nsa.sensory.attention import AttentionCandidate, AttentionResult
    reference_result = AttentionResult(
        candidate=AttentionCandidate(reference), score=1.0, rank=1, selected=True
    )
    polarity = _sign(bridge.propose(reference_result).working_delta[0])
    is_target = int(choice.source == TARGET_SOURCE)
    selected_index = int(choice.metadata["event_index"])
    decoded = _sign(float(state.snapshot().working[0].item()) * polarity)
    return {
        "selected_target": is_target,
        "selected_distractor": int(choice.source == DISTRACTOR_SOURCE),
        "selected_source": choice.source,
        "selected_index": selected_index,
        "decoded": decoded,
        "local_updates": len(batch.observations),
        "global_updates": len(batch.proposals),
    }


def run_experiment(
    *,
    seeds: list[int] | tuple[int, ...] = (19, 31, 43),
    gaps: list[int] | tuple[int, ...] = (6, 14, 26),
    trials_per_seed: int = 100,
    goal_prior_contrast: float = 1.0,
    goal_weight: float = 0.5,
    goal_prior_noise_std: float = 0.0,
) -> dict[str, Any]:
    if not seeds or not gaps or trials_per_seed < 1 or any(gap < 3 for gap in gaps):
        raise ValueError("seeds/gaps must be non-empty, trials >= 1, and gaps >= 3")
    if not -1.0 <= goal_prior_contrast <= 1.0:
        raise ValueError("goal_prior_contrast must be between -1 and 1")
    if not 0.0 <= goal_weight <= 1.0:
        raise ValueError("goal_weight must be between 0 and 1")
    if goal_prior_noise_std < 0.0 or not math.isfinite(goal_prior_noise_std):
        raise ValueError("goal_prior_noise_std must be finite and >= 0")
    base_goal_prior = (
        0.5 + 0.5 * goal_prior_contrast,
        0.5 - 0.5 * goal_prior_contrast,
    )
    rows: dict[tuple[int, str], list[dict[str, float | int]]] = defaultdict(list)
    for seed in seeds:
        rng = random.Random(seed)
        for gap in gaps:
            count = gap + 2
            for trial in range(trials_per_seed):
                target_base = 1 if rng.random() >= 0.5 else -1
                distractor_base = 1 if rng.random() >= 0.5 else -1
                target_cue = rng.randrange(1, count - 1)
                distractor_cue = rng.randrange(1, count - 1)
                target_label = -target_base
                distractor_label = -distractor_base
                target_values = [float(target_base)] * count
                for index in range(target_cue, count):
                    target_values[index] = float(target_label)
                distractor_values = [float(distractor_base)] * count
                distractor_values[distractor_cue] = float(distractor_label)
                priority_seed = (seed * 1_000_003 + gap * 10_007 + trial) ^ 0x71A5C0DE
                priority_rng = random.Random(priority_seed)
                priorities = [priority_rng.random() for _ in range(count * 2)]
                prior_rng = random.Random(priority_seed ^ 0x5EEDBEEF)
                goal_prior = (
                    min(1.0, max(0.0, prior_rng.gauss(base_goal_prior[0], goal_prior_noise_std))),
                    min(1.0, max(0.0, prior_rng.gauss(base_goal_prior[1], goal_prior_noise_std))),
                )
                for condition in CONDITIONS:
                    started = time.perf_counter()
                    result = _run_condition(
                        target_values,
                        distractor_values,
                        condition=condition,
                        random_priorities=priorities,
                        goal_prior=goal_prior,
                        goal_weight=goal_weight,
                    )
                    latency = (time.perf_counter() - started) * 1000.0
                    rows[(gap, condition)].append({
                        **result,
                        "target_cue": int(
                            result["selected_source"] == TARGET_SOURCE
                            and result["selected_index"] == target_cue
                        ),
                        "distractor_offset": int(
                            result["selected_source"] == DISTRACTOR_SOURCE
                            and result["selected_index"] == distractor_cue + 1
                        ),
                        "target_label_correct": int(
                            result["selected_source"] == TARGET_SOURCE
                            and result["selected_index"] == target_cue
                            and result["decoded"] == target_label
                        ),
                        "latency_ms": latency,
                        "target_prior": goal_prior[0],
                        "distractor_prior": goal_prior[1],
                        "prior_correct_order": int(goal_prior[0] > goal_prior[1]),
                    })

    summaries = []
    for gap in gaps:
        for condition in CONDITIONS:
            samples = rows[(gap, condition)]
            n = len(samples)
            cue = sum(int(x["target_cue"]) for x in samples)
            low, high = _wilson(cue, n)
            summaries.append({
                "gap": gap,
                "condition": condition,
                "trials": n,
                "target_channel_selection_rate": statistics.mean(int(x["selected_target"]) for x in samples),
                "target_cue_selection_rate": cue / n,
                "target_cue_selection_wilson_95": [low, high],
                "distractor_channel_selection_rate": statistics.mean(int(x["selected_distractor"]) for x in samples),
                "distractor_offset_selection_rate": statistics.mean(int(x["distractor_offset"]) for x in samples),
                "target_label_accuracy_unconditional": sum(int(x["target_label_correct"]) for x in samples) / n,
                "mean_target_prior": statistics.mean(float(x["target_prior"]) for x in samples),
                "mean_distractor_prior": statistics.mean(float(x["distractor_prior"]) for x in samples),
                "prior_correct_order_rate": statistics.mean(int(x["prior_correct_order"]) for x in samples),
                "mean_local_observation_updates": statistics.mean(int(x["local_updates"]) for x in samples),
                "mean_governed_global_updates": statistics.mean(int(x["global_updates"]) for x in samples),
                "mean_latency_ms": statistics.mean(float(x["latency_ms"]) for x in samples),
            })
        arms = [rows[(gap, condition)] for condition in CONDITIONS]
        for trial_rows in zip(*arms):
            budgets = {(int(x["local_updates"]), int(x["global_updates"])) for x in trial_rows}
            if len(budgets) != 1 or next(iter(budgets))[1] != 1:
                raise AssertionError("all conditions must have identical observation and global-update budgets")

    return {
        "experiment": "NSA task-conditioned prediction-error attention with a transient distractor",
        "version": 1,
        "scientific_scope": (
            "Synthetic two-channel task-selection benchmark. The goal prior identifies the "
            "task-relevant source channel, not cue position or label. This is not a learned "
            "goal representation, semantic-understanding test, or general-cognition benchmark."
        ),
        "task": {
            "target": "one hidden persistent sign-flip change point in the task-relevant source",
            "distractor": "one hidden transient sign pulse in a task-irrelevant source",
            "magnitude": "all observations have absolute magnitude 1.0",
            "goal_prior": {
                "base_target_source_relevance": base_goal_prior[0],
                "base_distractor_source_relevance": base_goal_prior[1],
                "contrast": goal_prior_contrast,
                "noise_distribution": "independent Gaussian perturbation per trial and source, clipped to [0,1]",
                "noise_std": goal_prior_noise_std,
                "goal_weight": goal_weight,
            },
            "cue_indices_and_labels": "randomly generated and never supplied to attention",
            "seeds": list(seeds),
            "gaps": list(gaps),
            "trials_per_seed": trials_per_seed,
        },
        "conditions": {
            "prediction_error": "instantaneous prediction error only",
            "goal_conditioned_prediction_error": "equal-weight prediction error and explicit source-level goal relevance",
            "goal_only": "explicit source-level goal relevance only",
            "periodic": "fixed stream ordinal 3",
            "random": "independent random priorities",
            "magnitude": "equal magnitude; stable first-in-stream tie break",
        },
        "budget_contract": "all conditions process the same 2*(gap+2) observations and apply exactly one governed global update",
        "limitations": [
            "The local predictor is the existing constant-velocity baseline.",
            "The goal prior is supplied task context, not learned or inferred relevance.",
            "Prediction error and novelty remain the same runtime scalar.",
            "Host latency is descriptive and not a hardware-independent compute measure.",
        ],
        "results": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[19, 31, 43])
    parser.add_argument("--gaps", nargs="+", type=int, default=[6, 14, 26])
    parser.add_argument("--trials-per-seed", type=int, default=100)
    parser.add_argument("--goal-prior-contrast", type=float, default=1.0,
                        help="Target-vs-distractor relevance contrast in [-1,1]; 0 is ambiguous, negative is misleading.")
    parser.add_argument("--goal-weight", type=float, default=0.5,
                        help="Weight assigned to source relevance in goal-conditioned attention.")
    parser.add_argument("--goal-prior-noise-std", type=float, default=0.0,
                        help="Per-trial Gaussian noise standard deviation for each source relevance prior.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_experiment(
        seeds=args.seeds,
        gaps=args.gaps,
        trials_per_seed=args.trials_per_seed,
        goal_prior_contrast=args.goal_prior_contrast,
        goal_weight=args.goal_weight,
        goal_prior_noise_std=args.goal_prior_noise_std,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
