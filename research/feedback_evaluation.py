"""Paired synthetic forecast controls. Run with python -m research.feedback_evaluation."""

import json
import random
from collections.abc import Sequence
from dataclasses import asdict
from math import sqrt
from statistics import mean
from time import perf_counter

from nsa.cognition.substrate import CognitiveState, CognitiveSubstrate, CognitiveSwitches
from research.consciousness_harness import paired_effect


def stream(seed: int, scenario: str, steps: int = 128) -> list[float]:
    rng = random.Random(seed)
    values = []
    for tick in range(steps):
        if scenario == "persistent":
            signal = (tick // 16) % 2
        elif scenario == "pulse":
            signal = float(tick % 16 == 8)
        elif scenario == "noise":
            signal = rng.random()
        else:
            raise ValueError("unknown scenario")
        values.append(signal + rng.gauss(0, 0.05))
    return values


def evaluate(values: Sequence[float], switches: CognitiveSwitches) -> dict:
    substrate = CognitiveSubstrate(switches=switches)
    state = CognitiveState(switches=switches)
    trajectory = []
    started = perf_counter()
    for value in values:
        if state.prediction.predictions:
            forecast = state.prediction.predictions[0].value
            trajectory.append({
                "forecast": forecast, "observed": value,
                "error": (value - forecast) ** 2,
                "persistence_error": (value - state.last_observation) ** 2,
                "uncertainty": state.prediction.uncertainty,
            })
        state = substrate.transition(state, value)
    elapsed = perf_counter() - started
    return {
        "switches": asdict(switches), "seconds": elapsed, "steps": state.cycle,
        "rmse": sqrt(mean(row["error"] for row in trajectory)),
        "persistence_rmse": sqrt(mean(row["persistence_error"] for row in trajectory)),
        "trajectory": trajectory,
    }


def route_forecasts(arms: dict, values: Sequence[float]) -> dict:
    """Replay competing forecasts, choosing before observing each outcome."""
    losses = dict.fromkeys(("no_feedback", "feedback", "persistence"), 0.0)
    trajectory = []
    for index, previous in enumerate(values[:-1]):
        forecasts = {
            "no_feedback": arms["no_feedback"]["trajectory"][index]["forecast"],
            "feedback": arms["feedback"]["trajectory"][index]["forecast"],
            "persistence": previous,
        }
        choice = min(losses, key=losses.__getitem__)
        forecast = forecasts[choice]
        observed = values[index + 1]
        trajectory.append({"choice": choice, "forecast": forecast, "observed": observed,
                           "error": (observed - forecast) ** 2})
        for name, candidate in forecasts.items():
            losses[name] = 0.9 * losses[name] + 0.1 * (observed - candidate) ** 2
    return {"rmse": sqrt(mean(row["error"] for row in trajectory)), "trajectory": trajectory}


def experiment(seeds: Sequence[int] = tuple(range(20))) -> dict:
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("use at least two independent seeds")
    controls = {
        "feedback": CognitiveSwitches(),
        "no_feedback": CognitiveSwitches(recurrence=False),
        "silent_workspace": CognitiveSwitches(workspace=False),
    }
    report = {}
    for scenario in ("persistent", "pulse", "noise"):
        runs = []
        for index, seed in enumerate(seeds):
            values = stream(seed, scenario)
            names = list(controls)
            offset = index % len(names)
            runs.append({"seed": seed, "arms": {
                name: evaluate(values, controls[name]) for name in names[offset:] + names[:offset]
            }})
            runs[-1]["routing"] = route_forecasts(runs[-1]["arms"], values)
        errors = {name: [row["arms"][name]["rmse"] for row in runs] for name in controls}
        report[scenario] = {
            "summary": {
                "routed_rmse": mean(row["routing"]["rmse"] for row in runs),
                "rmse": {name: mean(scores) for name, scores in errors.items()},
                "persistence_rmse": mean(row["arms"]["feedback"]["persistence_rmse"] for row in runs),
                "feedback_minus_control": paired_effect(errors["no_feedback"], errors["feedback"]),
            },
            "runs": runs,
        }
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(), allow_nan=False))