"""Does the trust gate keep bad fast paths out? A synthetic study: no models, only simulated answers with known error rates.

    python experiments/system1_trust/simulate.py

Each scenario is a fast path answering a yes/no question, "yes" being rare (4%). Reported, per gate, over 200 seeds of
5000 decisions: how many the fast path answered alone, and how often those answers were wrong, in all and on "yes" cases.
"""
from __future__ import annotations

import random

from nsa.cognition.trust import TrustLedger, TrustPolicy

GATES = {
    "agreement only": TrustPolicy(min_lower_bound=0.0, min_class_agreement=0.0, recent_misses=10),
    "+ per answer": TrustPolicy(recent_misses=10),
    "default gate": TrustPolicy(),
}


def good(truth, step, rng):
    return truth if rng.random() > 0.01 else ("no" if truth == "yes" else "yes")


def always_no(truth, step, rng):
    return "no"


def drifts(truth, step, rng):
    wrong = 0.01 if step < 2500 else 0.30
    return truth if rng.random() > wrong else ("no" if truth == "yes" else "yes")


SCENARIOS = {"good (1% wrong)": good, "always answers no": always_no, "drifts to 30% wrong halfway": drifts}


def run(model, policy: TrustPolicy, seed: int, steps: int = 5000, rare: float = 0.04):
    rng, ledger = random.Random(seed), TrustLedger(policy)
    alone = wrong = rare_alone = rare_wrong = 0
    for step in range(steps):
        truth = "yes" if rng.random() < rare else "no"
        choice = model(truth, step, rng)
        if ledger.needs_teacher("q", 0.99):                 # the teacher is taken to be right
            ledger.record("q", 0.99, choice, truth)
            continue
        alone += 1
        wrong += choice != truth
        rare_alone += truth == "yes"
        rare_wrong += truth == "yes" and choice != truth
    return alone, wrong, rare_alone, rare_wrong, steps


def study(seeds: int = 200):
    for scenario, model in SCENARIOS.items():
        for gate, policy in GATES.items():
            totals = [sum(column) for column in zip(*(run(model, policy, seed) for seed in range(seeds)))]
            alone, wrong, rare_alone, rare_wrong, steps = totals
            yield scenario, gate, alone / steps, wrong / alone if alone else 0.0, rare_wrong / rare_alone if rare_alone else 0.0


if __name__ == "__main__":
    print(f"{'fast path':30} {'gate':16} {'answered alone':>15} {'wrong':>8} {'wrong on rare':>14}")
    for scenario, gate, share, error, rare_error in study():
        print(f"{scenario:30} {gate:16} {share:>14.1%} {error:>8.2%} {rare_error:>14.1%}")
