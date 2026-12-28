"""Are the averages mentioned for the right questions?

These questions were written before the gate was run on them, and none is among
its examples in ``nsa.runtime.trend_questions``.

    uv run --no-sync python -m experiments.latent_state.question_gate
"""
from __future__ import annotations

from nsa.runtime.latent_model import LatentTransformersModel

TREND = [
    "Is trust in the team eroding?",
    "Are the comments warming up?",
    "Compared with the beginning, how are they doing?",
    "Is there an upward trend?",
    "Are we losing goodwill?",
    "Is the mood in the group picking up?",
    "Has satisfaction dropped?",
    "Are things slowly falling apart?",
    "Do people sound more cheerful lately?",
    "Is it going well?",
    "Is the problem fading?",
    "Have attitudes hardened over the weeks?",
    "Is their patience wearing thin?",
    "Which way are the ratings heading?",
    "Are guests growing unhappy?",
    "Is performance picking up again?",
    "Are the results more encouraging than before?",
    "How is the general feeling developing?",
    "Is it still going downhill?",
    "Are people becoming more hopeful?",
]
FACT = [
    "What is the wifi code?",
    "Where did Nina leave the keys?",
    "Is the museum closed on Monday?",
    "Who wrote the report?",
    "How tall is the tower?",
    "Which shelf has the tea?",
    "When is the next bus?",
    "Does the car have a spare tyre?",
    "What does the green button do?",
    "How many chairs do we need?",
    "Is Paul left-handed?",
    "Where can I buy stamps?",
    "What is the dog called?",
    "Which floor is the lab on?",
    "Did Maria pay the invoice?",
    "Who is on duty tonight?",
    "What time did the call end?",
    "Is the bakery next to the bank?",
    "How is the soup made?",
    "Are the windows double glazed?",
]


def main() -> None:
    model = LatentTransformersModel()
    with model._torch.no_grad():
        shown = {q: model._about_trends(model._encode([q])[0][0]) for q in TREND + FACT}
    missed, needless = [q for q in TREND if not shown[q]], [q for q in FACT if shown[q]]
    print(f"shown for {len(TREND) - len(missed)}/{len(TREND)} trend questions; missed {missed}")
    print(f"hidden for {len(FACT) - len(needless)}/{len(FACT)} others; shown needlessly {needless}")


if __name__ == "__main__":
    main()
