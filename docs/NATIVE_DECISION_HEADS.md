# Native Decision Heads

**Status:** opt-in, deterministic reference implementation.

NSA needs fast decisions that do not require a language-generation round trip.
This module provides three small, provider-neutral operations:

- **Choice:** rank finite alternatives and optionally abstain when the top
  probability or top-two margin is too small.
- **Verify:** compare explicit support and contradiction signals; return
  supported, refuted or abstain when evidence is absent or ambiguous.
- **Score:** combine named [0, 1] signals with visible weights and a threshold.

These operations complement the existing System One runtime; they are not a
second model. They can consume outputs from a frozen model, an application, or
geometric cognition.

## Geometry connection

Choice accepts optional geometry scores. An application can retrieve
candidate-related records from GeometricCognitiveSubstrate and pass their
scores into the head. geometry_weight controls how strongly that signal
affects ranking. Geometry is optional and disabled by default.

Geometry is an information signal only. It cannot verify a proposition,
override a hard constraint, write state, authorize a tool or execute an
action. The caller must preserve the existing governance path.

## Qwen-Jev-style integration

The API is provider-neutral. A future Qwen-Jev adapter can map its
choice/verification/scoring outputs into these typed contracts. NSA's runtime
does not download Jev, depend on its weights, or assume its output scores are
calibrated. The reference heads can be tested without loading a model.

## Example

    from nsa.cognition.decision_heads import (
        ChoiceDecisionHead, VerifyDecisionHead, ScoreDecisionHead,
    )

    choice = ChoiceDecisionHead(min_probability=0.55, min_margin=0.1)
    decision = choice.decide(
        {"retrieve": 1.2, "reason": 0.8, "respond": 0.2},
        geometry_scores={"retrieve": 0.7, "reason": 0.1},
    )

    verification = VerifyDecisionHead(min_margin=0.2).decide(
        support=0.8, contradiction=0.1, evidence_count=3,
    )

    quality = ScoreDecisionHead(
        {"relevance": 0.6, "source_quality": 0.4}, threshold=0.7,
    ).decide({"relevance": 0.9, "source_quality": 0.8})

## Boundaries and next steps

- Scores are not empirically calibrated probabilities. Fit and evaluate
  calibration on held-out data before making probabilistic claims.
- Verify only assesses the support/contradiction signals it receives; it does
  not inspect source truth or independently validate evidence.
- The heads do not mutate canonical state or grant authority.
- Keep this path opt-in until matched-budget experiments show a benefit.

Next: connect a real frozen-model adapter, retain raw logits/scores and model
identity in experiment records, and compare token-generated decisions against
typed heads on the same held-out tasks and inference budget.
