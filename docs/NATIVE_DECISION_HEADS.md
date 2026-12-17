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


## Implementation plan

1. **Native primitives (this PR).** Establish Choice, Verify/Noul and Score
   contracts, explicit abstention, geometry as an optional ranking signal,
   lazy exports and deterministic unit tests. No model or runtime dependency.
2. **Model adapters.** Add a narrow adapter only after pinning the exact
   checkpoint, inference wrapper, output schema and license. Keep audio
   perception adapters separate from text/state decision adapters; an
   audio-specific Jev checkpoint must not be presented as a general text
   decision model. Preserve raw outputs, model revision and preprocessing
   metadata.
3. **Geometric evidence bridge.** Provide a tested helper that maps GCS
   candidate/memory matches into per-choice scores. Require compatible
   embedding versions and explicit normalization; never mix raw cosine scores
   with model logits without a configured scale.
4. **Governed runtime integration.** Let the allocator request typed decisions
   for retrieval, depth, information seeking and action-candidate ranking.
   Decisions remain proposals. Canonical state writes and tool execution
   continue through the existing reference monitor, capability authority and
   audit log. Keep the feature opt-in.
5. **Matched evaluation before default-on.** Freeze held-out tasks and compare
   (a) ordinary token-generated decisions, (b) native heads on the same model
   representations, (c) retrieval-only and geometry-off controls. Report
   accuracy, abstention coverage/risk, Brier score and calibration error where
   applicable, latency, tokens/calls, peak memory and energy/cost. Split by
   scenario/episode to prevent leakage. Include model-swap and geometry ablations.

**Exit rule:** do not make typed decisions the default runtime path unless
they improve the matched accuracy/cost or latency/quality frontier without
weakening governance or increasing harmful confident errors. Preserve negative
results and the existing baseline.
