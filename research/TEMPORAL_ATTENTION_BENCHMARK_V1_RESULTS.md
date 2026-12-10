# Temporal attention benchmark v1 — CI results

**Source:** PR #117, commit `da64c2918d2df3a9bbeebba12d21882c0dc84bab`, GitHub Actions run [#1914](https://github.com/adamlap/neural-state-architecture/actions/runs/48659709660).  
**Artifact:** `temporal-attention-research-results` (baseline, held-out seeds, and three distractor-noise sweeps).  
**Trials:** 300 per gap and condition (3 seeds × 100 trials).

## What was tested

One labelled cue (−1 or +1) is inserted at a random temporal position before an independent final probe. Distractors and probe are uniform noise. The event-driven arm selects the highest-magnitude observable event and allocates one governed CCE update. A periodic arm receives the same observations and one governed update at a fixed sampling tick. Stateless and region-local temporal baselines are also reported.

This is a deliberately narrow synthetic task. It does not test learned representations, semantic understanding, or general intelligence.

## Baseline and held-out results

Accuracy; each cell is 300 trials. Baseline seeds: 7, 17, 37. Held-out seeds: 101, 211, 307. Distractor noise: Uniform(-0.2, 0.2).

| Gap | Baseline stateless | Baseline region | Baseline event | Baseline periodic | Held-out event | Held-out periodic |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 46.3% | 100.0% | 100.0% | 46.3% | 100.0% | 50.0% |
| 8 | 50.0% | 99.7% | 100.0% | 60.7% | 100.0% | 55.3% |
| 24 | 48.7% | 85.7% | 100.0% | 51.0% | 100.0% | 56.3% |

For the event-driven arm, 300/300 correct gives a Wilson 95% interval of 98.7%–100.0% at each gap. This is expected in this task because cue magnitude is always greater than the low-noise distractors. It is not evidence that the selector has learned a general attention mechanism.

## Distractor-noise robustness

Event-driven accuracy by gap (300 trials per cell):

| Distractor range | Gap 2 | Gap 8 | Gap 24 |
|---|---:|---:|---:|
| Uniform(-0.2, 0.2) | 100.0% | 100.0% | 100.0% |
| Uniform(-0.5, 0.5) | 100.0% | 100.0% | 100.0% |
| Uniform(-0.9, 0.9) | 100.0% | 100.0% | 100.0% |
| Uniform(-1.2, 1.2) | 91.3% | 78.7% | 61.0% |

At noise 1.2, the 95% Wilson intervals are 87.6%–94.0%, 73.7%–82.9%, and 55.4%–66.3% respectively. The degradation is a real and expected failure mode: some distractors outrank the cue by magnitude. Salience is clipped to [0, 1], so saturated ties are resolved by input order. This implementation detail is explicitly covered by the benchmark assertion.

The region-local temporal baseline also degrades as the gap grows and noise increases. The periodic arm is near chance at gaps where its fixed tick misses the cue; it does not adapt to cue position.

## Update-budget contract

The event-driven and periodic arms process identical observation streams and each apply exactly one governed global update per trial. Local observation updates are 4, 10, and 26 for gaps 2, 8, and 24 respectively. Both arms therefore have matched local and global update counts. The reported host latency is descriptive only and is not a hardware-independent compute measure.

## Interpretation and limitations

1. **The event-driven advantage is conditional on a deliberately easy cue statistic.** With noise up to 0.9, the cue magnitude dominates all distractors. This benchmark mainly verifies wiring, governance, update accounting, and a simple salience policy.
2. **The high-noise sweep falsifies robustness of raw-magnitude selection.** Accuracy falls to 61.0% at the longest gap under Uniform(-1.2, 1.2). This should remain visible, not be tuned away.
3. **The baseline does not test prediction-error or novelty allocation.** In the current sensory runtime, novelty is derived as `error / (1 + error)`, and the same value is supplied as `prediction_error` to attention. They are not independent signals yet.
4. **No inferential comparison of paired trials was reported.** Wilson intervals are per-condition marginal intervals. A future benchmark should log paired trial outcomes and use a paired analysis.
5. **No claim of general cognition follows.** The current task and selector are synthetic and hand-designed.

## Next experiment

The next benchmark should hold signal magnitude constant while making the cue a temporal change point. It should compare prediction-error attention with periodic, random, and magnitude-only controls on the same event streams, under identical observation and one-update budgets. The cue location and label must remain hidden from the selector. This directly tests whether the existing constant-velocity prediction-error signal can allocate a scarce global update to an unexpected transition—still only as a transparent baseline, not a learned cognitive mechanism.
