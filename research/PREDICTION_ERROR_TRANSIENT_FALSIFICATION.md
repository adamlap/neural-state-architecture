# Prediction-error attention transient-pulse falsification

**Source:** PR #117, full CI and all four baseline/held-out sweeps passed in GitHub Actions [run #1932](https://github.com/adamlap/neural-state-architecture/actions/runs/48663701966). Artifact: `temporal-attention-research-results`.

## Task

The stream is constant at a random sign (+1 or -1). At a hidden interior index, one event flips to the opposite sign, then the next event returns immediately to baseline. The transient pulse sign is the label. Every observation has absolute magnitude 1.0. Cue position and label are not supplied to attention.

The same four policies are compared: prediction-error, fixed periodic, independent-random and magnitude-only. Each processes all events and receives exactly one governed global update.

## Results

Cue-selection rate and decoded-label accuracy are identical in this transient task because only the pulse event contains the label.

| Gap | Set | Prediction-error | Periodic | Random | Magnitude |
|---:|---|---:|---:|---:|---:|
| 4 | Baseline | **0.0%** | 28.0% | 22.7% | 0.0% |
| 12 | Baseline | **0.0%** | 8.0% | 11.7% | 0.0% |
| 24 | Baseline | **0.0%** | 3.7% | 2.3% | 0.0% |
| 4 | Held-out | **0.0%** | 26.0% | 16.0% | 0.0% |
| 12 | Held-out | **0.0%** | 10.7% | 8.7% | 0.0% |
| 24 | Held-out | **0.0%** | 4.7% | 4.7% | 0.0% |

Prediction-error attention has 0/300 cue selections at every gap and seed set (Wilson 95% interval 0.0%–1.3%). Periodic and random controls only decode the transient when their selected event happens to coincide with the pulse. Magnitude-only cannot distinguish events because all magnitudes are equal and stable ordering selects the first event.

## Why prediction-error attention fails

This is a direct consequence of the current constant-velocity update rule, not an unexplained stochastic failure.

Let the baseline be (b in \{-1,+1\}), the transient cue be (-b), and the next observation return to (b).

- At cue onset, the predictor expects (b), so the absolute error is 2.
- The predictor updates its velocity estimate by 20% of the observed change, producing velocity (-0.4b).
- At the return event, it predicts (-1.4b) while observing (b), producing absolute error 2.4.
- The return event therefore has a larger prediction-error score than the cue onset. The attention mechanism selects the offset, whose value is baseline rather than the label.

The normalized error score (e/(1+e)) preserves this ordering. The benchmark's transient test captures the failure. The validated offset-selection metric is 100.0% at every gap for both baseline and held-out seeds (300/300 each). In contrast, cue-onset selection and decoded-label accuracy are both 0.0% for the prediction-error arm.

## Interpretation

This falsifies the broad assumption that selecting the largest instantaneous prediction error necessarily selects the most useful event. A prediction error can mark an offset, a model overshoot, or an irrelevant surprise. The persistent-step benchmark is easier because the change remains present after onset and its onset is the largest error.

The result does **not** show that prediction error is useless. It shows that the current constant-velocity predictor plus instantaneous top-1 error ranking is insufficient for transient event selection. A better mechanism may need change-point hypotheses, temporal integration, hysteresis, task relevance, or a predictor that distinguishes transition onset from expected recovery.

## Next experiment

Add competing task-irrelevant transients and variable-duration pulses, while preserving equal observation and global-update budgets. Measure cue onset, cue offset, distractor selection and label readout separately. Compare instantaneous error against temporally integrated error and explicit change-point scoring. Do not introduce learned novelty until these transparent baselines are characterized.
