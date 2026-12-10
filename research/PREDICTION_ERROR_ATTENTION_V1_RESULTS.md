# Prediction-error attention benchmark v1 — CI results

**Implementation:** PR #117, commit `80dc6870c0ad816e1c806e9bd67f70cfaf9edce6`.  
**Primary validation:** GitHub Actions [run #1919](https://github.com/adamlap/neural-state-architecture/actions/runs/48661473225), full CI passed.  
**Paired-accounting validation:** GitHub Actions run #1920, full CI and benchmark sweep passed; artifact `temporal-attention-research-results`.  
**Trials:** 300 per gap and condition (3 seeds × 100); a separate held-out set also contains 300 trials per gap.

## Hypothesis and task

Can the current sensory runtime use its constant-velocity prediction-error signal to select a temporal change point when raw signal magnitude provides no information?

Each trial begins with a constant stream at either +1 or -1. At a random interior index, the sign flips and remains at the new value through the end. The post-change sign is the label. Every event has absolute magnitude 1.0, so magnitude-only salience cannot identify the change point. Neither cue index nor label is included in signal metadata or passed to the selector.

Four policies are compared on the same stream:
- **Prediction-error:** select the event with the highest existing predictor-error score.
- **Periodic:** select fixed event index 3.
- **Random:** select using independent per-event random priorities.
- **Magnitude:** select highest absolute signal magnitude; all events tie, so stable input ordering selects index 0.

Each arm processes every observation and applies exactly one governed global CCE update per trial.

## Primary results — exact change-point selection

Cue-selection rate; 300 trials per cell.

| Gap | Baseline prediction-error | Periodic | Random | Magnitude | Held-out prediction-error |
|---:|---:|---:|---:|---:|---:|
| 4 | **100.0%** | 28.0% | 22.7% | 0.0% | **100.0%** |
| 12 | **100.0%** | 8.0% | 11.7% | 0.0% | **100.0%** |
| 24 | **100.0%** | 3.7% | 2.3% | 0.0% | **100.0%** |

Held-out seeds are 101, 211 and 307; baseline seeds are 13, 29 and 47. For prediction-error attention, 300/300 exact selections at every gap gives a Wilson 95% interval of 98.7%–100.0%.

The result is consistent across the independent seed set. In this constructed task, the predictor's error peak occurs at the sign-flip onset and is larger than the error on subsequent steady-state events.

## Decoded-label accuracy

The change persists after onset, so selecting any post-change event is enough to decode the label. This is intentionally reported separately from exact onset selection.

| Gap | Baseline prediction-error | Periodic | Random | Magnitude | Held-out prediction-error | Held-out periodic | Held-out random |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | **100.0%** | 79.0% | 66.0% | 0.0% | **100.0%** | 74.0% | 51.0% |
| 12 | **100.0%** | 25.0% | 53.0% | 0.0% | **100.0%** | 25.0% | 52.7% |
| 24 | **100.0%** | 14.0% | 51.0% | 0.0% | **100.0%** | 11.7% | 54.7% |

The random arm's decoded accuracy is much higher than its exact cue-selection rate at longer gaps because a randomly selected event often falls after the persistent change. This distinction matters: exact change-point localization and successful label readout are different outcomes.

## Paired comparisons

The artifact now records paired trial outcomes, not only marginal rates. Because all four arms receive the same trial stream, paired counts show exactly where prediction-error attention is uniquely correct.

For exact cue selection, baseline prediction-error attention was correct when the control was not, with zero trials in the reverse direction:

| Gap | Versus periodic: prediction-only / control-only | Versus random: prediction-only / control-only |
|---:|---:|---:|
| 4 | 216 / 0 | 232 / 0 |
| 12 | 276 / 0 | 265 / 0 |
| 24 | 289 / 0 | 293 / 0 |

Held-out paired counts show the same direction:
- Versus periodic: 222/0, 268/0 and 286/0 at gaps 4, 12 and 24.
- Versus random: 252/0, 274/0 and 286/0.
- Versus magnitude: 300/0 at every gap.

These are descriptive paired counts on this synthetic task, not a claim of broad statistical generalization.

## Update-budget accounting

| Gap | Events processed per trial | Governed global updates per trial |
|---:|---:|---:|
| 4 | 6 | 1 |
| 12 | 14 | 1 |
| 24 | 26 | 1 |

All conditions have equal local observation and global update counts. The benchmark therefore does not grant the prediction-error arm extra observation or global-update budget. Host latency is measured but is not a hardware-independent compute metric.

## What this establishes — and what it does not

**Supported:** the current constant-velocity predictor's scalar error can identify a persistent sign-flip onset in this controlled equal-magnitude stream and use one governed CCE update to carry the selected event's sign. The result replicates on held-out random seeds.

**Not supported:**
1. This is not a learned predictor. `PredictiveRegion` is a transparent constant-velocity baseline.
2. The benchmark is deterministic and contains no competing unpredictable distractor, transient cue, sensor noise, or task-irrelevant novelty.
3. The change persists after onset. This makes later post-change observations informative and explains why random selection can decode the label substantially better than its exact cue-selection rate.
4. The current runtime sets both `prediction_error` and `novelty` from the same `error / (1 + error)` scalar. They are not independent mechanisms, and this experiment does not compare them.
5. The benchmark does not test durable memory, learned representations, semantic understanding, or general intelligence.

## Next falsification step

Test transient cues and competing prediction-error distractors. In particular, determine whether the constant-velocity predictor allocates the update to a cue's onset, its offset, or a more surprising but task-irrelevant event. Add controlled jitter and varying cue durations, retain the matched update budget, and report paired outcomes. Only after these baselines are characterized should a learned predictor or novelty model be introduced.
