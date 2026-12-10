# Experiments

Experiments are **thin research consumers of `nsa`**, not alternate runtimes.

## Rules

1. Import reusable architecture from `nsa`.
2. Keep benchmark environments, prompts, metrics and statistical analysis here.
3. Never duplicate the state/control loop inside an experiment.
4. Write raw evidence to `results/` and curated conclusions to `research/`.
5. Keep scientific gates independent from software CI gates.

## Current suites

- `nsa63/` — controlled cognitive/governance validation.
- `nsa64/` — independent replication, held-out and adversarial validation.
- `cognitive/` — earlier CCE hypothesis tests retained for provenance.
- `breakthrough/` — exploratory architectural experiments retained for provenance.
- `holographic_state_field/` — distributed associative-memory experiments; see `docs/HSF_RESEARCH_BRAINSTORM.md` for the living research roadmap.
- `nsa50/`–`nsa62/` — historical validation stages.

The active development path is to make new experiments configure and exercise the same public `nsa.NSA` runtime used by applications.


## New controlled benchmark

- `temporal_attention_budget.py` — synthetic temporal cue-retention task comparing a stateless probe, region-local temporal state, observable-magnitude-salience-selected governed CCE update, and a periodic governed-update control. The event selector receives only each signal's magnitude; it is not given the cue index or label. The event-driven and periodic arms process identical observation streams and each apply exactly one global update per trial. Results include Wilson accuracy intervals, per-arm update counts and host-local latency. This is a narrow systems experiment, not evidence of general cognition or semantic understanding.

Run with:

```bash
python -m experiments.temporal_attention_budget --seeds 7 17 37 --gaps 2 8 24 --trials-per-seed 100 --output results/temporal_attention_budget.json
```

## Prediction-error attention benchmark

- `prediction_error_attention.py` — controlled equal-magnitude temporal change-point benchmark with persistent-step and transient-pulse modes. Compares the existing prediction-error signal against periodic, independent-random, and magnitude-only allocation. The transient mode is a falsification case: the stream returns to baseline immediately after the cue, testing whether the predictor attends to cue onset or the more surprising offset. Every arm processes the same stream and receives exactly one governed global update. Reports cue-selection rate, transient-offset selection rate, decoded-label accuracy, Wilson intervals, paired outcome counts and update counts.
- The predictor is the current constant-velocity `PredictiveRegion`, not a learned model. In the current runtime, prediction-error and novelty are derived from the same scalar error and must not be interpreted as independent mechanisms.

Run with:

```bash
python -m experiments.prediction_error_attention --seeds 13 29 47 --gaps 4 12 24 --trials-per-seed 100 --output results/prediction_error_attention.json
```


## Task-conditioned attention benchmark

- `task_conditioned_attention.py` — two independent source-local streams: a hidden persistent change point in the task-relevant target channel and a hidden transient pulse in a task-irrelevant distractor channel. Compares instantaneous prediction error, equal-weight goal-conditioned prediction error, goal-only, periodic, random and magnitude-only allocation.
- The task prior identifies only the relevant source channel. It does not expose cue position or label. The evaluator alone knows those values.
- Every condition processes the same observations and applies exactly one governed global update. The goal-conditioned arm tests whether explicit task context can counter the constant-velocity predictor's transient-offset failure; it is not evidence that goal relevance is learned.
- CI runs baseline and held-out-seed sweeps and uploads JSON reports. The source-level relevance contrast is configurable from -1 (fully misleading prior) through 0 (ambiguous) to +1 (correct prior); the goal weight is independently configurable. CI sweeps contrasts +0.1, 0, -0.1 and -1 on baseline and held-out seeds to locate the failure boundary.
- Trial-varying prior noise is independently configurable with `--goal-prior-noise-std`: each trial samples independent Gaussian perturbations for target and distractor relevance, clips them to [0,1], and keeps those sampled source values fixed across that trial's events. CI sweeps noise standard deviations 0.1, 0.25, 0.5 and 1.0 on baseline and held-out seeds. Reports include prior ordering frequency and mean sampled relevance, alongside cue, channel and label metrics.
- Results: [Task-Conditioned Attention Benchmark v1](../research/TASK_CONDITIONED_ATTENTION_V1_RESULTS.md). In run #1936, goal-conditioned prediction error selected the exact target change point and decoded its label in 300/300 trials per gap on both baseline and held-out seeds; pure prediction error selected the distractor offset in 300/300. The result depends on an explicit correct source-relevance prior and is not evidence of learned goal inference.

Run with:

```bash
python -m experiments.task_conditioned_attention --seeds 19 31 43 --gaps 6 14 26 --trials-per-seed 100 --goal-prior-contrast 1.0 --goal-weight 0.5 --goal-prior-noise-std 0.5 --output results/task_conditioned_attention.json
```

The prior contrast is defined as target relevance minus distractor relevance, with both mapped into [0, 1]. For example, `--goal-prior-contrast 0` gives both channels equal relevance, while `-1` reverses the prior. This is a controlled sensitivity analysis of a supplied prior, not an online learned estimate.

The prior noise is sampled once per source per trial, not independently per event. This preserves a coherent (but potentially wrong) task context during a trial while allowing the inferred relevance to vary across trials. It is still an externally supplied prior, not a learned belief state.
