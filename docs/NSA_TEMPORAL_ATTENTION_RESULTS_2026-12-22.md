# NSA temporal attention benchmark results

**Run:** [GitHub Actions run 50928716014](https://github.com/adamlap/neural-state-architecture/actions/runs/50928716014)  
**Main revision:** `140dd437b61199f03b5d9a1c5ce1c72cb2224bf6`  
**Raw results:** the run's `temporal-attention-results` artifact (27 JSON files; artifact ID `17493063944`).

## Scope and interpretation

These are controlled **synthetic mechanism tests**, not language-model evaluations, learned-representation benchmarks, or evidence of general intelligence. They test whether the existing temporal predictor and governed CCE update selector can place one global update at a useful event under a matched update budget.

Latency values are same-host measurements and should not be treated as hardware-independent compute costs.

## 1. Salience-based temporal cue retention

The task asks for the sign of one cue inserted at a random point in a sequence. Cue position and label are not supplied to the selector. The final probe is independent noise. Every condition processes the same observations; event-driven and periodic attention each receive exactly one governed global update.

- Baseline seeds: `[7, 17, 37]`
- Held-out seeds: `[101, 211, 307]`
- 100 trials per seed and gap; 300 trials per gap
- Gaps: 2, 8 and 24
- Event-driven policy: select the highest-magnitude observable event
- Periodic policy: select a fixed sampling index

| Gap | Event-driven baseline | Event-driven held-out | Periodic baseline | Periodic held-out | Region temporal baseline | Region temporal held-out |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 100.0% | 100.0% | 46.3% | 50.0% | 100.0% | 100.0% |
| 8 | 100.0% | 100.0% | 60.7% | 55.3% | 99.7% | 99.0% |
| 24 | 100.0% | 100.0% | 51.0% | 56.3% | 85.7% | 84.0% |

The stateless probe baseline remained close to chance (47.3–50.0%). The region-temporal baseline is strong at short gaps but loses accuracy as the gap grows. Event-driven attention retained 100% accuracy on both seed sets under the tested clean-noise distribution.

### Noise sensitivity

The cue magnitude is fixed at 1.0 while distractors are sampled from a wider uniform distribution. This makes the benchmark deliberately sensitive to the salience signal.

| Distractor range | Gap 2 | Gap 8 | Gap 24 | Mean event-driven accuracy |
|---|---:|---:|---:|---:|
| `[-0.5, 0.5]` | 100.0% | 100.0% | 100.0% | 100.0% |
| `[-0.9, 0.9]` | 100.0% | 100.0% | 100.0% | 100.0% |
| `[-1.2, 1.2]` | 91.3% | 78.7% | 61.0% | 77.0% |

**Interpretation:** event-driven selection beats the fixed periodic policy in this toy task, including held-out seeds. However, the cue is magnitude-separable at noise up to 0.9. At noise 1.2, distractors can exceed the cue magnitude and performance degrades. This supports a narrow salience-selection result, not semantic or general cognitive reasoning.

## 2. Prediction-error attention on persistent change points

This is the stronger temporal-selection test: every observation has absolute magnitude 1.0, so magnitude alone cannot identify the cue. A single hidden sign flip occurs at a random interior index and persists to the end. Cue index and post-change label are not supplied to attention. All conditions process identical observations and receive one governed global update.

- Baseline seeds: `[13, 29, 47]`
- Held-out seeds: `[101, 211, 307]`
- 100 trials per seed and gap; 300 trials per gap
- Gaps: 4, 12 and 24

| Gap | Prediction-error cue selection | Periodic cue selection (baseline / held-out) | Random cue selection (baseline / held-out) | Prediction-error label accuracy |
|---:|---:|---:|---:|---:|
| 4 | 100.0% | 28.0% / 26.0% | 22.7% / 16.0% | 100.0% |
| 12 | 100.0% | 8.0% / 10.7% | 11.7% / 8.7% | 100.0% |
| 24 | 100.0% | 3.7% / 4.7% | 2.3% / 4.7% | 100.0% |

Magnitude attention selected the cue 0% of the time. The prediction-error condition's per-gap 95% Wilson lower bound was 98.7%. The paired comparisons also show no trials where periodic or random attention selected the cue while prediction-error attention missed it in this persistent-change task.

**Interpretation:** the existing constant-velocity predictor can localize this particular persistent change point extremely well under the matched update budget, and the result replicated on held-out seeds. This is a hand-designed predictor, not a learned temporal model.

### Counterexample: transient pulse

The transient variant inserts one opposite-sign pulse and immediately returns to the original sign. It uses the same equal-magnitude observation contract and held-out seed structure.

Prediction-error attention selected the **pulse offset** on 100% of trials, selected the pulse itself on 0%, and achieved 0% label accuracy at every tested gap, on both baseline and held-out seeds.

This is a material failure, not a result to hide: the current constant-velocity predictor is well matched to persistent step changes and systematically misidentifies a transient event. NSA needs event-type/model selection or explicit onset/offset representations before this mechanism can be treated as generally useful.

## 3. Task-conditioned prediction-error attention

This two-channel task contains:
- a hidden persistent sign-flip in the task-relevant source;
- a hidden transient pulse in a task-irrelevant distractor source;
- equal absolute observation magnitudes;
- a supplied goal prior that identifies source relevance, but not cue position or cue label.

The prior is **provided task context**, not a learned or inferred goal representation. Each condition processes the same observations and receives one governed global update.

With a clean, correctly ordered prior (contrast 1.0, noise 0), the goal-conditioned prediction-error condition achieved 100% target-cue selection and label accuracy at gaps 6, 14 and 26, on both baseline seeds `[19, 31, 43]` and held-out seeds `[101, 211, 307]`.

The ablations explain the result:

- **Goal-only:** selects the target channel, but selects the target change point 0% of the time. Relevance alone does not locate the event.
- **Prediction error without goal conditioning:** follows the transient distractor and selects the target cue 0% of the time.
- **Goal-conditioned prediction error:** combines source relevance with temporal change evidence and selects the target cue 100% of the time under the clean prior.
- **Random:** target-cue selection remains around 2–8%.

### Prior sensitivity

The result depends strongly on the supplied prior being correctly ordered.

| Prior setting | Mean prior-correct-order rate | Mean goal-conditioned target-cue selection |
|---|---:|---:|
| Contrast +1.0, no noise | 100% | 100% |
| Contrast +0.1, no noise | 100% | 100% |
| Contrast 0.0 | 0% | 0% |
| Contrast -0.1 | 0% | 0% |
| Contrast -1.0 | 0% | 0% |
| Contrast +1.0, noise SD 0.1 | 100% | 100% |
| Contrast +1.0, noise SD 0.25 | about 99.8% | 99.7–99.8% |
| Contrast +1.0, noise SD 0.5 | about 87.9–91.4% | 86.4–90.0% |
| Contrast +1.0, noise SD 1.0 | about 67.6–67.8% | 66.4–66.7% |

The goal-conditioned selector tracks whether the prior ranks the target source above the distractor. When the prior is neutral or reversed, it reliably attends to the wrong source. The current mechanism does not independently detect or correct a confidently wrong task prior.

## Findings

1. **Supported narrowly:** prediction-error-based update selection can outperform periodic, random and magnitude-only controls on a persistent change-point task with equal observation and global-update budgets.
2. **Supported narrowly:** task relevance and temporal prediction error provide complementary signals in the two-channel synthetic task, provided the relevance prior is correct.
3. **Not supported:** general temporal reasoning, learned goal understanding, semantic cognition, or improvement to an LLM.
4. **Known failures:** the predictor misses transient pulses by selecting their offsets; task-conditioned attention follows incorrect priors; simple salience selection degrades when distractor magnitudes overlap the cue.

## Next experiments

- Separate persistent steps, transient pulses, oscillations, multiple change points and gradual drifts; report onset and offset selection independently.
- Add competing predictor hypotheses and explicit event-type uncertainty rather than relying on one constant-velocity model.
- Calibrate task-prior confidence and test whether evidence can override a wrong or stale prior.
- Ablate prediction error, goal weight, novelty, uncertainty and update timing under identical budgets.
- Only after these controls, move to real model-mediated tasks with matched token, tool-call and compute budgets.

## Reproducibility

The complete raw JSON set is attached to [Actions run 50928716014](https://github.com/adamlap/neural-state-architecture/actions/runs/50928716014). It includes baseline and held-out seed files, noise sweeps, persistent and transient prediction-error results, and task-prior contrast/noise sweeps.
