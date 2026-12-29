# Go 3 — Consciousness-Property Research Protocol

This stage tests **computational properties inspired by theories of consciousness**. It does not establish subjective experience, sentience, or phenomenal consciousness.

## Theory cells

- **GWT-inspired:** competitive attention, bounded workspace, ignition and broadcast coverage; workspace-on/off causal ablation.
- **IIT-inspired:** explicit integration and causal influence; edge/coupling ablations with node computation held constant. These are implementation-specific analogues, not phenomenological Phi claims.
- **Recurrent-processing-inspired:** feedback depth, recurrence and interruption recovery; recurrent/non-recurrent matched controls.
- **Higher-order/self-model-inspired:** self-state prediction, calibration and metacognitive signals; causal self-model vs unavailable-self-state controls.
- **Predictive-processing-inspired:** persistent prediction, error and uncertainty reduction; persistent-state vs reset controls.

## Cross-model protocol

For each model family, hold model/checkpoint, prompt/task distribution, sampling parameters, token/context budget, model-call budget, environment/action budget and evaluation seeds constant where practical. Run the same mechanism ablations, preserve raw trajectories and report model-specific plus aggregate effects.

Use independent development seeds, held-out evaluation seeds/environments, multiple difficulty/noise levels, compute/token accounting and preserved negative results. Adaptive adversarial stress belongs only to development evidence unless explicitly pre-registered.

## Continuity protocol

Compare uninterrupted execution against controlled interruption/restart from the last committed checkpoint. Verify state integrity and measure behavioural recovery. Continuity means preserved and causally used computational state; it is not evidence of phenomenal continuity.

## Statistics

Report n, mean, standard deviation, paired mean difference where matched, standardized effect size, standard error/confidence interval where estimable, per-seed trajectories, per-model effects and resource accounting. Do not infer consciousness from a statistically significant behavioural effect.

## Numeric feedback experiment

Run `python -m research.feedback_evaluation` for development seeds 0 to 19.
For the independent synthetic repeat, call `experiment(range(100, 120))`
from `research.feedback_evaluation`. Each arm receives the same 128 values
per seed. Score the next value before updating the forecast. The router
replays all forecasts and uses only past squared errors; this is not a
latency or model-capability comparison.

Mean per-seed root mean squared error on the repeat (lower is better):

| Signal | Feedback | No feedback | Last value | Routed |
|---|---:|---:|---:|---:|
| Persistent change | 0.3325 | 0.3552 | 0.2441 | 0.2490 |
| Transient pulse | 0.2712 | 0.2724 | 0.3599 | 0.2761 |
| Noise | 0.3201 | 0.3145 | 0.4123 | 0.3185 |

Silencing the workspace reproduced the no-feedback forecasts. Feedback
hurt on noise. Routing never beat the best fixed arm for a signal. These
are numeric streams from one generator, not evidence of subjective experience.
Broadcast coverage measures changes in two internal outputs when workspace
input is removed, not successful cross-task transfer. Use `restart_probe`
only with isolated, deterministic, tool-free runtimes and a fresh restore
factory. The older `continuity_probe` checks an in-process pause only.
