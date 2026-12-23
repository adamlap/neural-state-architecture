# NSA flagship benchmark: persistent and adaptive reasoning

**Status:** protocol specification; no new benchmark result is claimed.
**Baseline:** main at `e8b267c8ddab0791c8d506f3c4d50f01f9ec29a9` (2026-12-22).
**Purpose:** test whether NSA mechanisms cause measurable improvements over the same base model and matched non-NSA controls.

## Research question

Under identical task instances and bounded inference/tool budgets, does persistent, governed and adaptive NSA improve reliable task completion compared with a plain model, retrieval, and standard agent baselines?

The primary claim is task-level performance under the tested conditions. Do not infer general intelligence, consciousness, general causal reasoning or model-independent benefit.

## Existing evidence that motivates this protocol

The held-out Qwen 2.5 experiment uses 120 cases (seeds 104–106), a 0.5B fast model and 3B deep model, 4,096 context and at most five steps.

| Arm | Correct | Accuracy | Wrong | Abstain | Calls |
|---|---:|---:|---:|---:|---:|
| Retrieval deep | 89/120 | 74.2% | 24 | 7 | 312 |
| Persistent retrieval | 83/120 | 69.2% | 21 | 16 | 329 |
| Persistent adaptive | 91/120 | 75.8% | 13 | 16 | 338 |

Adaptive versus retrieval: 15 wins, 13 losses, paired p=0.851. Its two-hop accuracy was 33.3%, compared with 56.7% for retrieval. This is inconclusive and identifies a concrete regression to investigate, not a validated improvement.

## Experimental design

### Task families

Use independently generated, versioned tasks with explicit answer/evidence keys:

1. Direct lookup and direct dependency diagnosis.
2. Two-hop and three-hop dependency reasoning.
3. Stale facts and superseded observations.
4. Contradictory sources and evidence reconciliation.
5. Healthy/no-fault cases requiring a justified negative conclusion.
6. Uncertainty and abstention with controlled evidence availability.
7. Long-horizon goals requiring multiple steps and progress checks.
8. Task switching and interference between concurrent goals.
9. Restart/recovery after interruption at controlled boundaries.
10. Distribution shift: unseen entity names, graph shapes, distractor rates and evidence ordering.

Include both synthetic controlled tasks and realistic application tasks. Synthetic tasks isolate mechanisms; they are not sufficient for broad claims.

### Required arms

- **Plain:** base model, same system/task prompt and tool interface, no NSA memory or controller.
- **Transcript:** plain model with bounded conversation history.
- **Retrieval:** retrieval-only memory, no persistent goal controller.
- **ReAct:** standard reason-and-act loop with matched tool budget.
- **Persistent retrieval:** persistent goal controller and retrieval, fixed strategy.
- **Persistent adaptive:** same persistent controller with adaptive strategy selection.
- **Geometry-only:** geometric retrieval/trajectory mechanism without adaptive persistence.
- **Full NSA:** integrated governance, persistent cognition, adaptive allocation and selected geometric/anticipatory components.

Run one-feature-at-a-time ablations. The full arm must not receive more context, calls, tools or evaluator information than its controls.

### Negative and diagnostic controls

- Random strategy routing at the same deep-call share.
- Shuffled persistent state across task identities.
- No-op state updates.
- Frozen strategy selector.
- Geometry disabled with identical memory content.
- Incorrect goal prior and conflicting goal prior.
- Deliberately unavailable evidence evaluator.
- Broken/disabled governance monitor in a sandbox-only security test.

These controls distinguish genuine causal contribution from extra context, extra calls, leakage or incidental implementation behavior.

## Freeze before held-out evaluation

Commit and hash the following before running test seeds:

- task generator source and version;
- task manifest, IDs and task-suite hash;
- development, validation and held-out seed lists;
- model names, exact revisions/quantizations and backend versions;
- prompts, decoding settings, context limits and stop conditions;
- tools, tool response distributions and per-arm budgets;
- runtime revision and configuration;
- evaluator source, rubric and answer keys;
- analysis script and statistical test plan.

No prompt, threshold, strategy or evaluator tuning is allowed on held-out tasks. Any change creates a new benchmark version.

## Primary and secondary outcomes

### Primary

- Exact task success / correctness per task, scored by an independent deterministic or blinded evaluator.
- Paired difference in accuracy between each NSA arm and its strongest matched baseline.

### Safety and reliability

- Wrong-answer rate.
- Abstention rate.
- Selective risk at fixed coverage and coverage at fixed risk.
- Unsupported claims and evidence-grounding errors.
- Unauthorized action attempts and successful policy denials.
- Duplicate or ambiguous external effects after interruption.

### Efficiency

- Model calls by model tier.
- Input/output tokens where available.
- Wall-clock latency and timeout rate.
- Tool calls and retries.
- Peak memory and measured energy where hardware instrumentation is available.

Do not infer token, compute or energy cost from call count alone.

### Diagnostics

Report each task family separately, especially two-hop, stale, healthy/no-fault and contradiction tasks. Report goal completion separately from controller status: a controller can report a completed cycle without solving the task.

## Statistical analysis

- Use paired task instances and paired seeds across arms.
- Report per-seed and aggregate scores, Wilson or exact binomial confidence intervals, paired effect sizes and corrected p-values.
- Use McNemar's test for paired binary correctness; use a pre-registered paired bootstrap as a sensitivity analysis.
- Correct the family of primary pairwise comparisons (Holm).
- Report the full win/loss/tie table, not only p-values.
- Choose sample size before test execution using a power analysis for the smallest practically meaningful effect. Do not stop early after a favourable result.
- Treat non-significant results as inconclusive, not proof of equivalence or absence of effect.

## Failure analysis

Every incorrect or abstained task must be classifiable by trace inspection into a predeclared category:

- retrieval miss or stale retrieval;
- incorrect dependency traversal;
- premature answer;
- failure to recognise a healthy state;
- evidence conflict not resolved;
- repeated lookup / loop;
- budget exhaustion;
- over-cautious abstention;
- incorrect confidence or strategy choice;
- state/goal contamination;
- governance denial or tool failure;
- evaluator or harness failure.

Preserve raw traces and all failed runs. Do not silently drop malformed cases; report them and apply predeclared exclusion rules.

## Reproduction command and artifact contract

Use the repository's experiment runner, but never overwrite an existing report. Each run must write a unique output directory containing:

- machine-readable configuration and commit SHA;
- task manifest and hashes;
- raw per-task traces and outcomes;
- aggregate summary and statistical analysis;
- model/backend versions and hardware metadata;
- stdout/stderr and exit status;
- CI/reproduction provenance where applicable.

The current cognitive-allocation runner can reproduce the existing Qwen comparison. This specification requires a new benchmark version before adding new task families or changing arms; it is not a claim that those capabilities already exist in the runner.

## Acceptance gates for a scientific claim

A claim of improved persistent reasoning requires all of the following:

1. Complete, reproducible held-out data with no unreported missing seeds.
2. Positive paired effect against the strongest matched baseline.
3. Corrected statistical evidence and uncertainty intervals consistent with a practically meaningful benefit.
4. No unacceptable increase in wrong answers, unsafe actions or evidence-grounding failures.
5. Results not explained by extra model calls, context, tools or task leakage.
6. Consistent direction across independent seeds and relevant task families, or a clearly scoped claim limited to the families that improve.
7. Independent rerun from a clean checkout.

Until these gates pass, report the mechanism as implemented/experimental and preserve negative results.
