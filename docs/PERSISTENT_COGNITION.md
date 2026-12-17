# Persistent Cognition

NSA's persistent cognition layer keeps an objective active across multiple
governed cognitive cycles. It is an orchestration layer over
`UnifiedCognitiveRuntime`, not a second model, state store or authority system.

## Why this exists

The unified runtime already retains goals, beliefs, observations, predictions,
information needs, memory, prediction outcomes and adaptive reasoning-depth
performance. The continuous cognitive engine already provides opt-in
wall-clock scheduling. What was missing was an explicit controller that owns
one objective over time and decides whether to continue, pause, stop, retry or
finish it.

## Lifecycle

`PersistentCognitionRunner` repeatedly calls `UnifiedCognitiveRuntime.step()`
with the same objective and a stable goal ID. After every successful cycle it
passes the new runtime state and step result to an application-supplied
`is_complete(state, step)` predicate. It continues until that predicate
confirms completion or a pause, stop, error limit or resource budget is reached.

The runner supports:

- **Continue:** successive cycles see the runtime's accumulated cognitive state.
- **Retry:** transient model/runtime exceptions are recorded and retried with a
  bounded consecutive-error count and configurable backoff.
- **Pause:** finish the current cycle, then checkpoint without marking success.
- **Resume:** construct a new runner with the prior controller checkpoint and
  the separately restored runtime state.
- **Stop:** terminate without claiming the objective was completed.
- **Budget:** cap cycles and wall-clock duration for each run invocation.
- **Checkpoint hook:** persist controller metadata and the paired detached
  `CognitiveRuntimeState` after every cycle.

## Minimal example

```python
runner = PersistentCognitionRunner(
    runtime,
    PersistentGoal("research-42", "Investigate and compare three approaches"),
    is_complete=lambda state, step: independently_verified(state),
    checkpoint_writer=save_goal_and_runtime_state,
)

result = await runner.run(max_cycles=100, max_duration_seconds=3600)
```

The completion predicate belongs to the application or evaluation harness.
A model saying "I'm finished" is not sufficient evidence of completion.

## Persistence contract

`PersistentGoalCheckpoint` stores goal identity, lifecycle status, cumulative
cycle count, retry count, timestamps, last runtime revision and last error.
It deliberately does not attempt to serialize arbitrary model, tool, callback
or runtime objects.

The checkpoint writer receives both this controller checkpoint and a detached
runtime-state snapshot. Deployments must persist both atomically (or use a
transaction/version check) and restore runtime state before constructing a
runner with the checkpoint. A controller checkpoint without its matching
runtime state is not a complete recovery point.

## Safety and resource boundaries

- The runner does not receive or modify canonical hard authority.
- All actions still pass through the unified runtime's independent authorizer
  and explicitly supplied executor. The default authorizer denies actions.
- The model cannot mark its own goal complete; completion is checked by the
  injected predicate.
- Cycle and wall-clock budgets bound each invocation. Consecutive errors fail
  closed after the configured limit.
- Pause and stop are observed between cognitive cycles; an in-flight model
  request is not forcefully interrupted.
- A checkpoint hook failure propagates rather than silently claiming durable
  progress.
- Persistent cognition is opt-in. It does not create an always-on background
  service by itself; deployment code decides when to schedule or resume runs.

## Next stages

1. Connect the controller checkpoint hook to the existing trajectory journal
   and a versioned runtime-state codec for atomic recovery.
2. Add progress/stall detection using objective-specific evidence rather than
   model self-report.
3. Add strategy-change proposals backed by measured attempt outcomes.
4. Benchmark completion quality, recovery, cost, latency and resource use
   against ordinary one-shot and bounded-loop baselines.


## Objective-grounded progress feedback

The runner can optionally accept an application-owned progress evaluator and a
PersistentProgressMonitor. After each cognitive cycle, the evaluator returns a
ProgressSignal based on checked evidence, resolved hypotheses, or measured
uncertainty reduction. The monitor detects stagnation and repeated strategies.

The resulting assessment is included in the next cycle's context metadata as a
non-binding hint. It can suggest an alternative strategy, but it cannot select
or execute tools, grant permissions, or mark the goal complete. Completion
remains controlled by the separate is_complete predicate.

When enabled, the monitor snapshot and latest assessment are included in the
goal checkpoint. On resume, provide a monitor configured with the same policy;
the runner restores its bounded history before continuing. See
PERSISTENT_PROGRESS.md for the evaluator contract and examples.


## Geometric strategy learning

The runner can optionally accept a GeometricStrategySelector. It uses a
bounded default cognitive context encoder, which can be replaced with an
application-owned strategy_context_encoder. When the progress evaluator also
supplies a measured strategy_reward (and optional normalized strategy_cost),
the selector learns which allowlisted strategies worked in similar cognitive
contexts. It uses a bounded geometric similarity history and an exploration
bonus, then places the recommendation into the next cycle's context metadata.

The selector is advisory only. It cannot invoke tools or change authorization.
Its snapshot is included in the persistent-goal checkpoint and must be restored
with the same configured strategy set and policy. See
PERSISTENT_STRATEGY_LEARNING.md for the reward contract, example and limits.
