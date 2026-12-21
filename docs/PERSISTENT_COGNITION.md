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
- **Retry:** the runner can retry a step error only if the runtime revision
  hasn't changed. It applies a consecutive-error limit and configurable backoff.
- **Pause:** finish the current cycle, then checkpoint without marking success.
- **Resume:** construct a new runner with the prior controller checkpoint and
  the separately restored runtime state.
- **Stop:** terminate without claiming the objective was completed.
- **Budget:** cap cycles and wall-clock duration for each run invocation.
- **Checkpoint hook:** persist controller metadata and the paired detached
  `CognitiveRuntimeState` after every cycle.

## Minimal example

In an async function, supply your runtime, completion check, and writer:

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

You control scheduling, authorization, and the budget for each run.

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

## Governed resume

Pass a `GovernedCognitiveRuntime` to the runner to use the reference monitor
for memory admission and tool execution. The runner supplies goal, cycle,
error, progress and strategy hints. The wrapper reserves geometric recall for
records admitted through the monitor.

You can reuse a live governed runtime with its matching checkpoint. For a
process restart, use the local writer below with **one trusted owner and one
writer**. Serialize access yourself. Local restart doesn't support shared
memory, multiple principals, or runtime geometry (`geometry_embedder`).
Revocation in a live session doesn't erase previously saved copies.

The writer atomically replaces one version 1 JSON file containing the goal
checkpoint, runtime state, local monitor records, and context. It keeps no
previous generation. Owner, goal, record, and revision checks detect
inconsistencies, but don't authenticate the file or prevent rollback. Use a
private local directory and protect backups too. The file is **plaintext**.
Keep secrets out of tasks, memory, observations, tool arguments and results,
and error messages. Don't rely on automatic redaction.

### Try a restart

From the checkout root in an active Python 3.10 or later virtual environment,
use the scripted disk check. You don't need Ollama for these steps.

1. Install the checkout with `python -m pip install -e .`.
2. Choose a new file in a trusted directory. Withhold both grants:

   ```bash
   nsa-local --deny --save "$HOME/.nsa/system-check.json"
   ```

   Expect `allowed=False` and exit `3`. Denial uses the single cycle without
   completing the goal, so the saved status is `budget_exhausted`.
3. Run a new process without `--deny`:

   ```bash
   nsa-local --resume "$HOME/.nsa/system-check.json"
   ```

   The command registers both read tools and grants them anew. Expect
   `allowed=True`, a disk reading, and exit `0`. It updates the same file to
   `completed`. Include `--deny` again to withhold both grants instead.

Use `--json` for a structured outcome. Exit codes describe the invocation,
not the stored lifecycle status:

| Exit | Meaning |
| --- | --- |
| `0` | `completed`: a tool returned a string. |
| `1` | `failed`: check the error, including file or restore errors. |
| `2` | Invalid command arguments. |
| `3` | `denied`: authorization denied the request. |
| `4` | `no_result`: no result and no recorded denial, for example, an abstention. |

`--save` refuses existing paths. `--resume` requires a regular file, not a
symlink, and accepts only a `budget_exhausted` `system-check` goal. Don't
combine these flags or override the saved task with `--task`. For a custom
task, supply `--model` again on resume.

### Use the local writer

In your async application, supply the model, tool specifications, current
`NSAPolicy`, and read function. Use a fresh path for a new goal. Unlike the
CLI's `--save`, the API writer replaces an existing file.

```python
from nsa import GovernedCognitiveRuntime, PersistentCognitionRunner, PersistentGoal


async def run_check(path, model, tools, policy, disk_space, *, resume=False):
  if resume:
    runtime, checkpoint = GovernedCognitiveRuntime.restore_local(
      path, model, tools=tools, policy=policy
    )
    goal = checkpoint.goal
  else:
    runtime = GovernedCognitiveRuntime.local(model, tools=tools, policy=policy)
    checkpoint = None
    goal = PersistentGoal("disk-check", "How much disk space is free?")

  runtime.monitor.register_tool("disk_space", disk_space)
  if resume:
    runtime.monitor.allow_tool("local", "disk_space")
  runner = PersistentCognitionRunner(
    runtime,
    goal,
    checkpoint=checkpoint,
    checkpoint_writer=runtime.checkpoint_writer(path),
    is_complete=lambda state, step: (
      step.action_executed and isinstance(step.action_result, str)
    ),
    max_consecutive_errors=1,
  )
  return await runner.run(max_cycles=1, max_duration_seconds=30)
```

This example assumes a model that selects `disk_space` and an operator who
approves that read on the second run. Check the saved goal before granting
access. Restore creates a fresh session without tool implementations or
grants. Supply the same principal (default `local`) and your current policy
on every restore. Omitting `policy` selects a new default `NSAPolicy`, not
the previous policy. Don't pass `initial_state` to `restore_local()`.

Resume a `paused` or `budget_exhausted` goal with `resume=True`. Each `run()`
gets a new cycle and time budget. `total_cycles` accumulates across runs, but
doesn't count failed step attempts. Time checks don't interrupt in-flight
calls. Enforce any overall time, token, or spending budget separately.

### Recover from errors

Stop the writer and preserve the file before attempting recovery. Atomic
replacement doesn't make tool execution exactly once.

- **Interrupted run or write failure:** The runner writes `running` before
  work. `restore_local()` rejects that status. A writer error propagates and
  can leave an older file. Check external effects before retrying, even if
  the command reports zero cycles. Reconcile uncertain actions manually.
  Use idempotent tools or application-level deduplication for retries.
- **Invalid or mismatched snapshot:** Check the path, owner, software version,
  and configuration. Fix storage permissions or space issues. Use a trusted,
  compatible backup or start a new goal after reconciliation. Don't edit the
  status, owner, or revision to bypass validation.
- **Terminal goal:** The runner won't resume `completed`, `stopped`, or
  `failed`. Resolve any underlying error and use a new goal and path for
  further work.

### Migrate or roll back

Before upgrading, stop writes and back up the entire file with the matching
application version and configuration. Test the new version on a private
copy. There's no automatic migration from a controller-only checkpoint,
standalone runtime state, or an unsupported schema. Start a new governed goal
and admit verified inputs through the monitor if no compatible file exists.

To roll back, stop the new writer, reconcile actions since the backup, and
restore the previous software and its matching file together. Reapply current
policy and grants. Restoring an older file doesn't undo external actions.

## Compare incident conditions

Use a fresh output path and a development seed to compare the same incidents
with the same larger model and maximum number of calls:

```bash
python -m experiments.cognitive_allocation.run_evaluation \
  --governed --seeds 1 --per-shape 10 --max-steps 5 \
  --arms retrieval_deep persistent_retrieval persistent_adaptive \
  --out results/persistent-incidents-dev.json
```

`persistent_retrieval` changes only the loop controller. `persistent_adaptive`
adds short-history anticipation and recommends single or batch lookups based
on distinct component reports gained within the incident. It never sees the
answer key during selection. The model can ignore recommendations. A completed
goal means an answer was submitted; compare `correct`, unanswered cases,
calls and elapsed time separately. Equal call limits do not imply equal token
cost. These conditions do not isolate the effects of each adaptive mechanism.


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
