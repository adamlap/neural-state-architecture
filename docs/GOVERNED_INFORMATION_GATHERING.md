# Governed information gathering and evidence feedback

NSA can turn an information need into a retrieval proposal through
`InformationSeeker`. The seeker only selects a registered, reversible,
non-side-effecting tool. The selected action still passes through the runtime's
independent `ActionAuthorizer`; it executes only when an explicit
`ActionExecutor` is supplied. The authorization decision is written to the
audit log before execution.

## Independent usefulness evaluation

`UnifiedCognitiveRuntime` accepts an optional
`evidence_evaluator(question, tool_result)` callback. It may be synchronous or
asynchronous and returns `True`, `False`, or `None`:

- `True`: the application evaluator considers the result useful for the need.
  The need is retired.
- `False`: the result was not useful. The observation is retained and the need
  stays open for a later retry.
- `None`: usefulness is unknown. The observation is retained and the need
  stays open.

The outcome is exposed as `CognitiveRuntimeStep.evidence_useful`, attached to
the gathered observation, and recorded in the hash-chained audit log. Evaluation
runs after the observation is committed and outside the state lock; synchronous
callbacks are offloaded to a worker thread, while asynchronous callbacks are awaited. If the
evaluator raises, the result is retained as an observation with unknown
usefulness and an evaluation-error audit entry.

This callback is an application-owned evaluation boundary, not a model self-
rating. It does not grant tool permissions, authorize execution, or promote
retrieved content to verified memory. Tool results remain observations; an
application must separately create and add a `MemoryRecord` with evidence
provenance and an appropriate validation status if it wants durable memory.

Without an evaluator, legacy behavior is preserved: a successfully executed
information-seeking action retires its need, but its result remains unverified
observation data. Configure an evaluator when downstream quality measurement
matters.
