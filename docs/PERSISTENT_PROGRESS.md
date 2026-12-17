# Persistent Progress and Stagnation Detection

**Status:** opt-in experimental capability.

Persistent execution only becomes useful when NSA can tell the difference
between doing more work and actually getting closer to the objective. This
module adds a small, deterministic monitor for objective-grounded progress.

## How it works

An application-owned evaluator emits one ProgressSignal after each completed
cognitive cycle. Signals describe measurable deltas, such as:

- newly acquired evidence;
- hypotheses actually resolved;
- reduction in an externally evaluated uncertainty measure;
- novelty of the latest result;
- the strategy used for the cycle.

The monitor keeps a bounded history, detects a configurable run of stagnant
cycles, notices when the same strategy is being repeated, and can suggest a
different strategy from an application-provided list.

## Important boundary

The monitor does not decide whether the task is complete. It does not trust
model-generated statements such as "I made progress", execute a suggested
strategy, select tools, or grant permissions. The evaluator is responsible for
checking evidence against the task's success criteria. A strategy suggestion
is advisory metadata; the runtime and its existing authorizer remain in
control of any consequential action.

## Recovery

snapshot() returns a versioned, bounded ProgressMonitorSnapshot.
Persist it alongside the persistent-goal checkpoint and the matching runtime
state. Restore it before recording the next cycle. The application owns the
transaction that keeps these pieces consistent.

## Example

    from nsa.runtime.persistent_progress import (
        PersistentProgressMonitor,
        ProgressSignal,
    )

    monitor = PersistentProgressMonitor(
        patience=4,
        strategies=("retrieve_evidence", "decompose", "test_hypothesis"),
    )
    assessment = monitor.record(ProgressSignal(
        cycle=12,
        evidence_added=0,
        hypotheses_resolved=0,
        uncertainty_before=0.72,
        uncertainty_after=0.72,
        strategy="retrieve_evidence",
    ))
    if assessment.stalled and assessment.suggested_strategy:
        # Feed this hint into the next cycle's context; do not execute it as authority.
        print(assessment.suggested_strategy)

## Next integration step

Connect this monitor to PersistentCognitionRunner through an explicit
application-supplied progress evaluator, and persist the monitor snapshot in
the same checkpoint transaction. Keep task-specific measurement outside the
generic runtime: evidence that counts as progress for code generation is not
necessarily progress for research, planning, or physical-world tasks.


For learned strategy selection, an evaluator may additionally provide
`strategy_reward` and `strategy_cost` on the same signal. These are
objective-specific normalized outcome and resource measurements; they are not
used as a substitute for evidence, hypothesis resolution, or uncertainty
reduction in the stagnation detector. See
`PERSISTENT_STRATEGY_LEARNING.md`.
