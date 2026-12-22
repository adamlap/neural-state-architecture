# CCE durable intake and recovery contract

**Status:** [PR #136](https://github.com/adamlap/neural-state-architecture/pull/136)
merged as `d9a3617`. The default queue remains volatile. With durable intake,
live and restored ticks use the same decoded payload, including nested values.

## 1. Why this is separate from the trajectory journal

The trajectory journal records state transitions after the canonical transaction has produced a result. Intake records describe work accepted before execution. They have different lifecycles and must not be conflated.

The intake journal must be written before the caller receives an acknowledgement. The CCE trajectory remains the evidence that a claimed input reached a recorded transaction result. Recovery reconciles the two logs; it does not assume that two separate files can be committed atomically.

## 2. Intake state machine

```text
accepted ──claim──> claimed ──recorded in CCE trajectory──> processed
                         │
                         └──restart without matching trajectory──> uncertain
                                                                         │
                                 operator confirms applied ──────────────┤──> processed
                                 operator confirms not applied ─────────┘──> accepted
```

- **accepted:** payload has been validated, appended and fsynced. The caller may receive the intake ID. This is the only automatically replayable state.
- **claimed:** the runtime durably records that it is beginning execution. The item is removed from the pending queue only after the claim record is durable.
- **processed:** a matching transaction result is present in the verified CCE trajectory, or an operator explicitly confirms that the input was applied.
- **uncertain:** execution was claimed but no matching transaction result can be established. It is never automatically replayed.
- **explicit resolution:** an operator may confirm that an uncertain input was applied, or confirm that it was not applied and return it to the accepted queue. This is a deliberate duplicate-effect risk decision, not an automatic retry.

**Important distinction:** `processed` can mean a recorded rejection, a
commit, or an operator resolution. Check the provider separately to establish
whether an effect succeeded or was compensated.

The `DurableIntakeJournal` implements the state machine and strict JSON payload validation. `CanonicalCCERuntime.submit()` fsyncs acceptance; explicit sync/async ticks in durable mode are routed through that queue; sync/async/scheduler drains fsync claims; and canonical transaction events carry the intake ID for recovery reconciliation. `NSARuntime` exposes `submit_tick()`, `restore_latest()`, pending/in-flight/uncertain IDs, read-only intake status and explicit uncertain resolution. The canonical runtime keeps both journal writer objects private; callers cannot mutate journal state through runtime attributes. A journal-backed runtime requires stateful trajectory snapshots and must call `restore_latest()` before accepting or executing work after restart; an enabled continuous scheduler is deferred until recovery succeeds.

## 3. Required runtime integration

The integration must:

1. [x] Accept a stable `intake_id` and fsync an accepted record before acknowledging submission.
2. [x] Enforce the configured queue bound before persisting/acknowledging a new item.
3. [x] Restore accepted items in FIFO order. Claimed items remain blocked until reconciliation.
4. [x] Fsync a claimed record before invoking any cognitive or external effect.
5. [x] Propagate `intake_id` into the canonical transaction proposal and a durable CCE trajectory event for both committed and rejected outcomes.
6. [x] Append processed status only after the corresponding trajectory record has been successfully appended.
7. [x] On restore, replay and verify the CCE trajectory, reconcile claimed intake IDs against those events, and mark unmatched claims uncertain.
8. [x] Expose pending and uncertain IDs without exposing mutable journal internals.
9. [x] Require explicit operator resolution before an uncertain input is retried.
10. [x] Reject payloads that cannot be represented as deterministic JSON before acknowledgement. No silent lossy conversion is allowed.

A crash between the trajectory append and the intake terminal record is recoverable: the matching intake ID in the verified trajectory reconciles the claimed item to processed. A crash before a matching trajectory event leaves the item uncertain.

## 4. Payload and ordering contract

The durable profile accepts only deterministic JSON values: null, booleans, finite numbers, strings, arrays/tuples and mappings with string keys. Unsupported Python objects are rejected before acceptance. The serializer must preserve the typed `ActionCandidate` fields and reconstruct them explicitly.

Accepted entries are ordered by their durable acceptance sequence. Requeued uncertain entries receive a new acceptance sequence and therefore enter at the tail. Queue capacity applies to accepted/pending entries, not historical terminal records.

## 5. Effect ambiguity and non-goals

This contract deliberately does **not** promise exactly-once execution.

A claimed input may have invoked an external effect even when no CCE trajectory record exists. On restart it is uncertain, not safe to retry. Integrations should use idempotency keys and reconciliation APIs where available. If an external provider cannot answer whether an effect occurred, the operator must decide how to resolve the uncertainty.

The intake and trajectory journals are separate plaintext JSONL files. Newly created files use POSIX mode 0600 where supported; existing file permissions are not changed, and encryption/retention are the deployment's responsibility. Hash chains detect edits/reordering in retained files but have no external trusted anchor, so whole-file replacement and tail truncation are not prevented. Their locks are process-local; multiple processes or independent writers sharing a path are unsupported. Fsync protects each journal append against ordinary process termination, but it does not create an atomic transaction across the intake log, external provider, canonical state and trajectory log.

### Optional provider reconciliation

Pass `RecoverableEffectExecutor(path, provider, lookup)` from
`nsa.cce.effect_recovery` as `effect_executor` to `NSARuntime` or
`CanonicalCCERuntime` alongside both journals. Keep a separate protected
SQLite file per trusted single writer. Retain all three stores and the same
provider configuration across restarts. Requests and results are plaintext
JSON. The provider factory receives a stable key and must return a two-phase
effect that deduplicates commits by that key. Preparation must not apply an
effect. Only one effect per intake is supported.

1. Call `runtime.restore_latest()` before accepting work after a failure.
2. For an uncertain ID with an effect record, call `effects.reconcile(id)`.
    The lookup must return `applied`, `not_applied`, or `unknown`. Only return
    `not_applied` when no outstanding request can still take effect.
3. Call `runtime.resolve_uncertain_intake(id, outcome=verdict)` only for a
    definitive verdict. `applied` closes the intake without replaying state.
    `not_applied` queues it again. If no intent exists for an action-bearing
    input, resolution queries the provider before allowing either outcome.
    Leave unknown or conflicting results blocked. Compensation failures require
    provider-specific intervention.

Async calls run the synchronous two-phase transition on a worker thread.
Callbacks must be thread-safe and enforce their own timeouts. Cancellation
doesn't stop a provider request. The writer stays reserved until it finishes.
The local receipt, provider, and two journals aren't an atomic transaction.

## 6. Acceptance gates before calling the runtime queue durable

- [x] Runtime submission fsyncs before acknowledgement and enforces backpressure.
- [x] Sync, async and scheduler drains claim and process in the same FIFO order.
- [x] Intake IDs appear in committed and rejected CCE trajectory records.
- [x] Exception-based crash-window injection covers acceptance before claim, after claim, during an external effect, after provider success but before canonical state commit, after in-memory state commit but before trajectory append, and after trajectory append but before terminal intake append. Recovery after a truncated intake tail is also tested across a second restart. These tests exercise failure boundaries, not an actual power-loss/SIGKILL test on every filesystem.
- [x] Recovery automatically requeues accepted entries, reconciles processed entries, and quarantines unmatched claims as uncertain.
- [x] Explicit resolution is audited and tested; uncertain entries are never retried by default.
- [x] Multi-process writers are explicitly excluded by the single-writer deployment contract.
- [x] Public API and migration behavior are documented; the legacy in-memory queue remains the default volatile profile when no intake journal is configured.


## 7. Crash-injection evidence and current API boundary

The integration tests currently exercise these restart windows:

| Failure window | Expected recovery | Test |
| --- | --- | --- |
| After accepted+fsync, before claim | Requeue in FIFO order | `test_restart_requires_restore_and_replays_accepted_inputs_in_fifo_order` |
| After claim, before a matching trajectory event | Quarantine as uncertain; never auto-retry | `test_claimed_input_without_matching_trajectory_becomes_uncertain_not_pending` |
| After in-memory state commit, before trajectory append | Restore last durable state and quarantine the intake as uncertain | `test_crash_after_state_commit_before_trajectory_append_becomes_uncertain` |
| After trajectory append, before intake terminal append | Reconcile as processed from the trajectory receipt | `test_restart_reconciles_crash_after_trajectory_append_before_intake_terminal` |
| Intake journal tail loses claim/terminal records but retains acceptance | Reconcile from trajectory, then survive a second restart | `test_truncated_intake_tail_reconciliation_survives_a_second_restart` |

The matrix now covers all named application-level failure windows using exception-based fault injection. It is not a hardware power-loss test; filesystem/device guarantees still depend on the operating system and storage stack. Provider effects may have occurred even when the runtime cannot prove the outcome, so unmatched claims remain uncertain.

Both journal writer objects are private implementation details of `CanonicalCCERuntime`. Public diagnostics expose pending, in-flight, uncertain and trajectory-correlated processed IDs plus per-ID status; they do not expose append/claim/resolve methods. This is an API boundary, not a Python sandbox or security boundary.
