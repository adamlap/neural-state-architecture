# CCE durable intake and recovery contract

**Status:** implemented in `CanonicalCCERuntime` and exposed through `NSARuntime` on the `feat/cce-durable-intake-integration` branch; full CI and merge are pending. The default configuration without an intake journal remains volatile.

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

The `DurableIntakeJournal` implements the state machine and strict JSON payload validation. `CanonicalCCERuntime.submit()` fsyncs acceptance; explicit sync/async ticks in durable mode are routed through that queue; sync/async/scheduler drains fsync claims; and canonical transaction events carry the intake ID for recovery reconciliation. `NSARuntime` exposes `submit_tick()`, `restore_latest()`, pending/uncertain IDs and explicit uncertain resolution. A journal-backed runtime requires stateful trajectory snapshots and must call `restore_latest()` before accepting or executing work after restart; an enabled continuous scheduler is deferred until recovery succeeds.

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

## 6. Acceptance gates before calling the runtime queue durable

- [x] Runtime submission fsyncs before acknowledgement and enforces backpressure.
- [x] Sync, async and scheduler drains claim and process in the same FIFO order.
- [x] Intake IDs appear in committed and rejected CCE trajectory records.
- [ ] Crash injection covers before claim, after claim, during effect, after effect, after state commit, after trajectory append and before terminal intake append.
- [x] Recovery automatically requeues accepted entries, reconciles processed entries, and quarantines unmatched claims as uncertain.
- [x] Explicit resolution is audited and tested; uncertain entries are never retried by default.
- [x] Multi-process writers are explicitly excluded by the single-writer deployment contract.
- [x] Public API and migration behavior are documented; the legacy in-memory queue remains the default volatile profile when no intake journal is configured.
