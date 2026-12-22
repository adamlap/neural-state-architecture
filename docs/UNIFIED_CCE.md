# Unified CCE transaction architecture

This document defines the convergence point for NSA state, cognition and continuous execution.

## Canonical invariant

**Model cognition proposes. Policy and authority govern. Safety validates. Structural validation validates state transitions. Effects execute only after all configured gates pass. Canonical state commits once.**

```text
observation → belief → prediction/self-model → prediction error
→ information need → deliberation → policy → capability verification
→ immutable safety kernel → structural validation → effect prepare
→ capability consume → effect commit → canonical state commit
→ provenance / trajectory
```

Hard authority can only change through an explicitly authorized `StateTransition`. Soft cognitive channels may evolve, but they never grant hard authority.

## Converged components

- `CanonicalState`: stable typed state boundary.
- `TransitionProposal` / `TransitionReceipt` / `TransitionValidator`: atomic proposals, validation and state digests.
- `CapabilityAuthority`: authenticated capability lifecycle with separate verify/consume operations.
- `CapabilityConstraintEvaluator`: typed target, scope, risk, resource and rate constraints.
- `ImmutableSafetyKernel`: deterministic reference monitor.
- `CognitiveTransactionEngine`: canonical transaction coordinator.
- `CognitiveLoop`: observe → believe → predict → error → information seeking → deliberate → govern → commit.
- `TwoPhaseExecutor`: explicit prepare/commit/abort/compensate boundary for non-idempotent effects.
- `TrajectoryJournal`: optional append-only JSONL persistence with v3 canonical-JSON hash chaining, complete state snapshots when enabled, typed trajectory replay and explicit legacy-v2 opt-in.
- `OmegaFeedbackAdapter`: one-way projection of rich neural/self-model telemetry into governed canonical proposals.
- `CanonicalOmegaAdapter`: explicit CanonicalState → Omega bridge.
- `SixLayerCanonicalAdapter`: neural substrate output is a proposal, never an authority path.
- `NSARuntime.canonical_cce`: public runtime access to the canonical transaction plane and trajectory.

## Capability lifecycle

1. **Verify** — authenticate action, tier, expiry, replay status and signed constraints.
2. **Govern** — policy, safety and structural gates may reject without consuming the nonce.
3. **Consume** — all required capabilities are re-verified and consumed immediately before effect commit.

Multiple required capabilities are verified before any are consumed, preventing partial consumption when one capability is invalid.

## Typed capability constraints

Signed constraints can express maximum risk, reversible-only actions, target allow-lists, scope allow-lists, maximum resource cost and bounded calls per time window. Constraint evaluation only narrows an authenticated capability; it never grants authority.

## Two-phase effects

Non-idempotent integrations can implement `prepare`, `commit`, `abort` and `compensate`. Preparation occurs only after governance and structural validation. Capability consumption occurs immediately before effect commit. If effect commit fails, canonical state does not commit. If an unexpected canonical commit failure occurs after an effect succeeds, the engine requests compensation and records the effect receipt.

Legacy callables remain supported, but integrations with externally visible side effects should use `TwoPhaseExecutor`.

## Neural / Omega boundary

The neural six-layer substrate remains useful for simulation, epistemic reasoning and self-modeling, but it is not the canonical state owner. `CanonicalOmegaAdapter` provides a one-way representation bridge. `OmegaFeedbackAdapter` turns epistemic/self-model telemetry into a `TransitionProposal` that must pass canonical gates.

No tensor output can directly mutate canonical hard authority.

## Information seeking

High uncertainty is represented explicitly through `InformationNeed`. `InformationSeekingPlanner` can generate a governed evidence-gathering candidate when no ordinary candidate is available. Information gathering remains subject to policy, capability, safety and structural validation.

## Durable replay

Trajectory records can persist complete canonical state under versioned `nsa.canonical-state.v2`. The codec reconstructs semantic data, hard authority, soft state, provenance, goals and logical step. Journal schema v3 adds a canonical JSON hash chain over record metadata, receipts, events and optional state snapshots. Restore verifies the chain, reconstructs typed events and receipts, checks event IDs and transition-receipt continuity, and restores the event counter. Legacy journal schema v2 has no historical hash chain and requires explicit allow_legacy=True for state/replay recovery. Non-JSON semantic objects are rejected rather than silently serialized lossily.

The hash chain detects edits/reordering in a retained file but has no external trusted anchor; whole-file replacement and tail truncation are not prevented. Journal locking is process-local, not multi-process. Journal append follows the in-memory state transition, so this is not an atomic commit protocol for external effects. The bounded intake queue is still volatile, and uncertain external-effect recovery is not implemented.

## PyTorch isolation

Canonical `nsa`, `nsa.core`, `nsa.cce` and `nsa.cognition` imports no longer eagerly load tensor-based substrate/Omega modules. Neural integrations are lazy and activate only when explicitly requested, keeping the control plane suitable for deterministic lightweight deployments.

## Production key management

`CapabilityAuthority.from_environment()` requires an explicit `NSA_CAPABILITY_MASTER_SECRET` (configurable variable name). With no key, an authority uses a fresh random secret, so its tokens are valid only inside that process.

## Verification strategy

The hardening suite covers state codec round-trips, journal reconstruction, typed capability constraints, rejected-policy nonce preservation, two-phase effect ordering and neural import isolation, in addition to the existing adversarial governance suites.

CI remains authoritative for the complete repository verification; this integration environment cannot execute the GitHub checkout locally.


## Durable intake profile

The default CCE intake queue remains in-memory. Applications that need restart-safe submission can configure a separate `TrajectoryJournal` and `DurableIntakeJournal`:

```python
runtime = NSARuntime(
    backend,
    journal=TrajectoryJournal("state/trajectory.jsonl"),
    intake_journal=DurableIntakeJournal("state/intake.jsonl"),
)

intake_id = runtime.submit_tick(TickInput(observation={"source": "sensor"}))
```

Submission is acknowledged only after the accepted intake record is fsynced. The runtime returns a stable intake ID, applies queue backpressure before acknowledgement, and records a durable claim before execution. Durable intake requires a stateful, fsync-enabled trajectory journal; both logs fsync their appends and newly created files use POSIX mode 0600 where supported. Sync, async and scheduler drains correlate the ID into committed or rejected CCE trajectory events. Processed status is appended only after the trajectory record is written.

On restart, call `restore_latest()` before submitting or executing work. The runtime restores the verified trajectory, requeues accepted inputs in FIFO order, reconciles claimed IDs found in the trajectory, and quarantines unmatched claims as uncertain. If continuous mode was requested, its scheduler starts only after successful recovery. The public facade exposes `pending_intake_ids`, `uncertain_intake_ids`, `intake_recovery_required` and `resolve_uncertain_intake()`.

An uncertain input is never automatically retried. The caller must explicitly confirm that it was applied or not applied; confirming not-applied requeues it at the tail. This decision can still duplicate an external effect if the assessment is wrong. The intake log and trajectory log are separate files, so they are reconciled rather than atomically committed together. This profile does not provide exactly-once effects, cross-process writers, rollback resistance or protection against whole-file replacement/tail truncation. Without an intake journal, the existing volatile queue behavior remains unchanged.
