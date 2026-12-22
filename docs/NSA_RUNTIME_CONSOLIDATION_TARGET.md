# NSA runtime consolidation target

**Status:** implementation target aligned with accepted `PLAN.md`, ADR-017 and ADR-018. This is not a new ADR and does not resolve any still-proposed policy decisions.  
**Purpose:** turn the source inventory into a single, testable runtime boundary before adding more cognitive capabilities.

## 1. Design rule

NSA should expose one application-facing runtime and one serialized state-commit path. Internal components may have separate state types when they represent genuinely different domains, but no fact may have two competing authoritative owners, and no component may create a second autonomous agent loop.

The accepted public boundary remains `nsa.NSA` / CCE. The cognitive runtime, governance monitor, sensory ingress and persistent-goal controller are components of that application runtime, not competing public runtimes.

## 2. Target component boundaries

```text
Application / API / CLI
        |
        v
nsa.NSA  (stable public facade; lifecycle and compatibility boundary)
        |
        v
Integrated application runtime (one orchestration lifecycle)
        |
        +---- Canonical CCE / serialized commit service
        |       - sole owner of CanonicalState transitions
        |       - one scheduler and ordered commit lane
        |       - authorization, effect lifecycle, provenance and audit
        |
        +---- GovernedCognitiveRuntime
        |       - owns ReferenceMonitor and governed domains
        |       - wraps UnifiedCognitiveRuntime
        |       - model proposes; runtime authorizes and commits
        |
        +---- NSAOperatingRuntime (sensory ingress component)
        |       - bounded event intake and attention
        |       - no second LLM/agent loop
        |       - emits observations to the canonical runtime
        |
        +---- PersistentCognitionRunner
        |       - goal/progress/retry controller only
        |       - no independent cognitive state owner
        |       - checkpoints paired with runtime revision
        |
        +---- Memory and geometric retrieval indexes
                - derived/index state with provenance
                - no competing source-of-truth memory
```

### Component contracts

| Component | Target responsibility | Must not own/do |
|---|---|---|
| `nsa.NSA` | Stable public facade, configuration, lifecycle, compatibility adapters and state snapshots | Start a second transition engine or keep a shadow canonical state |
| Canonical CCE | Sole authority for `CanonicalState` transitions and commit order; sync and async APIs submit to the same writer | Allow sync, async and scheduler paths to mutate separate state copies independently |
| `UnifiedCognitiveRuntime` | Cognitive proposal, retrieval, allocation, belief/need updates and typed decision output | Treat model output as authority; execute effects while holding the canonical state lock |
| `GovernedCognitiveRuntime` | Reference monitor, ownership domains, authorization, lineage, audit and policy mediation around the cognitive runtime | Start a parallel agent loop or duplicate the canonical state |
| `IntegratedCognitiveRuntime` | Internal composition adapter that wires governance, cognition, sensory ingress and persistence into the public runtime | Remain a second application-facing runtime with an independent lifecycle |
| `NSAOperatingRuntime` | Sensor event intake, bounded queues, attention and conversion to observations | Maintain private long-term cognitive memory or execute autonomous LLM actions |
| `PersistentCognitionRunner` | Goal scheduling, progress assessment, bounded retries, pause/stop and completion checks | Own a second copy of cognitive state or claim persistence without a paired runtime checkpoint |
| `SensoryAssistant` | Thin API/language adapter over the integrated runtime | Construct its own `NSARuntime`, private cognitive queues, duplicate histories or parallel locks |
| Legacy `CognitiveRuntime` / `NSALocalRuntime` | Compatibility during migration, with explicit legacy status | Receive new features or be used as alternate production runtime paths |

## 3. State ownership rules

Separate state types are acceptable only when their semantics and owners are explicit.

| State domain | Authoritative owner | Other representations |
|---|---|---|
| Canonical hard/soft state, goals and transition history | Canonical CCE | Immutable snapshots and read models only |
| Cognitive beliefs, observations, predictions, information needs and allocation state | One `UnifiedCognitiveRuntime` instance, mediated by `GovernedCognitiveRuntime` | Read-only views for API, UI and controller |
| Governance identity, owned domains, policy decisions and audit chain | `ReferenceMonitor` / governance kernel | Checkpoint references and audit readers |
| Sensory events and short-lived buffering | `NSAOperatingRuntime` | Events admitted to the canonical runtime; no shadow long-term memory |
| Persistent goal/controller state | `PersistentCognitionRunner` | Paired checkpoint metadata referencing the exact runtime revision |
| Long-term memory | One versioned memory repository after retention policy is resolved | Temporal and geometric structures are retrieval indexes, not independent authorities |
| Geometric embeddings, trajectories and strategy statistics | Governed derived-data stores with encoder/version/provenance metadata | Rebuildable indexes where practical |

`CanonicalState` and `CognitiveRuntimeState` may remain distinct. The requirement is that the mapping between them is explicit, each state domain has one writer, and updates cannot silently diverge. Do not merge memory stores or choose retention/deletion semantics until the relevant proposed ADR decision is accepted.

## 4. Concurrency and effect lifecycle

The current runtime has both executor-under-lock and multiple-CCE-writer risks. The target contract is:

1. Intake is append-only and remains available while a model, tool or evidence evaluator is working.
2. Model proposals, external tool effects and independent evidence evaluation run outside the canonical state lock.
3. Authorization and capability reservation happen before an effect. The reference monitor remains the enforcement point.
4. Every operation carries a monotonic operation ID and the state revision from which it was planned.
5. The canonical writer commits completion events in a defined order. A result is reconciled against the latest state; it must not overwrite observations admitted while the effect was running.
6. Effect lifecycle is explicit: planned, authorized, executing, completed, failed or uncertain. A timeout after an external side effect is not treated as proof that the side effect did not happen.
7. Sync ticks, async ticks, scheduler ticks and restore operations all submit to the same writer/commit-order contract. No public method may bypass it by mutating a transaction engine directly.
8. Audit append and state commit ordering are defined and tested. Failure to audit or commit after an external effect is surfaced as an uncertain operation, not silently retried.

Implementation may use an actor/command queue or another mechanism, but it must satisfy the observable contract above. Do not add a simple blocking lock around slow external work and call that concurrency-safe.

## 5. Checkpoint and recovery contract

A supported restart-safe profile must checkpoint the complete state required to resume the advertised runtime, under one checkpoint ID and commit revision:

- canonical CCE state and trajectory/journal head;
- unified cognitive runtime state;
- governance domain snapshot and audit head;
- persistent-goal/controller state;
- sensory state that is required for continuity;
- memory/geometry references and schema/encoder versions;
- checkpoint format version, owner/profile, monotonic sequence, checksums and component manifest.

Restore must validate the whole manifest and component revisions before exposing the runtime. Partial restore must fail closed or enter an explicit recovery state. Restore creates fresh authority; persisted data does not restore credentials or permissions.

The current local single-owner profile remains the only supported baseline until multi-owner K3 is accepted. Checksums detect accidental corruption; they do not prove malicious rollback resistance. External effects are not exactly-once. A crash after an effect but before its completion record must restore as uncertain and require reconciliation.

## 6. Migration sequence

| Step | Work | Exit test |
|---|---|---|
| M0 | Add failing regression tests for dual CCE state divergence, checkpoint round-trip after canonical ticks, and concurrent sync/async/scheduler/restore operations | Tests reproduce current ambiguity/races deterministically |
| M1 | Define the canonical CCE state API and one-writer contract; make sync, async and scheduler paths use one commit service | No independent mutable transaction-engine copies can commit concurrently |
| M2 | Rewire `NSARuntime` to one canonical CCE owner; make `cce`, `canonical_cce`, `continuous_tick`, `canonical_tick`, `save` and `load_state` coherent compatibility surfaces | Save/restore and API parity tests pass; no shadow canonical state |
| M3 | Put `UnifiedCognitiveRuntime` inside the governed runtime lifecycle and route actions through the canonical commit/effect lifecycle | One cognitive loop, reference-monitor complete mediation, concurrent intake remains live |
| M4 | Integrate sensory ingress and persistent cognition as components of the same application runtime | One scheduler; bounded intake; paired checkpoints; no duplicate state owners |
| M5 | Migrate `SensoryAssistant` to the integrated public runtime | Assistant has no private cognitive memory/agent loop; old behavior parity tests pass |
| M6 | Mark legacy runtime paths deprecated, document migration and remove them only after downstream compatibility tests pass | No production imports of deprecated runtimes; package compatibility tests pass |
| M7 | Expand crash/restart, multi-writer, rollback, retention and deletion tests as ADR decisions permit | Each advertised persistence profile has a verified coverage matrix |

## 7. Release gates

Do not call runtime consolidation complete until all of these are true:

- Exactly one application-facing runtime lifecycle per session.
- Exactly one canonical CCE writer and scheduler per session.
- One authoritative owner for each state domain, with explicit mappings between state types.
- No slow external executor or evaluator runs under the canonical state lock.
- Deterministic ordering tests cover concurrent sync/async/scheduler/restore operations.
- Sensory assistant has no independent agent loop or private cognitive state.
- Save/restore round-trips every state component advertised by the selected profile.
- Uncertain external effects are represented explicitly and never blindly replayed.
- Full tests, package builds and matched baseline experiments pass on the same release commit.

## 8. Explicit non-goals and claim limits

This consolidation does not establish AGI, consciousness, general causal reasoning, universal model independence, malicious rollback resistance, distributed multi-owner correctness or exactly-once external effects. GCS remains opt-in until it beats matched baselines. Multi-owner authority and unresolved retention policy remain governed by their proposed ADRs. New cognitive features should consume this runtime; they must not create another runtime.


## 7. Implementation status after PR #131 (2026-12-22)

PR #131 merged as `e042cb221254206e5501aab7797e02c1a1ee169f`. Its merge-commit CI passed the full suite, focused runtime tests and enabled research checks; package build passed.

| Migration step | Status | Evidence / remaining work |
|---|---|---|
| M0 — deterministic regression tests | **Complete** | Tests now cover dual-view coherence, sync/async overlap, restore races, FIFO intake, bounded queue, and checkpoint refusal. |
| M1 — canonical writer and scheduler | **Partially complete** | One CCE scheduler and serialized sync/async/scheduler writer are in place; low-level engines are private, public scheduler/trajectory views are read-only, and verified journal replay restores events, receipts and event counters. Remaining: the operation gate spans external effects; stateful proposal revision/rebase semantics need work; journal writes are not atomic with external effects. |
| M2 — rewire `NSARuntime` | **Complete for CanonicalState ownership** | `NSARuntime.state` is a read-only view of `CanonicalCCERuntime.state`; `_sync_canonical` and the mirror callback are removed; observations, model responses, stream outcomes and System-One updates use typed CCE transitions. Full runtime checkpointing and cognitive/active state integration remain later gates. |
| M3 — governed cognition lifecycle | **Not started** | Unified runtime and governed runtime still have separate lifecycle/state boundaries. |
| M4 — sensory ingress and persistent cognition | **Not started** | Sensory runtime, persistent controller and complete paired checkpoint remain separate. |
| M5 — sensory assistant migration | **Not started** | Assistant still owns parallel private queues/state and constructs its own `NSARuntime`. |
| M6 — legacy path retirement | **Not started** | Requires downstream compatibility tests and migration plan. |

### Next implementation increments

1. Define and implement durable intake acknowledgements, queue replay and uncertain-operation recovery. Pending work must not be silently lost, and claimed work with ambiguous side effects must not be automatically replayed.
2. Define effect lifecycle states, idempotency/reconciliation hooks and the ordering between effect receipts, canonical commits and journal appends. Do not claim exactly-once effects.
3. Integrate the governed cognitive runtime and sensory/persistent-cognition components into the same lifecycle.


## 8. Implementation status after PR #132 (2026-12-22)

PR #132 merged as `7a98261edc669099e155e56b7ccaf979c670dee8`. Its PR CI passed 1,698 tests (12 skipped, 1 warning), focused runtime checks, CCE invariants, native transformer probe, temporal attention sweep and HSF unit tests; package build passed.

- **M2 — CanonicalState ownership: complete.** The NSARuntime facade no longer owns a mutable CanonicalState mirror. All supported public mutations flow through typed CCE transitions.
- **M1 — Writer boundary: still partial.** Low-level transaction engine handles remain reachable; operation/effect lifecycle and stateful proposal revision semantics need further hardening.
- **Persistence: still partial.** The queue is volatile, journal replay does not restore trajectory history, and save/restore does not cover the full cognitive runtime.
- **Cognitive integration: not complete.** CognitiveState, ActiveCognition, UnifiedCognitiveRuntime, GovernedCognitiveRuntime, sensory ingress and the sensory assistant remain separate state/lifecycle domains.


## 9. Implementation status after PR #133 (2026-12-22)

PR #133 merged as `62900d1ffb90fb926e6bf0987412a924b4130ecf`. Its PR CI passed 1,709 tests (12 skipped, 1 warning), focused runtime checks, CCE invariants, self-state smoke, native transformer probe, temporal attention sweep and HSF unit tests; package build passed. HSF research benchmarks remained opt-in.

- **Public writer boundary:** the transaction engines are private; the scheduler and trajectory are exposed only through read-only views. Direct `set_state` and trajectory mutation are no longer available through the supported runtime API.
- **M1 remains partial:** external effects still hold the writer reservation, and stateful proposal revision/rebase semantics need formalization.
- **Next:** durable intake and uncertain-effect recovery. Full cognitive/sensory/persistent state integration remains later work.


## 10. Implementation status after PR #134 (2026-12-22)

PR #134 merged as 5e7bb06bfde8e6bddc4bd5448f05fd7dc9497298. The PR-head workflow passed 1,716 tests (12 skipped, 1 warning), focused runtime checks, CCE invariants, native transformer probe, temporal attention sweep and HSF unit tests; package build passed. Main post-merge NSA tests, package build and residency smoke all passed.

- **M1 — journal replay: complete.** The v3 hash-chained journal verifies retained records and reconstructs typed trajectory events, receipts and event counters. Legacy v2 recovery requires explicit opt-in.
- **M1 remains partial overall:** stateful proposal revision/rebase semantics are not yet formalized; the writer reservation still spans external effects; journal append is after in-memory state commit; and the journal has no external trusted anchor or cross-process writer lock.
- **Next:** durable intake and uncertain-effect recovery. The in-memory intake queue is still volatile, and no exactly-once external-effect guarantee is made.
- **Cognitive integration remains open:** Unified/Governed runtime, sensory ingress, persistent cognition and the sensory assistant still have separate lifecycle/state domains.

## 11. Integration after PRs #135 and #136

Durable intake now reconciles claims with trajectory receipts. The optional
[effect adapter](NSA_RUNTIME_DURABILITY_CONTRACT.md) adds a separate provider
record. The writer still spans the effect, and neither journal guarantees
exactly-once delivery.

For M3 and M4, pass `persistent_runner=runner` to `IntegratedCognitiveRuntime`
with the same `GovernedCognitiveRuntime` as `runner.runtime`. `step(signals)`
only admits observations. Explicitly call
`await integrated.run_persistent(max_cycles=5, max_duration_seconds=30)` to
advance the goal. With a checkpoint writer, the model receives data-only
`nsa.sensory-evidence.v1` observations. These retain signal values and selected
sources, not arbitrary metadata, region tensors, or the running sensor engine.

- `learn_from_evidence=True` on the runner uses independent evidence verdicts
        as fallback strategy rewards. Supply a progress evaluator, a strategy
        selector, and a governed evidence evaluator. Completion stays independent.
- `working_memory_controls=True` on a local governed runtime enables
        `await runtime.consolidate_memory(keep_last=20)` and
        `await runtime.forget_memory(["note-1"])`. Serialize these calls with goal
        execution and checkpoint afterward. This retires duplicates or selected
        records from active recall. It preserves history, conservative lineage,
        and existing conclusions. It doesn't erase data or verify new knowledge.
        Sharing and geometry are unsupported in this profile.

M3 and M4 remain partial. The canonical CCE journals and governed goal store
have separate recovery boundaries. A shared lifecycle for the assistant and
server, full sensor-state recovery, and legacy retirement remain open.
