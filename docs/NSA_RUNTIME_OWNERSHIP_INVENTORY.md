# NSA runtime and state-ownership inventory

**Initial snapshot:** `main` at `00418ff4d8807248c46e72ddac3e15058154cf2b` (2026-12-22). Refreshed through PR #134; current reviewed main is `5e7bb06bfde8e6bddc4bd5448f05fd7dc9497298`.  
**Purpose:** source-based Phase 0 inventory to make the Phase 1 consolidation work concrete. This is an entry-point and state-owner inventory, not yet a complete static import graph of every optional subsystem.

## 1. Runtime entry points found

| Entry point | Source | Role and composition | State owner / persistence |
|---|---|---|---|
| Public `nsa.NSA` / `nsa.NSARuntime` | `nsa/agent.py` | Public application agent. Uses a backend, policy/ingress, optional cognitive and active-cognition substrates, memory retrieval, and continuous CCE APIs. | `CanonicalState` is owned by `_canonical_cce`; the public state property reads the canonical CCE state. `_cce` is a compatibility alias to the canonical scheduler view, not a second transition path. The facade still owns auxiliary temporal memory, cognitive/active-cognition state, histories and indexes. Optional `StateCheckpointStore` persists CanonicalState only. |
| Canonical CCE composition | `nsa/cce/canonical_runtime.py` | Composes private synchronous/asynchronous transaction adapters, optional System-One selector, policy/safety gates, effects and one continuous scheduler. Used by `NSARuntime`. | CanonicalCCERuntime owns CanonicalState and serializes its supported writer paths. Public scheduler and trajectory access use read-only views. Optional TrajectoryJournal stores v3 hash-chained records, events, receipts and (when enabled) complete CanonicalState snapshots. Legacy v2 recovery requires explicit opt-in. |
| Unified cognitive runtime | `nsa/runtime/unified_runtime.py` | Provider-neutral model-proposal loop: model proposal, cognitive state update, retrieval, allocation, authorization and action execution. | Owns an in-memory `CognitiveRuntimeState` in `_state`; guarded by `asyncio.Lock` instances. No durable store is intrinsic to this class. |
| Governed cognitive runtime | `nsa/runtime/governed_cognitive.py` | Governance wrapper around `UnifiedCognitiveRuntime`. Creates memory/observation/knowledge domains, mediates reads/writes/actions, tracks lineage and optionally indexes geometry. | Owns a `ReferenceMonitor`, session, domain records, admitted context maps and the wrapped unified runtime state. Local checkpoint/restore is available through `GoalStore`; restore creates a fresh monitor/session and does not restore authority. |
| Persistent cognition runner | `nsa/runtime/persistent_cognition.py` | Runs a bounded goal over an existing unified or governed runtime; handles pause/stop, retries, progress assessment, strategy recommendations and completion checks. | Does **not** own cognitive state. Its checkpoint is controller metadata; runtime state is supplied to an optional caller-provided writer. Governed runtime offers a `GoalStore` writer for the supported local profile. |
| Integrated sensory + cognitive runtime | `nsa/runtime/integrated_runtime.py` | Composes `NSAOperatingRuntime` with either `UnifiedCognitiveRuntime` or `GovernedCognitiveRuntime`. It is exported from the package and its docstring calls it the application-facing integrated runtime. | Owns an orchestration lock; sensory state belongs to `NSAOperatingRuntime`, cognitive state belongs to the supplied cognition runtime. |
| Sensory operating runtime | `nsa/runtime/operating_runtime.py` | Event-driven sensory lifecycle: bounded `NeuralEventBus`, `SensoryRuntime`, attention selection, sensory-to-CCE bridge and governed feedback. Does not invoke an LLM. | Owns the supplied `PersistentCognitiveState`, event bus/subscription and sensory runtime. In-memory by default; CCE checkpoint JSON support exists separately and is not automatically a durable store for the entire operating runtime. |
| Sensory assistant | `nsa/server/assistant.py` | Language layer for sensor events and user questions. Constructs its own `NSARuntime`; batches episodes and triggers model thinking. | In addition to its nested `NSARuntime`, owns private episode/pending/thought/history/watch/expectation/percept state and multiple locks. This is still a parallel sensory application state path. |
| Legacy torch cognitive runtime | `nsa/runtime/engine.py` | Older end-to-end runtime around `NSACognitiveLM`, tool governor, transition engine, flow graph and provenance. | Owns separate `CanonicalState`, `SelfState`, `MemoryStore`, `ProvenanceStore`, token history and in-memory rollback snapshots. |
| Legacy local runtime | `nsa/runtime/agent_runtime.py` | Separate local-agent path around inference backend, epistemic grounding/governor, safety kernel and sandboxed tools. | Owns its own model, authority, kernel, world and cognitive components; no common runtime-state contract is visible at this entry point. |

## 2. Observed composition paths

These are the paths present in source, not a proposed target architecture.

```text
nsa.NSA / nsa.NSARuntime
  ├─ backend + policy + ingress + retrieval
  ├─ TemporalMemoryStore / CognitiveSubstrate / ActiveCognition
  └─ CanonicalCCERuntime (_canonical_cce)
       ├─ private sync/async transaction adapters
       ├─ one ContinuousCognitiveEngine
       ├─ read-only scheduler / trajectory views
       └─ optional v3 TrajectoryJournal

IntegratedCognitiveRuntime
  ├─ NSAOperatingRuntime
  │    ├─ NeuralEventBus → SensoryRuntime → attention
  │    ├─ SensoryCCEProposalBridge
  │    └─ GovernedCognitiveFeedback → PersistentCognitiveState
  └─ UnifiedCognitiveRuntime OR GovernedCognitiveRuntime
       └─ GovernedCognitiveRuntime
            ├─ ReferenceMonitor / owned domains / audit
            └─ UnifiedCognitiveRuntime
                 └─ model proposal → state transition → authorizer → executor

PersistentCognitionRunner
  └─ existing UnifiedCognitiveRuntime OR GovernedCognitiveRuntime
       └─ optional checkpoint writer (GoalStore in governed local profile)

SensoryAssistant
  ├─ private queues, episodes, watches, expectations, thoughts and locks
  └─ its own NSARuntime
```

## 3. State and persistence boundaries

| State family | Current representations | Durability / limitation |
|---|---|---|
| Canonical application state | `CanonicalState` owned by `CanonicalCCERuntime`; `NSARuntime.state` is a read-only view | Optional `StateCheckpointStore` on the agent path; optional v3 CCE JSONL trajectory journal. These are separate persistence mechanisms; the journal can replay the complete CCE trajectory, while the agent checkpoint remains state-only. |
| Unified cognitive state | `CognitiveRuntimeState` in `UnifiedCognitiveRuntime` | In-memory unless the caller supplies the governed local checkpoint writer. |
| Governed records and audit | `ReferenceMonitor` domains/records, admitted-context maps, `AuditLog` | In-memory during normal operation; local snapshot is encoded into a `GoalStore` checkpoint for the supported single-owner profile. Geometry and sharing are explicitly excluded from that local checkpoint path. |
| Persistent-goal controller | `PersistentGoalCheckpoint`, progress and strategy snapshots | Controller metadata only; it must be paired with the cognitive runtime state at the same revision. The writer is optional. |
| Sensory/continuous soft state | `PersistentCognitiveState`, region state, event queues and attention state | In-memory by default. CCE checkpoint JSON captures selected soft-state channels, not the whole sensor runtime, queue, adapters or assistant state. |
| Legacy typed memory | `MemoryStore`, `TemporalMemoryStore`, `ProvenanceStore` | In-memory stores unless a caller separately persists them. The agent's canonical-state checkpoint is not a full snapshot of every auxiliary store. |
| Sensory assistant state | Episodes, pending events, thoughts, watches, expectations, context and histories | Private in-memory deques/maps in the assistant; no single paired checkpoint with the canonical runtime is visible in the inspected constructor. |

## 4. Concrete consolidation findings

### R-INV-01 — The public agent exposes two independent CCE paths and ambiguous checkpoint semantics

`NSARuntime.__init__` creates both `self._cce = ContinuousCognitiveEngine(...)` and `self._canonical_cce = CanonicalCCERuntime(...)`. The public `cce` property returns the first; `canonical_cce` and `cognitive_trajectory` expose the second. `canonical_tick()` mutates only `_canonical_cce`; the public `self.state` and `cce` path are not updated from that result.

The compatibility bridge is lossy: `_sync_canonical()` forwards a summary, semantic value and selected soft values (confidence, uncertainty, risk), but not the complete canonical state, goals, all provenance or auxiliary cognitive/memory state. `save()` encodes only `self.state`; `load_state()` restores `self.state` and calls `self._cce.set_state()`, but does not restore `_canonical_cce`. Thus the methods named `canonical_tick`, `save` and `load_state` do not describe one unambiguous canonical state lifecycle.

Add regression tests before refactoring: (1) advance the canonical CCE and inspect the public state/API; (2) save after canonical CCE activity, construct a fresh agent and restore; (3) verify all public state/trajectory views have one defined result. The target should be one authoritative transition owner, not additional lossy synchronization glue.

### R-INV-02 — Integrated runtime is a second public composition boundary

`IntegratedCognitiveRuntime` is exported from `nsa` and composes sensory plus unified/governed cognition, while the root roadmap identifies `nsa.NSA` / CCE as the canonical public boundary. The package therefore has two application-facing stories. Decide whether the integrated runtime becomes the canonical composition under `NSA`, or remains an internal adapter; document the lifecycle and deprecation/migration path.

### R-INV-03 — Sensory assistant has not completed ADR-017 integration

`SensoryAssistant` creates its own `NSARuntime` and maintains a large parallel set of private state collections and locks. ADR-017 says the sensory assistant is an experimental client of the architecture runtime, with no legacy `NSARuntime` or private cognitive state. The migration is not complete.

### R-INV-04 — External work is performed inside the unified runtime state lock

`UnifiedCognitiveRuntime.step()` awaits the injected executor and (on the evidence-feedback branch) an async evidence evaluator while inside `async with self._lock`. `IntegratedCognitiveRuntime` also awaits a non-governed cognitive step while holding its orchestration lock. The root roadmap already identifies executor-under-lock as E-04. This can block state intake and should be fixed by separating proposal/effect execution from short, revision-checked state commits.

### R-INV-05 — Persistence contracts are not interchangeable

The agent checkpoint, CCE trajectory journal, CCE soft-state JSON envelope, and governed goal/monitor `GoalStore` each cover different subsets of state. The `PersistentCognitionRunner` correctly delegates persistence, but callers can omit a writer. Do not describe the overall architecture as restart-safe; specify a persistence profile and coverage matrix for each supported entry point.

### R-INV-06 — Multiple memory/state systems coexist

Memory appears in the legacy `MemoryStore` / `TemporalMemoryStore`, `CognitiveRuntimeState.memory`, governance-owned records, CCE's working soft-state channels, and sensory episode buffers. Their ownership, integrity, promotion and deletion semantics are not yet unified. This is a Phase 1/2 design task, not a reason to merge stores without a migration plan.

### R-INV-07 — Canonical CCE sync/async engines and scheduler lack one runtime-level writer boundary

`CanonicalCCERuntime` constructs separate `CognitiveTransactionEngine` and `AsyncCognitiveTransactionEngine` instances, each with a mutable `state` field. They share a trajectory object, and each public tick copies its result into the other engine and the scheduler afterward. The class has no encompassing lock or serialized command queue around `tick()`, `tick_async()`, `restore_latest()` and scheduler-driven `_step()`. A scheduler tick, manual synchronous tick and asynchronous tick can therefore interleave between state reads, external effects and commits. `restore_latest()` also replaces engine state without rebuilding/reconciling the in-memory trajectory.

The current `test_canonical_cce_runtime.py` covers a serial synchronous tick and opt-in scheduler status; it does not exercise concurrent sync/async ticks, scheduler/manual overlap, or restore during a tick. Add deterministic barrier-based race tests and define a single-writer/commit-order contract before claiming concurrent runtime safety.

## 5. Recommended order of work

1. Add regression tests for R-INV-01 (dual CCE state consistency) and R-INV-04 (intake while a deliberately blocked executor/evaluator is pending).
2. Decide the canonical application boundary in terms of the accepted `nsa.NSA` / CCE direction. Define which role `IntegratedCognitiveRuntime` has.
3. Build the state-ownership matrix and transition diagram around that decision; mark every other runtime as canonical, adapter, legacy or experimental.
4. Refactor the canonical runtime so external effects run outside the state lock and state commits use explicit revision checks / event ordering.
5. Migrate the sensory assistant as a client of the canonical integrated path, with parity tests before removing its private cognitive state.
6. Only then deprecate duplicate runtime entry points and persistence paths.

## 6. Scope and confidence

The entry-point files, package exports, core runtime classes, checkpoint code, memory stores and sensory assistant constructor were inspected. The full `nsa/` tree, all CLI/server entry points, every test fixture and every experiment have not yet been exhaustively traced. Treat this as a high-confidence top-level map and a set of concrete code findings, not a complete formal data-flow audit.


## Post-PR #131 update — 2026-12-22

**Current revision:** `main` at `e042cb221254206e5501aab7797e02c1a1ee169f`.

### Resolved by PR #131

- The two independent CCE scheduler paths in R-INV-01 are consolidated. `NSARuntime._cce` is now a compatibility alias to `NSARuntime._canonical_cce.engine`; it is not a second `ContinuousCognitiveEngine`.
- Synchronous, asynchronous and background-scheduler transitions use the same `CanonicalCCERuntime` operation gate.
- CCE intake is bounded (default maximum 1,024) and FIFO. Intake can be submitted while an effect is in flight and is committed later.
- Explicit ticks cannot jump ahead of queued intake. Restore cannot discard already-pending intake. State-only checkpointing rejects an active transition or pending queue.
- Committed canonical state is published back to the public `NSARuntime.state` view. The CCE sync/async event counters are kept aligned.
- `NSARuntime.save()` and `load_state()` now operate on the canonical CCE state. State restore starts a fresh in-memory trajectory.

### Remaining state-ownership and recovery gaps

- `NSARuntime.state` is still a mutable facade mirror, not a read-only property delegated to `CanonicalCCERuntime.state`. Public methods still create candidate state and pass it through the compatibility `_sync_canonical()` bridge; the bridge remains a lossy semantic/soft-state mapping.
- Low-level `transaction_engine` and `async_transaction_engine` objects remain exposed for compatibility. Direct low-level calls can bypass the runtime's intended writer boundary; the supported contract is to call `CanonicalCCERuntime.tick()` / `tick_async()` instead. A read-only engine view or narrower API is still needed.
- The bounded intake queue is in-memory only. It is not durable and is not included in a checkpoint.
- `restore_state()` restores CanonicalState and starts a fresh trajectory. Journal-backed `restore_latest()` restores the latest state but does not yet replay the complete journal into the in-memory trajectory.
- `NSARuntime.save()` persists CanonicalState only. It does not checkpoint cognitive memory, active-cognition/controller state, sensory queues, governance/audit state or persistent-goal state.
- The operation gate serializes transitions; it does not provide distributed transactions or exactly-once external effects. External effect completion and journal append still need a crash/uncertain-outcome protocol.
- The continuous tick-input provider runs outside the operation gate to avoid holding the writer reservation during proposal work. Revision validation/rebase and thread-safety for stateful proposal providers remain to be formalized.

At the PR #131 snapshot, R-INV-01 was **partially resolved**. PR #132 subsequently removed the mutable NSARuntime state mirror and compatibility sync bridge; see the post-PR #132 update below. Public low-level engine handles and restart-safe persistence remain open.


## Post-PR #132 update — 2026-12-22

**Current code revision:** `main` at `7a98261edc669099e155e56b7ccaf979c670dee8`.

### State-owner changes

- `NSARuntime.state` is now a read-only property delegated to `CanonicalCCERuntime.state`. The facade no longer stores a mutable CanonicalState copy.
- The state-commit callback and lossy `_sync_canonical()` compatibility bridge have been removed.
- `observe()`, stream-learner outcome updates, model-response semantic updates and System-One updates now submit typed `TickInput` transitions to the canonical CCE.
- `step()` uses an explicit strict transition for its prompt observation. If the writer is busy or queued intake exists, it fails before recording/queueing that prompt or invoking the backend; this prevents duplicate prompt events on retry.
- Standalone `observe()` can still enqueue while another transition is active. `pending_intake_count` and `transition_in_progress` expose the runtime's current intake/writer status.
- Observation payloads in the CCE trajectory are represented by digests rather than a second raw copy of the input.

### Updated finding status

At the PR #132 snapshot, R-INV-01 was **resolved for canonical CanonicalState ownership and duplicate scheduler removal**. PR #133 subsequently narrowed the public engine API; see the post-PR #133 update below. The bounded intake queue remains memory-only and is not included in checkpoints.
- Journal-backed restore still does not rebuild the complete in-memory CognitiveTrajectory.
- `NSARuntime.save()` persists CanonicalState only; cognitive/active-cognition, memory, sensory and persistent-goal state remain separate lifecycle domains.
- External effects and journal writes still lack an explicit uncertain-outcome/recovery protocol; no exactly-once claim is made.
- CognitiveState and ActiveCognition remain separate from CanonicalState and are scheduled for later runtime integration.


## Post-PR #133 update — 2026-12-22

**Current code revision:** `main` at `62900d1ffb90fb926e6bf0987412a924b4130ecf`.

### Public mutation surface narrowed

- The synchronous and asynchronous transaction engines are now private implementation details of `CanonicalCCERuntime`; the public `transaction_engine` and `async_transaction_engine` attributes are removed.
- The public `engine`/`NSARuntime.cce` surface is a read-only `CCESchedulerView`. It supports state inspection, tick, start, stop, enablement and status, but does not expose `set_state` or the underlying scheduler object.
- `CanonicalCCERuntime.trajectory` and `NSARuntime.cognitive_trajectory` now return immutable `TrajectorySnapshot` objects rather than the mutable `CognitiveTrajectory` instance.
- Sync/async event counts are available through read-only diagnostic properties. Provenance-window configuration goes through `set_provenance_window()`.

R-INV-01 is now **resolved at the supported public API boundary**: one canonical state owner, one writer/scheduler path, no public direct transaction-engine handles, and no public mutable trajectory. Python private attributes remain implementation details, not a security boundary.

### Remaining recovery and lifecycle gaps

- The intake queue is volatile and not checkpointed.
- Journal replay now reconstructs the complete CCE trajectory, including typed events, event IDs, receipts and the event counter; v2 history requires explicit opt-in.
- Checkpoints still cover CanonicalState only, not the full cognitive runtime, memory, active cognition, sensory queues or persistent goals.
- External effects and journal writes still lack an explicit uncertain-outcome/recovery protocol; no exactly-once claim is made.
- CognitiveState, ActiveCognition, UnifiedCognitiveRuntime, GovernedCognitiveRuntime, sensory ingress and the sensory assistant remain separate state/lifecycle domains.


## Post-PR #134 update — 2026-12-22

**Current code revision:** main at 5e7bb06bfde8e6bddc4bd5448f05fd7dc9497298.

- PR #134 adds journal schema v3 with a canonical JSON hash chain, complete trajectory replay, typed event/receipt reconstruction and restart-safe event sequencing.
- Public trajectory snapshots deeply freeze nested mappings, lists, sets and bytearrays; the public scheduler view remains read-only.
- Main NSA CI 51022121710 passed: 1,716 tests passed, 12 skipped, 1 warning; focused SNM (18), configurable SNM runtime (7), CCE invariants, self-state smoke, native transformer probe, temporal attention sweep and HSF unit tests (32) passed. HSF research benchmarks remained opt-in.
- Main package build 51022121650 and residency smoke 51022121607 passed.
- Integrity limits remain explicit: the hash chain has no external trusted anchor and therefore does not prevent whole-file replacement or tail truncation; journal locking is process-local; journal append follows the in-memory state commit; the queue and external-effect recovery protocol remain volatile/unresolved.
- Full cognitive, sensory, persistent-goal and assistant state domains are still separate lifecycle boundaries.
