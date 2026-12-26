# NSA unified runtime and verified persistent reasoning milestone

**Status:** implementation target and acceptance contract. This document does not claim that M3–M5 are complete.
**Baseline:** main at `d12d18056ba97a7ce88766917cef0995e05ba9f4` (2026-12-23).
**Related:** [runtime consolidation target](NSA_RUNTIME_CONSOLIDATION_TARGET.md), [execution plan](NSA_NEXT_LEVEL_EXECUTION_PLAN.md), [evidence map](NSA_EVIDENCE_MAP.md), [flagship benchmark](NSA_FLAGSHIP_BENCHMARK_SPEC.md).

## Objective

Deliver one application-facing lifecycle that composes canonical CCE, governed cognition, sensory ingress and persistent goal control without creating a second autonomous loop or competing authoritative state. Then establish whether persistence and adaptive cognition improve task outcomes under matched budgets.

## What already exists

- `CanonicalCCERuntime` owns canonical hard/soft state transitions and serialized CCE writes.
- `GovernedCognitiveRuntime` wraps `UnifiedCognitiveRuntime` with reference-monitor-mediated content and tool execution.
- `IntegratedCognitiveRuntime` composes sensory processing with unified or governed cognition.
- `PersistentCognitionRunner` owns bounded goal scheduling, progress assessment, strategy feedback and controller checkpoints.
- Durable CCE intake and optional provider reconciliation are implemented, with explicit single-writer and uncertain-effect limitations.
- Existing integration tests cover bounded sensory intake, governed tool grants, intake responsiveness during model work, persistent-goal execution and local cognitive checkpoint restoration.

These are components and tested paths, not yet proof of one fully unified `nsa.NSA` lifecycle or an atomic whole-runtime checkpoint.

## Target composition

```text
Application / API / CLI
        |
        v
nsa.NSA — stable public facade and lifecycle
        |
        v
Integrated application runtime
        |
        +-- Canonical CCE writer / state revision
        +-- GovernedCognitiveRuntime
        |     +-- UnifiedCognitiveRuntime (single cognitive loop)
        |     +-- ReferenceMonitor / audit / effect mediation
        +-- NSAOperatingRuntime (bounded sensory intake)
        +-- PersistentCognitionRunner (goal controller only)
        +-- versioned derived memory / geometry indexes
```

A component may retain a distinct state type where semantics differ. Every state domain must have one writer, a documented owner, an explicit mapping to the canonical revision, and a defined recovery boundary. Do not duplicate state merely to make integration convenient.

## Work packages and acceptance criteria

### M3 — governed cognition and canonical CCE

- [ ] Inventory the actual `nsa.NSA`, `NSARuntime`, governed, unified and integrated call graphs. Record every state owner and mutation entry point.
- [ ] Define a versioned application-runtime protocol and lifecycle (construct, start/restore, submit, observe, run goal, snapshot, stop/close).
- [ ] Route all canonical mutations through the existing canonical CCE writer. No component receives a mutable engine handle.
- [ ] Define the mapping between `CanonicalState.revision` and `CognitiveRuntimeState.revision`; reject stale proposals and ambiguous rebases.
- [ ] Keep model proposals, evidence evaluation and external provider calls outside the canonical state lock. Reconcile results against the current revision before commit.
- [ ] Ensure authorization, provenance, audit and effect lifecycle are enforced for every tool and memory operation.
- [ ] Add deterministic concurrency tests: blocked model, blocked tool, concurrent sensory intake, stop, restore, sync/async overlap and stale proposal.
- [ ] Preserve existing public API behavior through adapters and compatibility tests.

**Exit:** one application lifecycle, one canonical CCE writer, one cognitive loop, explicit revision semantics, complete mediation, responsive intake under blocked effects, and passing regression/package checks.

### M4 — sensory and persistent cognition integration

- [ ] Make sensory ingress a component of the same lifecycle; keep it bounded and non-authoritative for long-term cognitive memory.
- [ ] Ensure `step(signals)` is intake-only when a persistent goal is configured. Only an explicit goal-run operation advances the controller.
- [ ] Define a versioned checkpoint manifest binding canonical CCE, cognitive state, governance/audit head, persistent goal/controller, required sensory continuity state and derived-index references to one checkpoint ID and revision.
- [ ] Write components to staging, fsync where supported, validate checksums and manifest, then publish one commit marker. A partial manifest must never be exposed as a successful checkpoint.
- [ ] Restore into fresh runtime instances, validate every component and revision before accepting new work, and fail closed on partial/mismatched restore.
- [ ] Do not restore credentials, tool grants or authority from persisted data. Re-establish current policy and operator session.
- [ ] Preserve uncertain external effects as uncertain; do not replay automatically. Keep the existing single-writer deployment restriction until a cross-process lock is implemented and tested.
- [ ] Add crash-injection tests at every checkpoint boundary, plus corruption, stale revision, wrong owner, missing component and interrupted restore cases.

**Exit:** a documented local profile can resume the complete advertised state after restart; incomplete or inconsistent state fails closed; no exactly-once or rollback-resistance claim is made without corresponding mechanisms.

### M5 — sensory assistant migration

- [ ] Inventory assistant-owned queues, histories, locks, runtime instances and tool paths.
- [ ] Adapt the assistant to the integrated runtime protocol without retaining a second model loop or long-term cognitive state.
- [ ] Add parity tests for normal response, read-only tools, denied tools, cancellation, idle intake, restart and errors.
- [ ] Verify revocation and provenance behavior through the assistant surface.
- [ ] Deprecate old construction paths with migration notes; remove only after downstream usage and compatibility evidence.

**Exit:** assistant is a thin interface over the integrated lifecycle; no private parallel cognitive state or duplicate agent loop remains.

## Runtime invariants

1. Model output is a proposal, never authority.
2. One writer owns each mutable state domain.
3. No slow external operation runs while holding the canonical state lock.
4. Every proposal and result carries the revision from which it was derived.
5. Intake remains responsive while cognition or an external provider is blocked.
6. State, evidence and derived representations retain provenance and owner lineage.
7. Checkpoint restore is all-or-fail for the selected profile.
8. Persisted state never restores permissions or credentials.
9. Ambiguous effects remain uncertain until provider reconciliation.
10. Experimental geometry and adaptive allocation remain opt-in until they pass their own matched held-out gates.

## Scientific gates

The Qwen held-out comparison at this baseline is not a win: adaptive persistence achieved 91/120 versus retrieval's 89/120, but the paired accuracy difference was not significant (p=0.851); it reduced wrong answers (13 versus 24) while increasing abstentions (16 versus 7). Two-hop accuracy fell to 33.3% for the adaptive arm. See the raw result and [flagship benchmark specification](NSA_FLAGSHIP_BENCHMARK_SPEC.md).

Before claiming improved persistent reasoning:

- [ ] Reproduce the committed result from a clean environment and preserve raw outputs.
- [ ] Diagnose two-hop regression and distinguish useful abstention from failure to complete.
- [ ] Freeze task generator, task IDs, seeds, prompts, model revisions, decoding, tool budgets and evaluator before test execution.
- [ ] Compare plain, retrieval, persistent retrieval, persistent adaptive, geometry-only and full NSA arms on paired tasks.
- [ ] Include random-routing, shuffled-state and no-op controls.
- [ ] Report accuracy, wrong answers, abstentions, selective risk/coverage, per-task-family scores, calls, latency and resource use.
- [ ] Report per-seed effects, confidence intervals, effect sizes and multiplicity-corrected paired tests.
- [ ] Keep negative results and all failed/incomplete runs.

## Explicit non-claims

This milestone does not establish AGI, consciousness, general causal reasoning, universal model independence, distributed multi-writer correctness, malicious rollback resistance or exactly-once external effects. A green CI run validates only the checks actually executed.


## Implementation progress — canonical cognitive state slice (2026-12-23)

The canonical state foundation now has a typed, non-authoritative cognitive channel bundle:
working, self, goal, uncertainty, elapsed time and update count. Updates are typed
proposals committed through the existing canonical transaction validator and writer.
They cannot modify hard authority. Optimistic `expected_step` guards reject stale replacement
updates; explicitly typed delta updates can be safely rebased inside the canonical writer.

Canonical state schema v3 persists the channels and includes non-default channel
values in the canonical digest. The digest representation for states with default
channels is intentionally unchanged so existing journal records remain verifiable.
The decoder accepts v1/v2 and v3; explicit migration adds empty cognitive channels.
Durable TickInput has a versioned v4 representation for replacement and rebasable delta updates while retaining v1/v2/v3 decoding.

The sensory operating runtime can now be configured without a
`PersistentCognitiveState` owner. In that mode, bounded selected sensory feedback
is projected through `CanonicalCognitiveFeedback` and committed as a canonical CCE
transaction. The integrated snapshot exposes a separate canonical CCE revision and
state alongside sensory and governed-cognition revisions.

This is a real canonical-writer path for sensory continuous state, not completion of
M3: governed cognitive workspace, persistent-goal lifecycle, governance/audit state,
NSARuntime and whole-runtime checkpointing still have distinct owners and recovery
boundaries. The remaining M3/M4/M5 exit criteria above remain open.


The integrated observation now records the exact canonical CCE revision at which its
sensory evidence was captured. Canonical-mode checkpoint evidence uses
`nsa.sensory-evidence.v2` and includes that revision; legacy observations retain
the v1 evidence shape. The transaction validator also rejects cognitive channel
updates that have neither a provenance source nor an evidence identifier.


## Follow-on integration factory (2026-12-23)

A canonical application-construction path is now in progress:
`IntegratedCognitiveRuntime.from_canonical_cce(...)` builds sensory processing
with no PersistentCognitiveState shadow owner and reuses the supplied canonical
CCE. `from_agent(...)` accepts an NSARuntime-like owner exposing
`canonical_cce`. The integrated runtime also exposes that shared owner through
a read-only property. This makes the shared-writer topology the default for new
integrations while preserving the legacy constructor for compatibility.


## Coordinated checkpoint implementation slice (2026-12-23)

The sensory substrate and operating runtime now expose versioned local checkpoint
and restore operations. They retain per-region trailing fields, predictor state,
timestamps, attention weights/reliability, bridge configuration and processing
counters. Checkpointing fails while the consumer is running or when its bounded
subscription queue contains unprocessed signals. Restore validates all content
before replacing live sensory dynamics.

GovernedCognitiveRuntime checkpoint writers accept an optional manifest extension.
IntegratedCognitiveRuntime now provides a coordinated writer that stores the
governed workspace, persistent-goal checkpoint, governance snapshot, canonical
state/digest/revision and sensory checkpoint in one atomic GoalStore replacement.
CanonicalCCERuntime exposes a checkpoint guard that holds the commit and intake
gates across that write. Pending, inflight or uncertain CCE intake aborts the
checkpoint.

Integrated restore verifies state digests, revision counters, sensory dynamics
and trajectory head. It refuses to reconstruct multi-step canonical history
without a matching externally restored CCE/journal. It also refuses to restore
hard-state authorizations or license tier from the checkpoint; those must be
re-established by an independently supplied canonical CCE. Running goal
checkpoints are rejected, and actions are never replayed.

This is a coordinated local-checkpoint foundation, not a claim of distributed
atomicity or exactly-once effects. Full crash-injection coverage and external
effect reconciliation remain explicit exit gates.


## Sensory assistant migration slice (2026-12-23)

The local SensoryAssistant now uses IntegratedCognitiveRuntime rather than
constructing a private NSARuntime. Finished episode text is admitted as
untrusted evidence into the governed cognitive workspace and the canonical CCE.
A deterministic signed-hash text feature is also passed through the shared
sensory substrate; the original text remains separately available as evidence.
Questions and autonomous thoughts both use one backend-to-CognitiveProposal
adapter and the governed cognitive loop. A dedicated event-loop thread preserves
the assistant's synchronous API while allowing graceful shutdown.

The assistant's application-level episode segmentation, presence, expectation,
watch and narrative structures remain in the server layer. They are not yet
part of the integrated checkpoint manifest. M5 therefore remains open until
parity tests cover all assistant behaviors and those application-level state
domains have an explicit persistence/restore boundary.


## Implementation progress — application checkpoint extension (2026-12-26)

The integrated checkpoint writer now accepts an optional application snapshot callback.
When supplied, it validates a versioned finite-JSON payload and writes it in the same
atomic GoalStore generation as the canonical CCE, sensory, governed cognitive and
persistent-goal state. Restore accepts the prior manifest unchanged or the extended
manifest and exposes the validated payload for an application adapter to restore.

This is an extension seam, not a complete assistant checkpoint. The sensory assistant
still needs to define and validate its application-state schema, establish an application
operation/quiescence barrier, wire save/restore, and pass restart parity and failure-path
tests. M5 remains open.


## Implementation progress — application checkpoint and restart (2026-12-26)

Merged PR #145 adds the optional versioned application payload to the integrated
GoalStore manifest. PR #147 adds assistant operation admission, a checkpoint
quiescence barrier and shutdown draining. PR #150 embeds the canonical CCE trajectory
in the same checkpoint generation and validates it on restore. PR #151 connects
SensoryAssistant application state to this contract and adds local checkpoint/restore
APIs with round-trip, repeated-generation and corruption tests.

The assistant checkpoint includes episode segmentation and open episodes, pending
sensor events, presence, timescale context, expectations, watches, learned percepts,
System 1 prototypes and counters, thought-trigger dynamics, thoughts, summaries and
narrative history. A scheduled but not yet executing thought is retained; active model
work and queued follow-up thoughts cause checkpoint refusal. Backend objects, clocks,
credentials, active threads, event loops and authority are not persisted.

M5 is still open pending broader restored-API parity, including normal questions,
backend failures, intake responsiveness during blocked model work and shutdown. The
current assistant facade does not expose a general tool registry, so read-only/denied
tool parity is not claimed. M4 remains open pending crash-injection and interrupted
write/recovery evidence. The implementation does not claim multi-process writers,
exactly-once effects or rollback resistance.


## Restart parity and crash recovery (2026-12-26)

PR #152 completes an additional restored-assistant parity slice: normal questions,
backend exceptions, continued sensor intake while inference is blocked, graceful
shutdown draining, and shutdown before an assistant event loop has been created.
The full NSA and package workflows passed before merge.

PR #153 adds subprocess crash injection on both sides of the atomic rename boundary,
partial-write failure coverage, orphan-temp recovery checks and POSIX parent-directory
fsync after replacement. This validates complete-generation recovery on the CI
filesystem. It does not prove hardware power-loss durability, cross-process writer
serialization, rollback resistance, or exactly-once external effects. Those remain
open M4 acceptance criteria.
