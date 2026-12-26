# NSA Next-Level Execution Plan

**Purpose:** turn the current NSA architecture into one coherent, reliable cognitive runtime and establish whether its mechanisms produce reproducible scientific gains.

**Relationship to the roadmap:** this is an execution tracker for the accepted full-architecture direction in [`PLAN.md`](../PLAN.md). It does not replace the roadmap, architecture specification, or ADR register. Foundational decisions remain subject to [`docs/adr/ADR-REGISTER.md`](adr/ADR-REGISTER.md); do not implement against a Proposed ADR.

**Baseline refreshed:** `main` at `e8b267c8ddab0791c8d506f3c4d50f01f9ec29a9` (2026-12-22). PRs #125 and #130–#136 are merged. The held-out Qwen comparison is recorded at this baseline; see [the verified persistent reasoning milestone](NSA_UNIFIED_RUNTIME_MILESTONE.md) and [flagship benchmark specification](NSA_FLAGSHIP_BENCHMARK_SPEC.md).

**Status convention**
- `[ ]` not started
- `[x]` completed and verified against the stated acceptance criteria
- `[~]` in progress (use only in the progress notes; keep acceptance checkboxes unchecked until complete)
- A task is complete only when its code/docs/artifacts are merged to `main`, the required checks pass, and its evidence is linked below.
- A green CI run proves only the checks it executes. It is not evidence of cognitive benefit.
- Keep negative results. Never promote a capability to default-on solely because it is implemented or passes unit tests.

## North-star outcomes

1. **One runtime:** application-facing cognition, persistent goals, sensory intake, geometric cognition and governed actions compose through a documented runtime boundary rather than parallel agent loops.
2. **Trustworthy continuity:** restart, recovery, provenance, authority refresh, interruption and failure semantics are explicit and tested.
3. **Causal cognitive state:** state and geometry influence measurable computation or decisions; decorative state and model self-report do not count as evidence.
4. **Scientific credibility:** every major claim has a frozen protocol, matched controls, held-out evaluation, uncertainty estimates, raw artifacts and reproducible commands.
5. **Useful deployment:** a clean install can run a bounded, model-agnostic local application with observable behavior, predictable resource budgets and clear limitations.

## Phase 0 — Re-establish the baseline and evidence map

**Goal:** make the current state reproducible before changing it.

- [x] Refresh `main`, open PRs, branch inventory and CI status; record the exact HEAD SHA and date. See [the Phase 0 baseline report](NSA_BASELINE_2026-12-22.md).
- [ ] Run the complete supported test matrix from a clean checkout and clean environment; save commands, versions, logs and results.
- [x] Build and install wheel and sdist in isolated environments; verify core imports without optional ML/research dependencies. Passed on PR #134 head [51021308351](https://github.com/adamlap/neural-state-architecture/actions/runs/51021308351) and merged main [51022121650](https://github.com/adamlap/neural-state-architecture/actions/runs/51022121650).
- [ ] Inventory all runtime entry points, state owners, persistence stores, tool execution paths and sensory paths. Draw the actual call graph, not an aspirational one.
- [x] Map every active capability to implementation, tests, benchmark, artifact, status and known limitations. See [NSA evidence map](NSA_EVIDENCE_MAP.md), including the legacy evidence-registry audit.
- [ ] Re-run the current retrieval/cognitive-allocation reference experiment from its committed manifest; verify task hashes, model IDs, decoding settings and raw result completeness.
- [ ] Mark historical/invalid benchmarks clearly and ensure dashboards and summaries do not accidentally cite them.
- [x] Publish a baseline report linked from this plan. The report explicitly records the remaining Phase 0 gaps.

**Exit gate:** a new contributor can reproduce the baseline from documented commands; the runtime inventory and claim/evidence map agree with the code.

## Phase 1 — Consolidate the architecture around one runtime

**Goal:** remove architectural ambiguity without breaking supported behavior.

- [ ] Define and document the canonical application-facing runtime boundary and its lifecycle. Reconcile `nsa.NSA`, `GovernedCognitiveRuntime`, `UnifiedCognitiveRuntime`, persistent cognition and CCE.
- [ ] Produce a state-ownership matrix: canonical state, derived state, ephemeral state, owner, integrity/provenance, persistence policy and mutation authority for every state domain.
- [ ] Produce a dependency and transition diagram showing ingress → state transition → model proposal → policy/authorization → execution → observation → outcome recording.
- [ ] Migrate one legacy runtime/client at a time behind compatibility adapters; do not maintain a second cognitive loop for migrated clients.
- [ ] Integrate the sensory assistant as a client of the canonical runtime; remove private/parallel cognitive state only after parity tests pass.
- [ ] Specify concurrency and locking semantics. Do not execute slow external tools while holding a global state lock; prove responsive intake and deterministic event ordering.
- [ ] Version public APIs and serialized state. Add migration notes and compatibility tests for every breaking change.
- [ ] Add end-to-end parity tests for allowed, denied, read-only, stop, idle, error and restart flows.
- [ ] Remove duplicate/obsolete paths only after usage search, parity evidence and a documented deprecation window.

**Exit gate:** one documented public runtime path owns cognitive transitions; migrated clients use it; parity tests and package tests pass; no hidden second state owner remains.

## Phase 2 — Harden governance, persistence and recovery

**Goal:** make the trusted local profile reliable and state its security guarantees precisely.

- [ ] Review the reference monitor's complete mediation for every read, write, memory promotion, tool call, restore and derived-state operation.
- [ ] Add scripted adversaries and a deliberately broken-monitor negative control for each security invariant, as required by ADR-012.
- [ ] Close integrity/provenance propagation gaps (including R-01) and test untrusted, inferred, verified and revoked content end to end.
- [ ] Resolve founder-owned/proposed ADR blockers before implementing multi-owner sharing; do not silently choose semantics for disclosure, invariants or retention.
- [ ] Complete checkpoint schema/version validation, atomic pair consistency and corruption handling for goal, cognitive state, progress, strategy, anticipation and governance lineage.
- [ ] Test crash injection at every write boundary, partial writes, stale generation, wrong owner, wrong goal, incompatible version, tampering and interrupted restore.
- [ ] Define and test concurrent-writer behavior. If unsupported, fail closed with an explicit single-writer lock and documented operational limit.
- [ ] Define rollback/replay protections and audit anchoring. If not implemented, explicitly exclude rollback resistance from claims.
- [ ] Test action interruption and uncertain outcomes. Never claim exactly-once effects; require idempotency keys or reconciliation where external effects can be ambiguous.
- [ ] Verify fresh operator policy/session/grants on restore; prove prior authority is not revived by a checkpoint.
- [ ] Add retention, deletion and lineage tests consistent with accepted decisions and applicable requirements.
- [ ] Profile reference-monitor, audit, checkpoint, copying and recovery overhead under representative workloads.

**Exit gate:** all declared local-profile guarantees have positive tests, adversarial tests and stated assumptions; unsupported concurrency, rollback and external-effect cases fail safely and are documented.

## Phase 3 — Unify geometric and temporal cognition

**Goal:** make geometry a coherent, inspectable cognitive subsystem rather than a collection of adjacent experiments.

- [ ] Define a versioned representation contract: encoder identity/revision, dimension, normalization, metric, coordinate semantics, owner, provenance and compatibility rules.
- [ ] Define typed interfaces for GCS retrieval, geometric state dynamics, contextual dynamics, temporal trajectory memory, anticipatory control and strategy selection.
- [ ] Ensure all derived geometric/trajectory records retain source lineage, consent/ownership and deletion propagation; geometry never grants authority or upgrades integrity.
- [ ] Establish a single lifecycle for task episodes, task switches, forgetting, checkpointing, restore and bounded retention.
- [ ] Separate observed state, predicted state, retrieved analogue, inferred relation and counterfactual candidate in types and traces.
- [ ] Add baseline implementations (persistence, global affine, contextual affine, nearest-neighbour and non-geometric retrieval) behind the same interfaces.
- [ ] Add numerical tests for scaling, normalization, dimensional mismatch, missing features, outliers, noisy dimensions, singular/ill-conditioned fits and out-of-distribution fallback.
- [ ] Add leakage-safe episode-level data splits; overlapping windows from one episode must never cross train/validation/test boundaries.
- [ ] Calibrate forecast confidence against held-out outcomes; until calibrated, label it a retrieval/distance diagnostic, not a probability.
- [ ] Connect strategy learning only to externally evaluated reward/cost. Keep strategy recommendations advisory and tool authority separate.
- [ ] Add ablations for geometry off, encoder alternatives, history length, context dimensions, memory size and novelty thresholds.
- [ ] Keep all experimental mechanisms opt-in until their own acceptance gates pass.

**Exit gate:** a single versioned geometric/temporal subsystem is consumed by the canonical runtime; lineage, lifecycle and compatibility tests pass; each mechanism has a matched baseline and a reproducible evaluation.

## Phase 4 — Close the evidence and memory feedback loop

**Goal:** distinguish retrieved content, useful evidence, verified knowledge and durable memory.

- [x] Review and complete [PR #130](https://github.com/adamlap/neural-state-architecture/pull/130): governed evidence feedback merged at `140dd437`; merged-main CI passed.
- [ ] Ensure evidence evaluators are application-owned, independently testable and cannot grant permissions or promote content directly to verified memory.
- [ ] Define evidence outcomes: useful, not useful, unknown, evaluator error, stale, contradictory and revoked.
- [ ] Test retry/cooldown behavior, duplicate retrieval, conflicting sources, evaluator exceptions and partial tool failures.
- [ ] Define explicit memory-promotion policy with provenance, source integrity, freshness, contradiction handling, owner approval where required and revocation propagation.
- [ ] Ensure memory retrieval exposes source lineage and uncertainty to downstream decisions; never equate similarity with truth.
- [ ] Add independent evidence-grounding evaluators for benchmark tasks and ensure answer graders do not rely on model self-assessment.
- [ ] Measure retrieval precision/recall, stale-memory rate, contradiction rate, evidence utility, false promotion and useful abstention.

**Exit gate:** every information-seeking cycle has an auditable outcome; untrusted retrieval cannot silently become verified memory; evidence and promotion behavior are covered by negative tests.

## Phase 5 — Build the flagship scientific benchmark

**Goal:** isolate the causal contribution of each NSA mechanism under fair conditions.

- [ ] Create a versioned benchmark specification, task generator, task manifest and immutable task-suite hashes.
- [ ] Separate development, validation and held-out test seeds/environments before tuning. Lock the test set and evaluator.
- [ ] Include task families: direct lookup, multi-hop reasoning, stale/superseded facts, contradiction, uncertainty/abstention, planning, tool use, long-horizon goals, task switching, recovery and distribution shift.
- [ ] Include realistic application tasks in addition to synthetic keyed-lookup/oracle tasks.
- [ ] Freeze model checkpoints/revisions, prompts, sampling, context limits, tool set, hardware/backend, timeout and all inference budgets.
- [ ] Compare at minimum: plain model, transcript/context baseline, retrieval-only, ReAct/standard agent, persistent agent without geometry, geometry-only, anticipation-only, fixed strategy, adaptive strategy and full NSA.
- [ ] Add random-routing and shuffled-state controls where relevant; include a no-op/broken-mechanism control to detect accidental effects.
- [ ] Use factorial/ablation design to measure interactions, not only a full-system versus plain-model comparison.
- [ ] Use identical task instances and paired seeds across arms; report any unavoidable mismatch.
- [ ] Record raw prompts/observations/actions/decisions/predictions/audit events and evaluator outputs, with privacy-safe redaction and artifact hashes.
- [ ] Measure task accuracy, wrong-answer rate, abstention coverage/risk, evidence grounding, recovery, goal completion, tool errors, tokens, model calls, wall time, peak memory and energy where instrumented.
- [ ] Report per-task-family results, sample counts, effect sizes, confidence intervals and corrected significance tests; do not rely on a single aggregate score.
- [ ] Publish a one-command runner and environment capture; validate it on a second clean machine or CI runner.
- [ ] Preserve every negative, inconclusive and failed run with its manifest.

**Exit gate:** an independent researcher can run the frozen benchmark and reproduce the tables from raw artifacts; every comparison is matched and every metric has a documented definition.

## Phase 6 — Demonstrate system-level cognitive benefit

**Goal:** test whether interactions between NSA components produce gains beyond the strongest individual component.

- [ ] Replicate the retrieval-only advantage across at least three independent held-out seeds before treating it as a stable baseline.
- [ ] Test multiple model families and at least two model sizes where practical; include a model-swap experiment without changing runtime policy.
- [ ] Compare full NSA with the strongest baseline under equal token, call, latency and tool budgets; report both quality-matched and budget-matched views.
- [ ] Test whether geometric state improves over ordinary vector retrieval and typed symbolic state on the same task instances.
- [ ] Test whether anticipatory forecasts improve downstream decisions beyond persistence and simple anomaly heuristics.
- [ ] Test whether strategy learning beats fixed, random and simple contextual-bandit baselines on unseen contexts.
- [ ] Test long-horizon persistence with interruptions, repeated goals, changing evidence, stale memory, task switches and restarts.
- [ ] Test distribution shift, noisy/missing sensors, misleading state features and adversarially selected novelty.
- [ ] Measure calibration, false alarms, missed anomalies, unnecessary deep calls and cost of anticipation.
- [ ] Run component ablations and interaction analysis to identify which combinations help, hurt or are redundant.
- [ ] Pre-register promotion criteria. A mechanism becomes default only if it yields a repeatable improvement on held-out data without unacceptable regressions in safety, cost or latency.
- [ ] If full NSA does not beat the strongest simpler baseline, simplify the default path and preserve the negative result.

**Exit gate:** at least one clearly scoped system-level benefit replicates across held-out seeds and model families under matched budgets, or the evidence-based conclusion is that no such benefit has yet been shown.

## Phase 7 — Native decision and model integration

**Goal:** connect specialist neural capabilities without making NSA dependent on one provider or model family.

- [ ] Specify provider-neutral adapter contracts for choice, verification, scoring and representation outputs.
- [ ] Keep raw model scores/logits, model revision, preprocessing and calibration metadata; never assume scores are probabilities.
- [ ] Implement a frozen-model adapter only after checkpoint, output schema, license and inference path are pinned.
- [ ] Treat Qwen-Jev as a candidate adapter, not an assumed capability; verify the exact model's task scope and outputs before integration.
- [ ] Build a tested bridge from GCS candidates to decision-head features with explicit normalization and representation-version checks.
- [ ] Compare native typed decisions against token-generated decisions from the same model and information under matched budgets.
- [ ] Test abstention, calibration, out-of-distribution behavior and confident harmful errors.
- [ ] Ensure decisions remain proposals; state mutation and external effects still cross governance.
- [ ] Keep native heads optional unless held-out results improve the quality/cost/latency frontier.

**Exit gate:** at least one reproducible, licensed adapter works through the public runtime; its contribution is measured against matched controls; governance invariants remain unchanged.

## Phase 8 — Productize and publish the result

**Goal:** make the architecture usable and the research independently inspectable.

- [ ] Ship a clean local example that installs from the built package and runs with a replaceable ordinary local model.
- [ ] Document quick start, runtime lifecycle, state schema, memory/provenance, tool registration, policy, checkpointing, recovery and troubleshooting.
- [ ] Publish API reference and migration guides; deprecate legacy paths with explicit version policy.
- [ ] Add operational telemetry for state transitions, budgets, evidence lineage, authorization and recovery without leaking sensitive content.
- [ ] Document threat model, trusted computing base, assumptions, non-goals and unsupported deployment profiles.
- [ ] Produce a research report with methods, baselines, raw artifact links, negative findings, statistical analysis and claim-status table.
- [ ] Obtain independent technical review of the security model and independent reproduction of the flagship benchmark.
- [ ] Update README, PyPI description and release notes to match demonstrated capabilities; remove unsupported or overstated claims.
- [ ] Tag a release only after clean install, full tests, benchmark reproduction and migration checks pass.

**Exit gate:** a new user can install and operate NSA; an independent reviewer can inspect security assumptions and reproduce the principal scientific result.

## Phase 9 — Advanced research (blocked on evidence from earlier phases)

These are research questions, not promised capabilities. Do not let them delay runtime consolidation or substitute for validation.

- [ ] Investigate learned latent-state encoders and compare them with frozen embeddings, symbolic features and random projections.
- [ ] Test whether geometric representations capture reusable relations or merely encode task-specific similarity.
- [ ] Investigate counterfactual transition models only with explicit uncertainty and held-out intervention tests.
- [ ] Explore direct model-computation integration (attention/KV/state interfaces) only after runtime-level benefits are established.
- [ ] Explore memory consolidation/sleep-like maintenance with retention, forgetting and poisoning controls.
- [ ] Explore self-model-driven resource allocation with external calibration and adversarial self-report tests.
- [ ] Explore multi-agent and multi-owner cognition only after K3 governance decisions and tests are complete.
- [ ] Explore bounded self-improvement only with protected invariants, reviewable diffs, rollback and independent evaluation.
- [ ] Keep consciousness claims separate: persistent state, self-models and continuous computation are not evidence of subjective experience.

**Exit gate:** each advanced direction has a falsifiable hypothesis, baseline, safety boundary and independent acceptance criteria before implementation begins.

## Release-blocking rules

- [ ] No proposed ADR is treated as accepted.
- [ ] No model output can grant itself identity, integrity, permission or verified-memory status.
- [ ] No experimental mechanism is default-on without held-out benefit and regression evidence.
- [ ] No benchmark claim is published without task hashes, model/config metadata, raw artifacts and uncertainty.
- [ ] No claim of rollback resistance, exactly-once effects, formal verification, general intelligence or consciousness without evidence that specifically supports it.
- [ ] No legacy runtime is removed before parity, migration and rollback criteria pass.
- [ ] No release is cut while required CI, clean-install or security regression checks are failing.

## Progress log

Append a dated entry whenever work is started, completed, blocked or materially re-scoped. Link commits, PRs, runs and experiment artifacts.

| Date | Phase/task | Change or evidence | Status | Links |
|---|---|---|---|---|
| 2026-12-22 | Plan created | Initial execution tracker based on `main` at `9fa985d` and current roadmap/ADR review. | Created | [main](https://github.com/adamlap/neural-state-architecture/tree/main) |
| 2026-12-22 | Phase 0 baseline refresh | Refreshed main at `7b5017a`; inventoried 46 non-main branches and the sole open PR #130; recorded active CI runs and outstanding reproducibility gaps. Published the baseline report. | Partial — first and last Phase 0 tasks complete; CI still running | [baseline report](NSA_BASELINE_2026-12-22.md) · [PR #130](https://github.com/adamlap/neural-state-architecture/pull/130) · [main tests](https://github.com/adamlap/neural-state-architecture/actions/runs/50923051282) · [residency](https://github.com/adamlap/neural-state-architecture/actions/runs/50923051316) |
| 2026-12-22 | Runtime/state ownership inventory | Traced the public `nsa.NSA` facade, both CCE paths, unified/governed/persistent cognition, integrated sensory runtime, sensory assistant, legacy torch runtimes and checkpoint/memory stores. Recorded seven concrete consolidation findings; full package call graph remains open. | Partial | [runtime ownership inventory](NSA_RUNTIME_OWNERSHIP_INVENTORY.md) · [existing sensory state audit](../research/NSA_STATE_OWNERSHIP_AUDIT.md) |
| 2026-12-22 | Capability/evidence and branch audit | Published the capability-to-test/evidence map; audited the 32-claim legacy registry and documented why its status verifier is not proof; compared recursive Git trees for all 46 non-main branches; salvaged the unique strategic-modulation test into main. | Partial — evidence map and branch tree triage complete; clean full-test rerun and reference experiment reproduction remain open | [evidence map](NSA_EVIDENCE_MAP.md) · [branch audit](NSA_BASELINE_2026-12-22.md) · [test commit](https://github.com/adamlap/neural-state-architecture/commit/d494d276b30cbe29d7b6e631bbb123e19f79058e) · [PR #130](https://github.com/adamlap/neural-state-architecture/pull/130) |
| 2026-12-22 | Runtime consolidation target | Defined the single-runtime target: `nsa.NSA` facade, one canonical CCE commit path, governed cognitive runtime, sensory ingress, persistent controller and legacy migration boundaries. Specified state ownership, concurrency, checkpoint and release gates. | Design complete; implementation ongoing | [runtime consolidation target](NSA_RUNTIME_CONSOLIDATION_TARGET.md) · [runtime inventory](NSA_RUNTIME_OWNERSHIP_INVENTORY.md) |
| 2026-12-22 | PR #134 — verified trajectory replay | Merged v3 hash-chained trajectory journal, schema/state/event/receipt validation, full typed replay, explicit legacy v2 opt-in, event-counter restoration and deeply immutable public trajectory snapshots. PR CI and post-merge main NSA/package/residency workflows passed. | Merged and validated | [PR #134](https://github.com/adamlap/neural-state-architecture/pull/134) · [NSA CI](https://github.com/adamlap/neural-state-architecture/actions/runs/51022121710) · [package](https://github.com/adamlap/neural-state-architecture/actions/runs/51022121650) · [residency](https://github.com/adamlap/neural-state-architecture/actions/runs/51022121607) |

## Current known blockers and starting points

- [x] PR #130 — governed evidence feedback — merged and validated; strict evaluator validation, failure-path tests and evaluation outside the cognitive state lock are in main.
- [x] Refresh the main-branch CI state after PR #134: NSA tests, package build/isolated install and residency smoke all passed on `5e7bb06`.
- [ ] Resolve the applicable proposed ADRs before multi-owner sharing, provenance retention or external sensory-principal changes.
- [x] Reconcile this tracker with the documentation, package-workflow and branch-test changes after the original `7b5017a` baseline; the current main HEAD and CI snapshot are recorded in the baseline report.
- [ ] Assign owners and target dates only after the refreshed baseline and dependency graph are confirmed.

---

**Working rule:** prefer one small, reviewable, tested integration at a time. Update this file in the same PR that completes a task, and link the exact evidence. This plan is intentionally checkable; checkboxes are not status claims until their exit criteria are met.


### 2026-12-22 — baseline refreshed and first runtime consolidation implemented

- Merged PR #130, `feat(runtime): close governed evidence feedback loop`, at `140dd437b61199f03b5d9a1c5ce1c72cb2224bf6`.
- Main CI on that code revision passed: NSA tests run `50928716014` (1,695 passed, 12 skipped, 1 warning; focused SNM 18 passed; configurable SNM runtime 7 passed; HSF unit tests 32 passed; CCE invariants, self-state smoke, native transformer probe and temporal attention sweep passed). HSF research benchmarks were skipped by the explicit opt-in flag.
- Main package build/isolated install `50928715998` and residency smoke `50928716023` passed.
- Published `docs/NSA_TEMPORAL_ATTENTION_RESULTS_2026-12-22.md`; raw 27-file result artifact is attached to run `50928716014`. The strongest synthetic result is 100% persistent-change cue selection on baseline and held-out seeds; the same predictor scores 0% on transient-pulse onset and selects the offset 100%. Task-conditioned performance depends on the supplied prior being correctly ordered.
- Merged PR #131 at `e042cb221254206e5501aab7797e02c1a1ee169f`. Its merge-commit CI run `50930710360` passed the full suite, focused SNM tests, configurable SNM runtime, CCE invariants, self-state smoke, native transformer probe, temporal attention sweep and HSF unit tests; the package build `50930710359` passed. HSF research benchmarks remained intentionally skipped.
- Main is now at `e042cb221254206e5501aab7797e02c1a1ee169f`. Post-merge main NSA, package and residency workflows were triggered (`50931503875`, `50931503618`, `50931503828`) and were pending/queued at the time of this update.
- Non-blocking cleanup warnings to track: setuptools' TOML-table `project.license` deprecation (deadline 2027-02-18), unset `pytest-asyncio` default fixture loop scope, and `actions/upload-artifact@v4` Node 20 deprecation.

**Phase 0 remains open:** the complete runtime call graph/state-ownership inventory, reference-experiment reproduction, and historical/invalid benchmark registry are not yet complete. Do not mark the phase exit gate satisfied.


### 2026-12-22 — PR #131 merged; canonical CCE writer increment complete

- PR #131 merged to `main` at `e042cb221254206e5501aab7797e02c1a1ee169f`.
- The PR merge-commit workflow `50930710360` passed the full suite and all enabled research/unit checks; package build `50930710359` passed. The main post-merge workflows were triggered and are being checked separately.
- The public `NSARuntime` now has one CCE scheduler: `_cce` is a compatibility alias to `_canonical_cce.engine`. Sync, async and scheduler transitions share the canonical operation gate; intake is bounded and FIFO; explicit transitions, restore and state-only checkpoints reject unsafe pending/active work.
- This resolves the dual-scheduler portion of R-INV-01, but not the complete state-ownership problem. `NSARuntime.state` remains a mutable facade mirror; the low-level transaction engines remain exposed; the intake queue is in-memory; journal restore does not replay trajectory; and `save()` persists CanonicalState only. These remain explicit Phase 1/2 tasks.


### 2026-12-22 — PR #132 merged; NSARuntime shadow state removed

- PR #132 merged to `main` at `7a98261edc669099e155e56b7ccaf979c670dee8`.
- PR CI run `50933210983` passed: 1,698 tests passed, 12 skipped, 1 warning; focused SNM tests (18), configurable SNM runtime (7), HSF unit tests (32), CCE invariants, self-state smoke, native transformer probe and temporal attention sweep passed. HSF research benchmarks remained opt-in. Package build `50933211065` passed.
- `NSARuntime.state` is now a read-only view of `CanonicalCCERuntime.state`. The mutable facade mirror, commit callback and lossy `_sync_canonical()` bridge are gone. Observation, stream-outcome, model-response and System-One updates use typed CCE transitions.
- `step()` now commits the prompt observation strictly before generation; it fails without queueing or recording a duplicate prompt when the writer is busy or prior intake is pending. Standalone `observe()` can enqueue and exposes pending count.
- M2 (canonical CanonicalState ownership by NSARuntime) is complete. Remaining runtime gates: low-level transaction-engine handles, durable intake/effect recovery, full journal trajectory replay, full cognitive checkpointing, and integration of governed/unified/sensory/persistent-cognition state domains.
- Main post-merge runs on `7a98261` were triggered: NSA tests `50934199949` (queued), package `50934200069` (in progress), residency `50934200038` (in progress) at the time of this update.


### 2026-12-22 — PR #133 merged; public engine bypass removed

- PR #133 merged to `main` at `62900d1ffb90fb926e6bf0987412a924b4130ecf`.
- PR CI run `50935166345` passed: 1,709 tests passed, 12 skipped, 1 warning; focused SNM tests (18), configurable SNM runtime (7), CCE invariants, self-state smoke, native transformer probe, temporal attention sweep and HSF unit tests (32) passed. HSF research benchmarks remained opt-in. Package build `50935166360` passed.
- `CanonicalCCERuntime` no longer exposes the sync/async transaction-engine handles. Its scheduler surface is a read-only control view without `set_state`; its trajectory surface is an immutable snapshot. Read-only counters and a supported provenance-window configuration API replace direct engine inspection/mutation.
- R-INV-01 is resolved at the supported public API boundary. Remaining gaps: journal trajectory replay, volatile queue durability, uncertain external-effect recovery, stateful proposal revision/rebase semantics, and full cognitive/sensory/persistent-state integration.
- Main post-merge workflows on `62900d1` were triggered: NSA tests `50936021807`, package `50936021837`, residency `50936021754` (queued at the time of this update).



### 2026-12-22 — PR #134 merged; journal replay complete

- PR #134, feat(cce): restore verified trajectory history from journal, merged to main at 5e7bb06bfde8e6bddc4bd5448f05fd7dc9497298.
- PR NSA workflow 51021308362 passed: 1,716 tests passed, 12 skipped, 1 warning; focused SNM tests (18), configurable SNM runtime (7), CCE invariants, self-state smoke, native transformer probe, temporal attention sweep and HSF unit tests (32) passed. HSF research benchmarks remained opt-in.
- PR package build 51021308351 passed.
- Merged-main NSA workflow 51022121710 passed with the same suite totals and enabled checks. Main package build 51022121650 and residency smoke 51022121607 passed; residency smoke/end-to-end suites reported 80 and 16 passing tests respectively.
- Journal v3 now verifies a canonical JSON hash chain and reconstructs the full CCE trajectory, typed events, receipts and event counter. Legacy v2 history requires explicit allow_legacy=True.
- Integrity boundaries remain: no external trusted hash anchor (so no rollback/tail-truncation protection), process-local journal locking, no atomic transaction spanning external effects/state/journal, and no durable intake queue. No exactly-once claim is made.
- Next implementation increment: specify durable intake and uncertain-effect recovery, including operation IDs, queue lifecycle states, safe replay rules and explicit reconciliation for ambiguous effects.


## Active milestone — unified runtime and verified persistent reasoning

The next implementation slice is defined in [NSA Unified Runtime Milestone](NSA_UNIFIED_RUNTIME_MILESTONE.md). It deliberately separates runtime integration acceptance from scientific capability claims. The benchmark protocol is frozen in [NSA Flagship Benchmark Specification](NSA_FLAGSHIP_BENCHMARK_SPEC.md).

- [ ] M3: compose governed cognition and canonical CCE behind one application lifecycle, with one writer and explicit state-revision mapping.
- [ ] M4: integrate sensory ingress and persistent goals with paired, versioned checkpoint manifests and fail-closed partial restore.
- [ ] M5: migrate the sensory assistant to the integrated runtime after parity tests; remove duplicate loops only after usage and compatibility evidence.
- [ ] Scientific gate: reproduce the Qwen held-out comparison, repair two-hop regressions, and run the frozen factorial benchmark before claiming improved reasoning.

These tasks remain unchecked until implementation, tests, CI and evidence are merged on main.


### 2026-12-23 — integrated runtime lifecycle increment

- Merged PR #137: milestone and benchmark acceptance contracts.
- Merged PR #138: versioned integrated-runtime snapshot with explicit sensory/cognitive revision vector; legacy snapshot API preserved.
- PR #139 implements operation admission and graceful shutdown for the integrated sensory/cognitive runtime. Shutdown rejects new operations, asks an active persistent goal to stop after its current cycle, waits for admitted work to finish, and closes sensory intake. Concurrent close calls are serialized.
- Added tests for terminal/idempotent close and for shutdown waiting on blocked cognition while rejecting new work.
- This is not M3 completion: NSARuntime's CanonicalCCERuntime and NSAOperatingRuntime's PersistentCognitiveState are still distinct state owners. A safe writer/revision adapter and cross-domain failure semantics remain required before claiming unified canonical ownership.


### 2026-12-23 — canonical cognitive channels and sensory writer adapter

- Main now includes PR #139 graceful integrated-runtime shutdown; its post-merge NSA test workflow passed.
- Added canonical typed working/self/goal/uncertainty channels to `CanonicalState`, with finite-value/dimension validation and no hard-authority mutation path.
- Added `CognitiveStateUpdate` to sync/async CCE transactions and durable TickInput v4. Optimistic expected-step checks reject stale replacement proposals; typed delta updates are rebased inside the canonical writer.
- Canonical state checkpoint schema v3 persists these channels; v1/v2 payloads remain readable and migratable. Durable intake v1/v2/v3 remains readable. Default-channel canonical digests preserve the legacy digest representation.
- Added `CanonicalCognitiveFeedback` and a canonical-writer mode for `NSAOperatingRuntime`; the sensory path no longer needs a second `PersistentCognitiveState` writer.
- Integrated versioned snapshots now expose a third revision component for canonical CCE state.
- New tests cover state validation, digest coverage, codec migration, durable intake, stale updates, sensory writer ownership and integrated revision visibility.
- This increment is not yet merged and CI is pending. M3 remains open because governed cognitive workspace and persistent-goal state still need explicit revision/recovery contracts; M4/M5 and the scientific gate remain open.


- Follow-up hardening: each integrated sensory observation carries the canonical CCE revision it observed; checkpoint evidence v2 records that revision. Canonical cognitive updates require provenance or an evidence ID at the transaction boundary.


### 2026-12-23 — canonical application construction path

- Added a factory that constructs IntegratedCognitiveRuntime around an existing CanonicalCCERuntime, including an NSARuntime-like agent's canonical_cce property.
- The factory explicitly forbids injecting a second PersistentCognitiveState or alternate canonical feedback writer through operating options.
- Factory tests verify shared identity and the absence of a sensory shadow state. This is still an implementation branch pending CI; it does not close M3-M5.


### 2026-12-23 — coordinated checkpoint implementation

- Added sensory-region checkpoint/restore for trailing fields, predictive velocity/error state, timestamps, attention reliability and counters; pending bus events and active consumers fail closed.
- Added operating-runtime checkpoint/restore in canonical mode, including queue/backpressure configuration and runtime counters.
- Extended governed GoalStore writes with a typed manifest extension so integrated state can be saved in the same atomic replacement as cognitive workspace, goal and governance state.
- Added a canonical CCE checkpoint guard holding commit and intake locks through the integrated GoalStore write.
- Integrated manifest binds canonical state digest/revision and trajectory head to sensory and cognitive revisions. Restore verifies all of them.
- Restore refuses running goals, pending/uncertain CCE intake, missing multi-step canonical journal history and checkpointed hard-state authority. Credentials/tool grants are not restored and external actions are not replayed.
- New round-trip, tamper, pending-intake, authority and guard tests are in progress. M4 remains open until full CI and crash-injection evidence pass.


### 2026-12-23 — sensory assistant migration slice

- Replaced the assistant's private NSARuntime with IntegratedCognitiveRuntime backed by CanonicalCCERuntime and GovernedCognitiveRuntime.
- Finished episode text now enters the canonical CCE with source provenance and the governed workspace as untrusted evidence. Text features also pass through the shared sensory substrate using a deterministic signed-hash projection; this is not a learned semantic embedding.
- Questions and autonomous thoughts now route through the same CognitiveModel adapter and governed proposal path. No assistant code calls the backend directly outside that adapter.
- Added a dedicated event-loop bridge for the existing synchronous assistant API and a graceful close hook on API shutdown.
- M5 remains open: episode segmentation, presence, expectation, watch and narrative state are still application-owned and need explicit checkpoint/restore semantics plus full behavior-parity tests.


### 2026-12-26 — application checkpoint extension seam

- Main at `631f44a8c5b233ff524fb1d02ca0cb324c65898e`; post-merge NSA tests, package build/isolated install and residency smoke all passed (runs `51945336540`, `51945336493`, `51945336588`).
- Added an optional, versioned JSON application payload to the integrated GoalStore manifest. It is written under the existing canonical checkpoint guard and same atomic GoalStore replacement as canonical CCE, sensory and governed cognitive/goal state.
- Restore accepts both the legacy integrated manifest and the extended manifest, validates/copies the optional application payload, and exposes it as `runtime.application_checkpoint_state`. Unversioned or non-finite/non-JSON payloads fail closed.
- Added tests for application payload round-trip and invalid payload rejection. This is a persistence seam only: SensoryAssistant has not yet wired its full application state into it, and no M5 completion claim is made.


### 2026-12-26 — unified runtime persistence and assistant restart

- Merged PR #145: versioned application payloads share the atomic integrated GoalStore generation.
- Merged PR #147: SensoryAssistant operation admission, checkpoint quiescence and shutdown draining.
- Merged PR #150: canonical CCE trajectory snapshots are embedded and validated, enabling self-contained multi-step local restore.
- Merged PR #151: SensoryAssistant now snapshots/restores episodes, open and pending events, presence, timescale context, expectations, watches, learned percepts, System 1, trigger state, thoughts, narrative histories and counters. `checkpoint_local(path)` and `restore_local(backend, path)` bind this state to the integrated checkpoint generation.
- PR #151 full NSA tests, focused SNM tests, CCE invariants, smoke/probe checks and package build passed. Post-merge main workflows are running.
- M5 remains open: API behaviour parity for restored questions, blocked-model intake, backend errors and shutdown is the next test slice. The facade does not currently expose a general tool registry, so tool-grant parity is not claimed.
- M4 remains open for crash-injection and broader interrupted-write/recovery evidence. No multi-process writer, exactly-once effect, rollback-resistance or authority-restoration claim is made.


### 2026-12-26 — restart parity and crash-recovery validation

- Merged PR #152: restored assistant API parity for ordinary questions and backend errors; verified sensor intake remains responsive during blocked inference; shutdown drains in-flight work and closes a restored runtime even if its loop was never started. Full NSA and package checks passed.
- PR #153 adds process-crash injection at the checkpoint commit boundary: process exit after temp-file flush but before rename, and process exit after rename but before parent-directory fsync. It verifies recovery reads a complete prior or next generation, never a partial mixture, and ignores orphan temporary files.
- PR #153 also tests partial temporary writes and makes POSIX directory metadata durability explicit by fsyncing the parent directory after atomic replacement.
- These tests establish process-crash behavior on the CI filesystem, not hardware power-loss guarantees. Directory-fsync failure after rename is reported as an uncertain-durability outcome while the new complete generation remains visible.
- Remaining M4 gates: cross-process writer exclusion, stale-generation/owner semantics, interrupted restore, rollback anchoring and authority refresh. Exactly-once external effects remain explicitly unsupported.
