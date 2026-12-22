# NSA baseline report — 2026-12-22

This report records the Phase 0 repository refresh. It is an inventory, not a claim that the full reproducibility gate has passed.

## Repository snapshot

- Repository: [adamlap/neural-state-architecture](https://github.com/adamlap/neural-state-architecture)
- Default branch: `main`
- Reviewed HEAD: [`5e7bb06bfde8e6bddc4bd5448f05fd7dc9497298`](https://github.com/adamlap/neural-state-architecture/commit/5e7bb06bfde8e6bddc4bd5448f05fd7dc9497298) — `feat(cce): restore verified trajectory history from journal`
- Previous reviewed baseline: `e52e7b02fa220a9880f8464a77a67f72b2a66453`
- Execution tracker: [NSA Next-Level Execution Plan](NSA_NEXT_LEVEL_EXECUTION_PLAN.md)

## Pull requests and branches

- Open pull requests: **none** as of this refresh.
- Recently merged implementation PRs:
  - [#130 — governed evidence feedback](https://github.com/adamlap/neural-state-architecture/pull/130), merge `140dd437`.
  - [#131 — canonical CCE writer lifecycle](https://github.com/adamlap/neural-state-architecture/pull/131), merge `e042cb2`.
  - [#132 — CanonicalState sole ownership](https://github.com/adamlap/neural-state-architecture/pull/132), merge `7a98261`.
  - [#133 — remove public mutable engine handles](https://github.com/adamlap/neural-state-architecture/pull/133), merge `62900d1`.
  - [#134 — verified trajectory replay](https://github.com/adamlap/neural-state-architecture/pull/134), merge `5e7bb06`.

### Branch inventory

GitHub currently returns 50 branch refs including main (49 non-main). The prior recursive Git-tree/blob audit covered 46 non-main branch heads and found no unique branch-only source module beyond the already-salvaged strategic-modulation test and PR #130 artifacts. The newer refs include the recently merged runtime branches; a fresh complete tree comparison of all 49 non-main refs has not been rerun. Ahead/behind counts alone are not evidence of unique unmerged code. Do not merge or delete stale branches wholesale.

The earlier tree audit remains useful as a dated snapshot: it found overlapping work families in runtime/cognition, sensory integration, residency/model execution, research/evaluation and infrastructure. The strategic-modulation test was salvaged into main in commit [d494d27](https://github.com/adamlap/neural-state-architecture/commit/d494d276b30cbe29d7b6e631bbb123e19f79058e).

## CI snapshot

All three post-merge main workflows for `5e7bb06` passed:

- NSA tests: [run 51022121710](https://github.com/adamlap/neural-state-architecture/actions/runs/51022121710) — 1,716 passed, 12 skipped, 1 warning; focused SNM tests (18), configurable SNM runtime (7), CCE invariants, self-state smoke, native transformer probe, temporal-attention sweep and HSF unit tests (32) passed. HSF research benchmarks were skipped by explicit opt-in.
- Package build and isolated wheel/sdist installation: [run 51022121650](https://github.com/adamlap/neural-state-architecture/actions/runs/51022121650) — passed.
- Residency smoke and end-to-end checks: [run 51022121607](https://github.com/adamlap/neural-state-architecture/actions/runs/51022121607) — passed; the two reported pytest groups passed 80 and 16 tests.

The PR #134 head also passed its full NSA workflow [51021308362](https://github.com/adamlap/neural-state-architecture/actions/runs/51021308362) and package build [51021308351](https://github.com/adamlap/neural-state-architecture/actions/runs/51021308351).

## Evidence and architecture findings

1. The root `PLAN.md` and ADR register remain the governing architecture documents. Proposed ADRs are not implementation authority.
2. The accepted architecture explicitly requires one governed runtime, sensory integration as a runtime client, and opt-in experimental geometry until matched-baseline benefit is shown.
3. The held-out cognitive-allocation result recorded in `PLAN.md` remains the important reference: retrieval-only reached 73% versus 33% plain 3B, while full allocation reached 45%, random routing 44%, and full plus evidence check 27%. The whole allocation stack has not demonstrated benefit.
4. The newer seed-2 low-gain experiment is development evidence, not an independent held-out replication.
5. The writer gate still spans external effects in the canonical CCE path. PR #130 moved independent evidence evaluation outside its cognitive state lock, but the broader operation/effect lifecycle still needs separation and uncertain-outcome handling.
6. This refresh did not run a clean local checkout, package wheel/sdist build, isolated install, or re-run the retrieval/allocation reference experiment. Those remain Phase 0 tasks.

## Phase 0 disposition

- Repository/PR/branch/CI refresh: completed and recorded.
- Clean-environment test matrix: the merged-main NSA suite, focused checks, package build and residency smoke all passed; HSF research benchmarks remain opt-in.
- Wheel/sdist and isolated install: passed on the merged-main package workflow.
- Runtime/state-owner/call-graph inventory: source-based inventory exists; complete static package call graph remains unfinished.
- Capability-to-test/benchmark/evidence map: not yet completed.
- Reference experiment reproduction and artifact audit: not run.
- Baseline report: refreshed through PR #134 and merged-main CI.

Do not mark Phase 0 complete until the reference experiment reproduction, historical/invalid benchmark audit and complete call-graph inventory are finished.


## Follow-up validation and branch triage (2026-12-22)

- Published [runtime/state ownership inventory](NSA_RUNTIME_OWNERSHIP_INVENTORY.md) and [capability/evidence map](NSA_EVIDENCE_MAP.md).
- Added [package build and isolated-install workflow](../.github/workflows/package.yml). On main commit `4f4b324`, the NSA test workflow, residency smoke workflow and package build/isolated wheel+sdist install all completed successfully: [NSA tests 50924197955](https://github.com/adamlap/neural-state-architecture/actions/runs/50924197955), [residency 50924197984](https://github.com/adamlap/neural-state-architecture/actions/runs/50924197984), [package 50924198125](https://github.com/adamlap/neural-state-architecture/actions/runs/50924198125).
- The package workflow also passed on updated PR #130 head `b019b86`: [package run 50924889581](https://github.com/adamlap/neural-state-architecture/actions/runs/50924889581).
- PR #130's updated NSA test workflow [50924889696](https://github.com/adamlap/neural-state-architecture/actions/runs/50924889696) was still in progress at report update; the previous tested head passed its full test suite and research sweep.
- Main gained the salvaged strategic modulation test in commit `d494d27`. Its fresh NSA tests, residency smoke and package runs were still queued/in progress: [NSA tests 50925292988](https://github.com/adamlap/neural-state-architecture/actions/runs/50925292988), [residency 50925292944](https://github.com/adamlap/neural-state-architecture/actions/runs/50925292944), [package 50925292972](https://github.com/adamlap/neural-state-architecture/actions/runs/50925292972).
- The current evidence registry has a separate integrity/epistemic-status design defect. See the [evidence map](NSA_EVIDENCE_MAP.md#legacy-evidence-registry-audit); the old `results/evidence_manifest.json` must not be used as proof of current whole-system validation.


## Follow-up — 2026-12-22

The initial baseline snapshot above was taken before the next implementation and CI cycle. Subsequent verified changes:

- PR #130 (`feat(runtime): close governed evidence feedback loop`) merged to `main` at `140dd437b61199f03b5d9a1c5ce1c72cb2224bf6`.
- Main NSA CI run [50928716014](https://github.com/adamlap/neural-state-architecture/actions/runs/50928716014) passed: 1,695 tests passed, 12 skipped, 1 warning; focused SNM tests (18), configurable SNM runtime tests (7), and HSF unit tests (32) passed. CCE runtime invariants, self-state smoke, native transformer probe and temporal attention sweep also passed. HSF research benchmarks were intentionally skipped by the workflow's opt-in flag.
- Main package build and isolated install [50928715998](https://github.com/adamlap/neural-state-architecture/actions/runs/50928715998) passed. Residency smoke [50928716023](https://github.com/adamlap/neural-state-architecture/actions/runs/50928716023) passed.
- Added [NSA temporal attention results](NSA_TEMPORAL_ATTENTION_RESULTS_2026-12-22.md). The complete raw 27-file JSON artifact is attached to [run 50928716014](https://github.com/adamlap/neural-state-architecture/actions/runs/50928716014). The report records both positive and negative findings: persistent change-point selection generalizes across held-out seeds in the synthetic benchmark; transient pulses are systematically missed; task-conditioned results are sensitive to the correctness of the supplied goal prior.
- PR #131 is the first implementation increment toward one canonical runtime. It consolidates the CCE scheduler and transition writer, bounds queued intake, rejects unsafe restore/checkpoint operations, and synchronizes the public facade state. Its first tested revision passed the full test suite and package build; a clean follow-up run is in progress after removing temporary workflow branch filters.

Current main after the report addition: `138f7d0a0413d0a9aeaced10a98e19d494013b76`. The Phase 0 exit gate is still open because the complete runtime call graph/state-owner inventory, reference experiment reproduction, and historical/invalid benchmark registry remain unfinished.


## Follow-up — PR #131 merged (2026-12-22)

- PR #131, `feat(runtime): consolidate canonical CCE state and writer lifecycle`, merged to `main` at `e042cb221254206e5501aab7797e02c1a1ee169f`.
- Merge-commit NSA workflow [50930710360](https://github.com/adamlap/neural-state-architecture/actions/runs/50930710360) passed the full test suite, focused SNM tests, configurable SNM runtime, CCE invariants, self-state smoke, native transformer probe, temporal attention sweep and HSF unit tests. HSF research benchmarks were skipped by the explicit opt-in flag.
- Package build and isolated install [50930710359](https://github.com/adamlap/neural-state-architecture/actions/runs/50930710359) passed.
- The public agent now uses one canonical CCE scheduler for manual, sync, async and background transitions. The transition writer is serialized, queued intake is bounded/FIFO, and unsafe explicit ticks/restores/checkpoints fail rather than bypassing or dropping pending work.
- Remaining limitations are material: the facade still keeps a mutable `state` mirror; low-level transaction engine handles remain exposed; the queue is not durable; journal restore does not replay trajectory; and `save()` persists CanonicalState only, not the full runtime or cognitive memory/controller state.
- Main post-merge workflows on `e042cb2` were triggered separately: NSA tests [50931503875](https://github.com/adamlap/neural-state-architecture/actions/runs/50931503875), package [50931503618](https://github.com/adamlap/neural-state-architecture/actions/runs/50931503618), residency [50931503828](https://github.com/adamlap/neural-state-architecture/actions/runs/50931503828).


## Follow-up — PR #132 merged (2026-12-22)

- PR #132, `refactor(agent): make CanonicalCCERuntime the sole state owner`, merged to `main` at `7a98261edc669099e155e56b7ccaf979c670dee8`.
- PR NSA workflow [50933210983](https://github.com/adamlap/neural-state-architecture/actions/runs/50933210983) passed: 1,698 tests passed, 12 skipped, 1 warning; focused SNM tests, configurable SNM runtime, CCE invariants, self-state smoke, native transformer probe, temporal attention sweep and HSF unit tests passed. HSF research benchmarks remained opt-in.
- Package build [50933211065](https://github.com/adamlap/neural-state-architecture/actions/runs/50933211065) passed.
- The mutable NSARuntime CanonicalState mirror and lossy compatibility sync bridge are removed. `NSARuntime.state` is now a read-only canonical CCE view. Supported observations, model-response updates, stream outcomes and System-One updates use typed transitions.
- Strict prompt intake in `step()` prevents backend generation when the writer is busy or prior intake remains pending; it does not queue a prompt that would need to be resubmitted.
- This closes the canonical CanonicalState owner portion of M2. Remaining work includes narrowing public transaction-engine handles, durable queue/effect recovery, journal trajectory replay, full runtime checkpointing and integration of separate cognitive/sensory/persistent state domains.
- Main post-merge runs on `7a98261`: NSA tests [50934199949](https://github.com/adamlap/neural-state-architecture/actions/runs/50934199949), package [50934200069](https://github.com/adamlap/neural-state-architecture/actions/runs/50934200069), residency [50934200038](https://github.com/adamlap/neural-state-architecture/actions/runs/50934200038).


## Follow-up — PR #133 merged (2026-12-22)

- PR #133, `refactor(cce): remove public mutable engine handles`, merged to `main` at `62900d1ffb90fb926e6bf0987412a924b4130ecf`.
- PR NSA workflow [50935166345](https://github.com/adamlap/neural-state-architecture/actions/runs/50935166345) passed: 1,709 tests passed, 12 skipped, 1 warning; focused SNM tests, configurable SNM runtime, CCE invariants, self-state smoke, native transformer probe, temporal attention sweep and HSF unit tests passed. HSF research benchmarks remained opt-in.
- Package build [50935166360](https://github.com/adamlap/neural-state-architecture/actions/runs/50935166360) passed.
- Public transaction-engine handles were removed; the scheduler and trajectory now have read-only public views. This closes the supported-API bypass portion of R-INV-01.
- Main post-merge workflows on `62900d1`: NSA tests [50936021807](https://github.com/adamlap/neural-state-architecture/actions/runs/50936021807), package [50936021837](https://github.com/adamlap/neural-state-architecture/actions/runs/50936021837), residency [50936021754](https://github.com/adamlap/neural-state-architecture/actions/runs/50936021754).


## Follow-up — PR #134 merged (2026-12-22)

- PR #134, feat(cce): restore verified trajectory history from journal, merged at [5e7bb06](https://github.com/adamlap/neural-state-architecture/commit/5e7bb06bfde8e6bddc4bd5448f05fd7dc9497298).
- The journal now writes v3 canonical JSON hash-chained records, validates retained records and state snapshots, reconstructs typed trajectory events/receipts, restores event counters and exposes deeply immutable public snapshots.
- Legacy v2 journal recovery is explicit opt-in because those records have no historical hash chain.
- PR NSA tests [51021308362](https://github.com/adamlap/neural-state-architecture/actions/runs/51021308362) and package build [51021308351](https://github.com/adamlap/neural-state-architecture/actions/runs/51021308351) passed. The merged-main NSA, package and residency workflows [51022121710](https://github.com/adamlap/neural-state-architecture/actions/runs/51022121710), [51022121650](https://github.com/adamlap/neural-state-architecture/actions/runs/51022121650) and [51022121607](https://github.com/adamlap/neural-state-architecture/actions/runs/51022121607) also passed.
- Remaining persistence gaps: no external trusted hash anchor, no rollback/tail-truncation protection, process-local writer locking only, volatile intake queue, no uncertain-effect reconciliation protocol, and no atomic transaction spanning external effect, state commit and journal append.
- Current main has no open PRs. GitHub lists 50 branches including main; the full tree audit has not yet been rerun for all 49 non-main refs.
