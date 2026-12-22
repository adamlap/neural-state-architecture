# NSA baseline report — 2026-12-22

This report records the Phase 0 repository refresh. It is an inventory, not a claim that the full reproducibility gate has passed.

## Repository snapshot

- Repository: [adamlap/neural-state-architecture](https://github.com/adamlap/neural-state-architecture)
- Default branch: `main`
- Reviewed HEAD: [`7b5017a6a60c50f2d2c0087675f9eeab94aac2fd`](https://github.com/adamlap/neural-state-architecture/commit/7b5017a6a60c50f2d2c0087675f9eeab94aac2fd) — `docs: add NSA next-level execution plan`
- Previous implementation baseline: `9fa985d22faf40a1889f800429f5aa7a3c6efbb0`
- Execution tracker: [NSA Next-Level Execution Plan](NSA_NEXT_LEVEL_EXECUTION_PLAN.md)

## Pull requests and branches

### Open pull request

Only one open PR was returned by GitHub:

- [#130 — close the governed evidence feedback loop](https://github.com/adamlap/neural-state-architecture/pull/130)
- Current head: `4115eb9b15bf290bfbfcaa8579881ebe0f2b3a40`
- Base recorded by PR: `89db25bb1afdc0d69252eed369c0cb7ca17a9fff`; current main has advanced to `7b5017a6`.
- Branch comparison: 5 commits ahead and 6 behind main; GitHub reports mergeable.
- Scope: 3 files — governed evidence feedback documentation, `UnifiedCognitiveRuntime`, and focused tests.
- The original PR-head test run [50816852859](https://github.com/adamlap/neural-state-architecture/actions/runs/50816852859) passed before the latest hardening commits.
- Review hardening added strict `bool | None` result validation (so integers such as `1` are not accepted as booleans), an accurate awaitable type, and tests for invalid evaluator output and evaluator exceptions. The new head run [50923342706](https://github.com/adamlap/neural-state-architecture/actions/runs/50923342706) was in progress at the time of this report.
- The evaluator does not grant authority or promote retrieved content to verified memory. A remaining architectural concern is that the runtime currently awaits tool execution and the new evaluator while holding its state lock. Root `PLAN.md` already records this executor-lock defect as E-04; it must be addressed in runtime consolidation rather than silently treated as solved by this PR.

### Branch inventory

GitHub returned 47 branches including `main` (46 non-main branches). Comparison against current main found:

- 35 branch refs have nonzero commit-graph `ahead_by` counts and divergence from main; this does **not** mean they contain unique unmerged code.
- 11 branches have zero commits ahead and are only behind main.
- No branch was fast-forward-only relative to main.

The 11 behind-only branches are: `feat/earned-trust`, `feat/nsa-experiment-record-replay`, `feat/nsa-local-control-harness`, `feat/nsa-operating-runtime-core`, `feat/predictive-self-organisation`, `feat/semantic-conditions`, `feat/sensory-expectations`, `feat/sensory-runtime-orchestration`, `research/coherent-state-foundation`, `research/holographic-state-field`, and `tmp/pr127-base-refresh`.

The divergent branches fall into several overlapping work families. A recursive Git-tree/blob comparison was then run for all 46 branch heads against the reviewed main tree:

- Runtime/cognition: anticipatory control and task evaluation, contextual and learned geometric dynamics, geometric substrate, native decision heads, persistent cognition, public APIs/state migrations, strategic feedback/system-one integration, temporal trajectory memory.
- Sensory/runtime integration: continuous sensory substrate and continuous system-one control plane.
- Residency/model execution: adaptive residency, MoE device-map hardening, substrate coordinator, prefetch telemetry, benchmark/cache grids, complete residency integration, universal model residency.
- Research/evaluation: architecture audit reset, benchmark v1, selective-memory benchmark v2, temporal-memory v3.
- Infrastructure/integration: CI workflow consolidation, Ollama server and task adapter, operating-environment defaults, Jarvis integration.

**Tree-audit result:** the only branch-only application source/test/documentation artifacts found were PR #130's `docs/GOVERNED_INFORMATION_GATHERING.md` and `tests/test_governed_evidence_feedback.py`, plus `tests/test_strategic_neural_modulation.py` on `feat/strategic-neural-modulation`. The latter test was salvaged into main in commit [d494d27](https://github.com/adamlap/neural-state-architecture/commit/d494d276b30cbe29d7b6e631bbb123e19f79058e). Several stale branches also contain four root-level workflow files (`cce-live.yml`, `cce-structured-context.yml`, `experiment-benchmark.yml`, `residency-smoke.yml`); these are old duplicates of workflows now maintained under `.github/workflows/`, not missing runtime code. Spot checks across geometric substrate/dynamics, decision heads, temporal memory, persistent cognition, anticipatory evaluation, strategic feedback, sensory runtime, residency, substrate coordinator and Ollama server paths found files already present in main, byte-identical in key cases, or older than main. No unique branch-only source module was identified in the tree audit. The ahead counts largely reflect divergent commit history, not missing code. Do not merge or delete these stale branches wholesale.

## CI snapshot

- Main NSA tests: [run 50923051282](https://github.com/adamlap/neural-state-architecture/actions/runs/50923051282). The full `tests/` suite and the early lint/configuration/CCE/self-state checks had passed; the temporal-attention research sweep was still running.
- Main residency smoke: [run 50923051316](https://github.com/adamlap/neural-state-architecture/actions/runs/50923051316). Dependency installation was still running; residency smoke and end-to-end checks had not yet reported.
- Updated PR-head NSA tests: [run 50923342706](https://github.com/adamlap/neural-state-architecture/actions/runs/50923342706). Dependency installation was still running.
- Both main workflows on the previous implementation commit `9fa985d` completed successfully: [NSA tests 50919539030](https://github.com/adamlap/neural-state-architecture/actions/runs/50919539030) and [residency smoke 50919539374](https://github.com/adamlap/neural-state-architecture/actions/runs/50919539374).

A workflow being in progress is not a pass. Recheck these run conclusions before closing Phase 0.

## Evidence and architecture findings

1. The root `PLAN.md` and ADR register remain the governing architecture documents. Proposed ADRs are not implementation authority.
2. The accepted architecture explicitly requires one governed runtime, sensory integration as a runtime client, and opt-in experimental geometry until matched-baseline benefit is shown.
3. The held-out cognitive-allocation result recorded in `PLAN.md` remains the important reference: retrieval-only reached 73% versus 33% plain 3B, while full allocation reached 45%, random routing 44%, and full plus evidence check 27%. The whole allocation stack has not demonstrated benefit.
4. The newer seed-2 low-gain experiment is development evidence, not an independent held-out replication.
5. The known E-04 executor-under-lock issue remains open. The new asynchronous evidence evaluator adds another callback that can extend the lock hold. This reinforces the need to fix transition/execution separation before claiming responsive concurrent intake.
6. This refresh did not run a clean local checkout, package wheel/sdist build, isolated install, or re-run the retrieval/allocation reference experiment. Those remain Phase 0 tasks.

## Phase 0 disposition

- Repository/PR/branch/CI refresh: completed and recorded.
- Clean-environment test matrix: partially evidenced by GitHub CI; final run conclusions pending.
- Wheel/sdist and isolated install: not run.
- Runtime/state-owner/call-graph inventory: not yet completed.
- Capability-to-test/benchmark/evidence map: not yet completed.
- Reference experiment reproduction and artifact audit: not run.
- Baseline report: published.

Do not mark Phase 0 complete until the outstanding items above are reproduced and recorded.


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
