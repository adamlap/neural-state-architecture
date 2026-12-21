# NSA Plan

The single source of truth for direction and priorities. The plan before the
architecture consolidation is kept in
[`docs/history/PLAN_2026-12_cognitive_allocation.md`](docs/history/PLAN_2026-12_cognitive_allocation.md);
earlier roadmaps are in [`docs/history/`](docs/history/PLAN_2026-10.md) and
[`research/ROADMAP.md`](research/ROADMAP.md).

**Status of this document:** proposed by the architecture agent on 2026-12-15 at
the founder's request; the founder's decisions are recorded in the
[ADR register](docs/adr/ADR-REGISTER.md). Foundational changes need the founder's
approval. Labels: **[decided]** founder statement, **[proposed]** awaiting
approval, **[measured]** backed by a recorded run.

## Direction

**NSA is one architecture for intelligent systems.** It governs how state,
identity, knowledge, memory and permissions are represented and composed
([Foundational Specification v1.0](docs/NSA_V1_ARCHITECTURE_ASSESSMENT.md)), and
it actively manages a model's thinking inside that governed state. **[decided]**

```text
Layer 3  Dynamic composition   state domains and identities assembled for a task
            └─ operating behaviour: observe → allocate → think → check against evidence → record outcome
Layer 2  Configurable policy   per identity, organisation, environment; changed only by governance
Layer 1  Universal invariants  enforced by a small reference monitor, outside any model
```

The earlier direction is kept whole and now sits inside Layer 3:

> NSA decides when more information is needed, what to retrieve, when deeper
> reasoning is worth its cost, which goals get attention, and whether those
> choices worked. The model is a replaceable proposer; NSA owns state, authority
> and allocation.

This sharpens the [December audit](research/NSA_ARCHITECTURE_AUDIT_AND_RESET.md):
maintaining state is not enough, the state has to change what gets computed, and
a measured baseline has to show the change helps. The new addition is that the
state has an **owner**, every access to it is **mediated**, and every decision is
**recorded**.

## Principles

Eight from the earlier plan, kept. Four added from the Specification.

1. State must **control** something. State text shown to a model has not helped.
2. Do not trust numbers a model reports about itself. Measure instead.
3. Arithmetic belongs in code, not in a prompt.
4. A claim counts only against a matched baseline, on the same tasks and budget.
5. Intelligence is not authority: allocation may choose computation, never grant
   permission. (This is Spec §7 stated for allocation.)
6. New mechanisms are opt-in until they beat the baseline.
7. No model server or vendor is required by the runtime.
8. Negative results stay in the repository.
9. **Every state domain has an owner.** Nothing is global because it exists in
   the same process.
10. **Governance is invariant; composition is dynamic.** Runtime operations, model
    output and agent decisions cannot change the invariants.
11. **Security claims need scripted adversaries and a broken-monitor control**,
    not a model that happens not to misbehave.
12. **Distinguish proven from theoretical** in every document (Spec §15.4).

## Where it stands

### Governance kernel

Parts exist and pass tests (1,413 tests pass in 57 s). They are not joined up.
Full detail in the [code audit](docs/NSA_CODE_AUDIT.md); coverage of that audit is
partial and stated there.

| Finding | Consequence |
|---|---|
| The cognitive runtime does not call the policy engine, capability gate or taint tracking (A-01) | Allocation is governed only by whatever authorizer a caller injects; default denies all actions |
| ~~Two capability systems~~ one authority now (A-02 fixed) | Standing grants are still unsigned lookups and cannot be attenuated (E-06) |
| No owner or principal on any state (A-04) | Spec Tests 1, 3 and 6 cannot be written yet |
| Authorisation decisions in the cognitive runtime leave no record without an allocator (E-01); audit logs are in-memory (E-02) | Spec Test 10 unmet |
| Safety kernel imports `torch` (A-05) | The trusted base is larger than it should be |
| Four runtimes with separate state (A-06) | Consolidation target |

### Cognitive allocation **[measured]**

Held-out evaluation, 120 cases per arm (E1,
[details](experiments/cognitive_allocation/README.md#held-out-evaluation-seeds-101-103)):

| Arm | Correct |
|---|---|
| plain 3b | 33% |
| **3b with retrieval only** | **73%** |
| everything on | 45% |
| random routing, same deep share | 44% |
| everything on, evidence check | 27% (wrong answers 47 to 1) |

**No benefit of the whole is established.** Retrieval is the one part shown to
help. The agreement allocator matched random routing, and the seeker appears to
cost accuracy. The rows below are the earlier small-sample results.

All allocation features are in `UnifiedCognitiveRuntime`
([guide](docs/UNIFIED_COGNITIVE_RUNTIME.md)). Evidence is from small local models
(qwen2.5 0.5b and 3b), small generated task sets and mostly one run each
([details](experiments/cognitive_allocation/README.md)).

| Question | Mechanism | Evidence | State |
|---|---|---|---|
| Think deeper? | Two fast samples agree, else deep | 85-90% against 90% always-deep on single questions | Promising |
| Retrieve what? | Word match plus optional embeddings | 6/10 paraphrases found; decisive in the incident task | Useful when memory is large |
| Need information? | Seek through safe tools and the authorizer | 6/8 (3b), 2/8 (0.5b) | Depends on model |
| Which goal? | Merge, expire, rank in code | Models rank badly; goal text quality depends on prompt | Unproven end to end |
| Is the answer supported? | Domain-supplied evidence check | Wrong answers 21 to 0 over 64 runs; correct 31 to 33 | Works where support can be checked exactly |
| Did it work? | Decision ledger; distrust wrong agreement | Fired in live runs (13 of 98 choices); benefit not isolated | Barely steers |
| Run concurrently? | Intake continues while thinking | Unit tests only; the audit finds the executor runs under the state lock (E-04) | Not as documented |

### Sensory intelligence

The sensory assistant is experimental sensory intelligence **[decided]**. It works
and is tested, but it owns a separate legacy runtime, a single 875-line class and
unlocked shared state (audit S-01 to S-03). It is to be rebuilt as a client of the
architecture runtime, not left as a parallel path.

## Architecture

```text
 Sensors / users / tools / other agents         ← External principals (ingress sets integrity)
              │
              ▼
 ┌────────────────────────── Reference monitor (small, no torch) ──────────────────────────┐
 │ Identity registry · Policy engine (versioned) · Capability authority (one, signed)       │
 │ State-domain manager · Composition manager · Provenance · Hash-chained audit log        │
 └───────────────┬─────────────────────────────────────────────────────────┬───────────────┘
                 │ mediated reads / writes / grants                          │
                 ▼                                                           ▼
   Owned state domains                                       Model integration interface
   (identity · knowledge · memory ·                          (propose only; replaceable;
    operational · composed · policy)                          inference infra behind it:
                 ▲                                            residency, kernels, backends)
                 │
   Operating runtime (Layer 3 behaviour, runs inside domains)
   sensory substrate → attention → cognitive loop with allocation:
   depth · retrieval · seeking · goals · evidence check · decision ledger
```

Mapping of every existing module to this picture:
[assessment §13](docs/NSA_V1_ARCHITECTURE_ASSESSMENT.md).

## Tracks and milestones

Four tracks. **Each milestone ends with a measurement.** Do not start a dependent
milestone on an unmet exit criterion without recording why.

Dependency: K (kernel) gates R and S. E (evidence) and C (cognition) proceed in
parallel because they use the existing runtime and need only non-regression
protection once R starts.

### Track A: audit

- **A0. Finish the audit** [proposed]. Run `coverage.py`; read the areas the
  [audit](docs/NSA_CODE_AUDIT.md) did not (`residency`, `verifier`, `cce`
  internals, `strategy`, `cognition`, `formal`, most of `sensory`, `proxy`,
  experiments, CI). Stress-test the assistant for races (S-03) and the executor
  lock (E-04).
  **Exit:** every package marked read, with findings logged; coverage report per package.

### Track K: governance kernel (Spec Phase 1 and 2)

- **K0. Founder decisions** [decided]. State domain granularity, collaborative
  identity, derived-data ownership, governance authority and adversary model
  are accepted (ADR-002 to 005, 013). The identity root of trust is still open.
- **K1. One kernel from the parts** [decided, done]. One capability authority,
  one meaning per governance type name, a hash-chained persistable audit log
  that the unified runtime writes before acting, a safety kernel that runs
  without torch, random default secrets, and fixes for E-03 and E-05.
  **Exit met:** one capability type, one decision type, one audit sink; all tests
  pass; the safety kernel imports without torch. Left for later: the cognitive
  runtime still does not call the policy engine (A-01, in R1), and standing
  grants cannot be attenuated (E-06, in K2).
- **K2. Domains, identity, monitor** [decided, done]. `nsa.governance`: identity
  registry with pluggable proofs, owned domains, one reference monitor
  ([guide](docs/GOVERNANCE_KERNEL.md)).
  **Exit met:** Spec Tests 1, 3, 7 and 10 pass, and each fails against a monitor
  with its check removed. The adversary is scripted; no runtime uses the kernel
  yet, and the guide lists what it does not protect against.
- **K3. Memory and composition** [proposed]. Owner-partitioned memory,
  promotion transition, composition lifecycle with reconciliation. Spec Tests 2,
  4, 5, 6, 8 and 9.
  **Exit:** all ten Spec acceptance tests reproducible, results recorded.

### Track R: runtime consolidation (absorbs the earlier M3, "one cognitive path")

- **R1. Cognitive runtime on the kernel** [decided, done except integrity
  labels]. `GovernedCognitiveRuntime`: memory and observations enter through the
  monitor, conclusions are recorded as inferred, tools are authorized and run
  there.
  **Exit met:** on E1's cases, retrieval only reproduces exactly (88 of 120) and
  everything on is within its interval (60 against 54); every authorisation is
  logged.
  **Not done:** beliefs and observations carry provenance but no integrity
  label (R-01), and the integrated runtime does not use the kernel.
- **R2. Fold the other runtimes in.** `nsa.NSA`, the CCE persistent state and the
  integrated runtime move onto domains; duplicate state paths are removed
  ([state ownership audit](research/NSA_STATE_OWNERSHIP_AUDIT.md)).
  **Exit:** one owner per datum; one end-to-end task runs through one
  state-transition path; the public API break plan is approved (ADR Q-4).

### Track S: sensory intelligence

- **S1. Sensory ingest on the substrate** [proposed]. Each source becomes an
  External principal (ADR-015). Signals carry integrity labels from the ingress
  path. The assistant's ingest goes through one thread-safe boundary.
- **S2. Rebuild the assistant as a client of the integrated runtime** [proposed].
  Split the god object (S-02) into episode compression, thought policy,
  watch/expectation books and recap; memory goes through owned domains; model
  calls go through the allocator and authorizer; no legacy `NSARuntime`. Replace
  regex output policing (S-04) with evidence-grounded checks where the claim can
  be checked, and with explicit "cannot tell" otherwise.
  **Exit:** the existing assistant tests pass on the new structure; a stress test
  shows no race (S-03); a held-out sensor-log task shows the rebuilt assistant is
  not worse than the current one on grounded answers.
- **S3. Sensor-driven action.** Only after S2 and K3: any action a sensor event
  can trigger goes through the monitor with integrity-aware checks (S-05).

### Track E: evidence (the earlier M1 and M2)

- **E1. An evaluation that can tell** (run once; exit not met: intervals are
  about 10-12 points either side). The task sets are
  too small and too easy to tune against.
  - Held-out incident generator with several task shapes, frozen before changes.
  - At least 100 scenarios per arm, several seeds, confidence intervals.
  - Baselines: plain strong model; strong model with retrieval only; random
    routing at the same deep share; a standard reason-and-act loop.
  - One feature removed at a time, to find which pieces interfere.
  **Exit:** differences of 10 points can be distinguished from noise.
- **E2. Security evidence.** The adversarial suite for Spec Phase 3: scripted
  adversaries per threat in the [threat model](docs/NSA_V1_ARCHITECTURE_ASSESSMENT.md),
  model-swap runs, performance measurements (monitor latency per decision, domain
  count scaling, audit write cost, and the deep-copy cost R-03).
  **Exit:** each security claim in the paper has a reproducible test.

### Track C: cognition (the earlier M2 and M4, retained)

- **C1. One allocator that learns.** First explain why everything on loses to
  retrieval alone; drop or fix parts that do not pay (seeker, agreement routing).
  Depth, retrieval and seeking are separate
  rules with hand-set thresholds.
  - Replace the ad hoc agreement counter with `nsa.cognition.trust.TrustLedger`,
    which already withholds trust on a confidence bound and per answer class.
  - Learn per kind of task, not one global rate.
  - Count cost (calls, time) in the decision, not only error.
  **Exit:** on E1's held-out tasks, the learned policy beats the best fixed policy
  on the accuracy-cost curve. If not, keep the fixed rules.
- **C2. Continuous operation.** After E1 and R1: allocation across many goals over
  long runs, consolidation when idle, parallel model calls where hardware allows.
  Includes fixing E-04 so intake really continues while thinking.
- **C3. Cost.** Reduce the deep-copy cost in the step path (R-03) once measured.

### Track P: publication (Spec Phase 4)

- **P1. Literature review** of the eleven areas in Spec §13 from primary sources,
  before any novelty claim. The honest claim today is an integration with
  specific guarantees for LLM-agent memory and composition, not a new primitive.
- **P2. Specification, architecture paper, demonstration scenarios, independent
  review.** The reviewer profile is a founder decision.

## Order

```text
A0 ─┐
K0 ─┴─▶ K1 ─▶ K2 ─▶ R1 ─▶ K3 ─▶ R2 ─▶ S3 ─▶ P
                │      │
E1 ─▶ C1        └─▶ S1 ─▶ S2
E1 ───────────────▶ E2 (after K2)
```

K1 and E1 are approved. Items still marked [proposed] wait for the founder's
review.

## Open decisions

**Resolved**

- **D1. Which runtime is the core?** **[decided]** None of the existing four. The
  core is the governance kernel and owned state domains (K1 to K2); the cognitive
  runtime becomes the primary operating behaviour inside it (R1).
- **Sensory assistant: core or application?** **[decided]** Experimental sensory
  intelligence that is to be built correctly and integrated into the architecture
  runtime (Track S).
- **PLAN.md fate.** **[decided]** Transformed into this document; the earlier
  direction is preserved in Direction and Tracks C and E.

- **Ownership and governance** (ADR-002 to 005, 008, 013). **[decided]** One
  domain per owner, category and scope; groups hold no authority of their own;
  derived data is jointly owned with a veto; the founder is sole governor;
  conflicting policies intersect; the adversary is a malicious model or
  participant, not a compromised host.
- **Public API.** **[decided]** `nsa.NSA` may break during migration, with a
  version bump and migration note.

**Open (founder)**

- Scope of governance for experimental subsystems (neural residency, holographic
  state field).
- **Model size.** A 7B model does not fit the current development machine
  (8.9 GB WSL limit). Claims beyond 3B need other hardware.

## Subsystems that are not parked

The earlier plan parked these. They now have a place.

| Subsystem | Place in the architecture |
|---|---|
| Neural residency, kernels, backends, KV cache | Inference infrastructure behind the model integration interface; out of the Spec's scope; maintained, not extended |
| Holographic state field, state algebra | Candidate memory and attention mechanisms inside Layer 3; opt-in until they beat a baseline (principle 6) |
| Geometric Cognitive Substrate (GCS) | Opt-in metric retrieval, observation trajectories and task-aware neural-region relevance over caller-supplied embeddings; derived records remain owner-mediated, while residency policy retains placement authority ([design](docs/GEOMETRIC_COGNITIVE_SUBSTRATE.md)) |
| Multi-agent safety | Becomes composition (K3), no longer a separate protocol |
| Consciousness-inspired harnesses, self-modification | Remain parked; self-modification of governance is excluded by invariant I9 |

Maintenance and security fixes are always in scope, as is hardening the trust
boundary that existing safety results depend on.
