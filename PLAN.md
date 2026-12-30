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

## Current priority

**[decided, founder, 2026-12-28]** Consolidate into one runtime and one state
(state, geometry, holographic field and the rest), then enlarge the latent
cognitive state. Governance stays as built. Boundaries and order:
[consolidation target](docs/NSA_RUNTIME_CONSOLIDATION_TARGET.md). What each
part contributes, and what the evidence says so far:
[`docs/CONSOLIDATION.md`](docs/CONSOLIDATION.md). Nothing is removed until its
idea is in the core or has been tried and rejected.

**[decided, founder, 2026-12-28]** NSA should be better out of the box. That does not
mean everything on: tune each part and use it only where it helps. Current defaults,
evidence and next candidates: [`docs/DEFAULTS.md`](docs/DEFAULTS.md).

## Delivery plan: one usable runtime

The first release target is a local application that can resume a bounded
goal, use owner-approved evidence, execute only granted tools, and explain
the outcome. It must work without a model server and with an ordinary local
model. The public path is `GovernedCognitiveRuntime` over the existing unified
transition, not a new agent loop. A successful demo is not a production claim.

### Implementation sequence

Each row names its owner, dependencies and exit test. Independent rows can
proceed together. The original research tracks below remain the sources for
acceptance criteria. No row overrides a proposed ADR or an unmet dependency.

| ID and owner | Depends on | Work and exit test |
|---|---|---|
| D0 Integration | K1, K2, R1 | Preserve the public API and current results. Capture the baseline suite, package imports and the allowed and denied local examples. |
| D1 Storage | D0 | Version and atomically store a paired goal and cognitive snapshot. Round-trip progress, strategy, memory and forecasts in a fresh process. Reject unknown types, incompatible versions, wrong goals and revisions. Never serialize executable objects or credentials. |
| D2 Governance | D0 | Reopen a single-owner local workspace with original lineage and audit continuity. Require fresh operator policy, session and grants. Refuse unsupported sharing or stale state rather than silently restoring authority. Test interrupted writes and owner mismatch. |
| D3 Runtime integration | D1, D2 | Pair the checkpoint and monitor state in one generation. Resume in a second process, with the model replaceable. A failed save must not replay effects automatically. Do not promise exactly-once execution. |
| D4 Sensory integration | D0 | Accept the governed runtime in the existing integrated loop. Exercise ingest, idle, denial and a granted read. Keep sensor-triggered effects off pending S3. Test event order and responsive intake. |
| D5 Local application | D0, then D3 | Ship a dependency-free installed command and thin example. Demonstrate real read-only operations, refusal, explicit budget, audit output and restart. Keep application-owned verification separate from model text. |
| D6 Evaluation | D0 | Validate recorded paired comparisons. Report accuracy, wrong answers, abstentions, calls, time and sample counts. Separate development from held-out data. Reject mismatched cases. Never infer token or energy cost from calls. |
| D7 Cognitive control | D0 | Exercise bounded operation, stop, repeated evidence and outcome feedback. Test that control hints never become permission. Gate learned routing on C1 and retain retrieval as the reference. |
| D8 Integration and release | D3-D7 | Run a clean package install, offline and local-model examples, cross-process tests, full suite, lint delta and migration review. Document limits, recovery procedure and results. Keep legacy paths available until their replacement passes parity. |

### Local milestone status

D0-D3 and D5-D7 now have working implementations for the trusted local
profile. D4 supports governed intake and explicit operator tasks alongside
the legacy path. Sensors can't initiate tool calls on the governed path.

For D8, an isolated wheel installation with no ML packages ran `nsa-local`
offline. Separate processes saved a denied goal, resumed it with fresh
authority, and refused to replay the completed goal. The regression suite
also covers interrupted writes and recovery of memory, forecasts, progress,
and strategy. These checks don't establish rollback protection, concurrent
writer safety, exactly-once effects, or a benefit from adaptive routing.

### Remaining release gates

The local milestone is only the first deployment profile. Do not expand its
trust boundary by treating a local principal name as authentication.

1. **A0 and E2, assurance:** finish package coverage and concurrency review;
  profile monitor, audit and copying costs. Reproduce each claimed guarantee
  with its acceptance test and negative control. Record unsupported cases.
2. **K3, multi-owner state:** ADR-006, 007 and 009 are accepted; implement their
  disclosure, invariant-version and retention rules. Implement promotion,
  composition, joint veto, revocation and reconciliation. Require all ten
  spec tests, including recovery with withdrawn data, before enabling sharing
  across restarts. Keep single-owner recovery as the fallback.
3. **R1/R2, migration:** finish integrity propagation and source-to-destination
  policy checks. Migrate the legacy API, CCE state and server one client at a
  time. Compare replayed state and effects at each step. Version any breaking
  change, publish migration instructions and keep a rollback path.
4. **S1-S3, continuous operation:** settle external-source semantics (ADR-015),
  then migrate assistant ingest and memory. Verify grounded answers, backpressure,
  idle silence, stop and restart on replayed logs. Require K3 and S2 before
  enabling any sensor-driven actions, with explicit operator approval.
5. **E1/C1-C3, effectiveness:** freeze code, task manifest, metrics and budget
  before using unseen seeds. Compare plain, retrieval, ReAct, random, fixed
  and adaptive policies on identical tasks. Measure actual token usage, latency,
  memory and errors. Include shift and repeated-goal tests. Promote only a
  repeatable accuracy-cost gain; otherwise retain the simpler policy.
6. **P1/P2, publication:** verify primary sources, compare external systems on
  equivalent tasks and hardware, document the threat model and unresolved
  limits, then obtain independent review. No novelty or superiority claim
  follows from the local demo or a single development seed.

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

K1 and K2 are implemented. R1 connects the cognitive loop to the kernel through
`GovernedCognitiveRuntime`. The [code audit](docs/NSA_CODE_AUDIT.md) describes
the earlier baseline and its coverage limits.

| Finding | Consequence |
|---|---|
| The governed wrapper mediates reads, writes and tool execution | The standalone unified runtime is not a substitute for the kernel. It carries no integrity labels. |
| Owned domains and hash-chained audit records | All ten Spec tests are covered with a scripted adversary. |
| Governed goals can resume after restart | One atomic checkpoint pairs the goal, runtime, and monitor for a trusted local owner. Supply fresh policy and grants. Shared domains, geometry, and uncertain running goals can't resume. |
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
| Run concurrently? | Intake continues while thinking | Unit tests, including a tool that records evidence while running (E-04 fixed) | Intake yes; parallel cognition no |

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
  are accepted (ADR-002 to 005, 013). ADR-019 records the operator-managed identity root.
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
  with its check removed. The adversary is scripted. The governed runtime uses
  the kernel; the guide lists what it does not protect against.
- **K3. Memory and composition** [decided, done]. Compositions with a purpose,
  limit and lifetime; joint veto; promotion as the only way into memory;
  reconciliation to tombstones; invariants in code.
  **Exit met:** all ten Spec acceptance tests pass with a scripted adversary, and
  each fails against a monitor with its check removed
  ([results](docs/SPEC_ACCEPTANCE_RESULTS.md)).
  **Not done:** no live-model runs, nothing survives a restart, and no runtime
  uses compositions yet.

### Track R: runtime consolidation (absorbs the earlier M3, "one cognitive path")

- **R1. Cognitive runtime on the kernel** [decided, done except integrity
  labels]. `GovernedCognitiveRuntime`: memory and observations enter through the
  monitor, conclusions are recorded as inferred, tools are authorized and run
  there.
  **Exit met:** on E1's cases, retrieval only reproduces exactly (88 of 120) and
  everything on is within its interval (60 against 54); every authorisation is
  logged.
  Records carry provenance and an integrity label (R-01). A tool registered
  with `requires_trusted` is refused once untrusted data has entered the session.
  **Not done:** destination policy for what a tool may be sent. The integrated
  runtime still supports a legacy path without the kernel alongside its
  governed path.
- **R2. Fold the other runtimes in.** `nsa.NSA`, the CCE persistent state and the
  integrated runtime move onto domains; duplicate state paths are removed
  ([state ownership audit](research/NSA_STATE_OWNERSHIP_AUDIT.md)).
  **Exit:** one owner per datum; one end-to-end task runs through one
  state-transition path. Q-4 permits public API breaks with a version bump
  and migration note.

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
  **[measured]** A seeker threshold of zero with always-deep routing still did not
  beat retrieval alone (82 against 93 of 120, development seeds 2–4;
  [report](experiments/cognitive_allocation/README.md)).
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
  E-04 is fixed: intake continues while thinking and while a tool runs.
  [Persistent cognition](docs/PERSISTENT_COGNITION.md) currently runs one
  bounded goal. Progress feedback, strategy learning and anticipation are
  opt-in. Their combined effect on held-out task accuracy and cost is unproven.
- **C3. Cost.** Reduce the deep-copy cost in the step path (R-03) once measured.

### Track P: publication (Spec Phase 4)

- **P1. Literature review** of the eleven areas in Spec §13 from primary sources,
  before any novelty claim. The honest claim today is an integration with
  specific guarantees for LLM-agent memory and composition, not a new primitive.
- **P2. Specification, architecture paper, demonstration scenarios, independent
  review.** The reviewer profile is a founder decision.

## Efficient unified cognition [proposed sequence]

Keep one authoritative state and independent authorization. These are work
items, not release commitments. Measure each change against the simpler path.

1. **Recall parity (implemented).** Fresh text guided recall in 60/60 local
   ranking cases across governed and plain intake. This measures first rank,
   not answer quality. Check restart, retry and removal in regression tests.
2. **State copies (implemented for default recall and admission).** Share
   private unchanged fields. Test copy counts and detached public snapshots.
3. **Context (implemented for text models).** `render_context` shows memory,
   observations, goal and task, and can bound the complete prompt with the
   adapter's tokenizer. It did at least as well as hand-written prompts on 260
   held-out cases (171 against 161). Beliefs, needs and averages are not shown
   until measured. Per-field disclosure rules are open.
4. **Durability (partial).** Skip the redundant final running write at the
   cycle limit. Lineage is saved as ranges, so a checkpoint grows in step with
   its records (300 cycles: 4.25 to 0.69 MB) instead of with their square. Each
   save still rewrites the whole file, and lineage is still listed in full in
   memory. Require crash and replay parity before incremental storage.
5. **Measurement (partial).** Tests fail if checkpoint size grows faster than
   its records or a save rereads its own file. `scripts/benchmark_runtime.py` also covers
   long runs. Extend copy and write counts with repeatable
   median and p95 latency, resident memory, tokens and model calls by size.
6. **Allocation (partial).** Default strategy rewards use pre-step context.
   Compare cost-aware routing with fixed and random policies on held-out tasks.
   Letting a smaller model answer first was replayed on 88 practice questions: no
   fixed rule kept 3B's accuracy and clearly saved time, so no held-out run was spent.
7. **Reasoning (partial).** Observations that leave the recent window are kept
   word for word, repeats with a count, and shown when they match (62 of 88
   held-out questions about 300 events, against 40 before). Still open: events
   worded differently are not counted together. `ask_from_line` repeats the
   lines closest to the question and checks the answer against them (81 of 88
   against 67 for one call); its second call is not yet shown to be worth it.
   Test contradiction handling and evidence checks across tasks. Report wrong
   answers separately from abstentions.
8. **Prediction.** Compare calibrated forecasts and simulated action outcomes
   with simple baselines before using them in live decisions.
9. **Continuity.** Run bounded long-horizon restart and broadcast ablations.
   Behavioral effects cannot establish subjective experience.

## Practical integration gates [proposed]

Use the [governed local example](examples/quickstart.py) as the first
application path. It demonstrates one read-only action, not full migration.
The following checks extend the existing tracks without changing any ADR.

| Concern | Acceptance check |
|---|---|
| Unattended operation and misleading output (C2, S2) | Replay an event stream. Verify idle silence, operator stop, bounded calls, and no reported success without an observed result. Separate proposals, approvals and outcomes in the trace. |
| Memory consolidation and drift (K3, R2) | Resume after process restart with matching owner, policy, lineage and goal. Revoke a shared input and verify it cannot reappear through retrieval or summaries. Keep model weights fixed and rerun established tasks after promotion. |
| Combining trusted and external data (R1, S1, E2) | Set integrity at ingress. Demonstrate an allowed use of external evidence alongside a denied disclosure. Check both source permission and destination policy. Record false denials as well as unauthorized actions. |
| Goal feedback and incentives (C1, C2) | Repeated observations must not earn new evidence credit. Check that the model cannot grade itself, extend its budget or grant a tool. Require independent approval for consequential effects. |
| Prediction, efficiency and uncertainty (E1, C1) | Compare forecast-driven routing with retrieval alone on identical tasks. Measure accuracy, abstentions, incorrect answers, tokens, latency and peak memory. A forecast of runtime state is not a physical world model. |
| External comparisons (E2, P1) | Compare identical policies, data, models and hardware before claiming advantages over split-planner or information-flow designs. Report setup effort and what each design actually enforces. |

Describe continuity as retained state, not subjective experience. Do not use
simulated emotion, self-reported confidence or hidden reasoning as evidence
of correctness, safety or a reason to resist operator shutdown.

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
