> **Historical.** The plan as it stood on 2026-12-15 before it was folded into the full architecture plan. Current plan: [PLAN.md](../../PLAN.md).

# NSA Plan

The single source of truth for direction and priorities. Earlier roadmaps are in
[`docs/history/`](PLAN_2026-10.md) and [`research/ROADMAP.md`](../../research/ROADMAP.md).

## Direction

**NSA is a governed substrate that actively manages a model's thinking.** It
decides when more information is needed, what to retrieve, when deeper reasoning
is worth its cost, which goals get attention, and whether those choices worked.
The model is a replaceable proposer; NSA owns state, authority and allocation.

This sharpens the [December audit](../../research/NSA_ARCHITECTURE_AUDIT_AND_RESET.md):
maintaining state is not enough, the state has to change what gets computed, and
a measured baseline has to show the change helps.

```text
observe -> allocate -> think -> check against evidence -> record outcome
   ^        depth, memory,                                     |
   |        goals, lookups                                     |
   +-----------------------------------------------------------+
```

## Principles

1. State must **control** something. State text shown to a model has not helped.
2. Do not trust numbers a model reports about itself. Measure instead.
3. Arithmetic belongs in code, not in a prompt.
4. A claim counts only against a matched baseline, on the same tasks and budget.
5. Intelligence is not authority: allocation may choose computation, never grant permission.
6. New mechanisms are opt-in until they beat the baseline.
7. No model server or vendor is required by the runtime.
8. Negative results stay in the repository.

## Where it stands

With every feature on, the incident task gave 17 of 32 against 14 of 32 for the
plain 3b runtime (16 of 32 and 17 of 32 with the evidence check on both). No
benefit of the whole is established.

All allocation features are in `UnifiedCognitiveRuntime`
([guide](../UNIFIED_COGNITIVE_RUNTIME.md)). Evidence is from small local models
(qwen2.5 0.5b and 3b), small generated task sets and mostly one run each
([details](../../experiments/cognitive_allocation/README.md)).

| Question | Mechanism | Evidence | State |
|---|---|---|---|
| Think deeper? | Two fast samples agree, else deep | 85-90% against 90% always-deep on single questions | Promising |
| Retrieve what? | Word match plus optional embeddings | 6/10 paraphrases found; decisive in the incident task | Useful when memory is large |
| Need information? | Seek through safe tools and the authorizer | 6/8 (3b), 2/8 (0.5b) | Depends on model |
| Which goal? | Merge, expire, rank in code | Models rank badly; goal text quality depends on prompt | Unproven end to end |
| Is the answer supported? | Domain-supplied evidence check | Wrong answers 21 to 0 over 64 runs; correct 31 to 33 | Works where support can be checked exactly |
| Did it work? | Decision ledger; distrust wrong agreement | Fired in live runs (13 of 98 choices); benefit not isolated | Barely steers |
| Run concurrently? | Intake continues while thinking | Unit tests only | No parallel model calls |

## Milestones

Each ends with a measurement. Do not start the next on an unmet exit criterion
without recording why.

### M1. An evaluation that can tell (next)

The task sets are too small and too easy to tune against.

- Held-out incident generator with several task shapes, frozen before changes.
- At least 100 scenarios per arm, several seeds, confidence intervals.
- Baselines: plain strong model; strong model with retrieval only; random routing
  at the same deep share; a standard reason-and-act loop.
- One feature removed at a time, to find which pieces interfere.

**Exit:** differences of 10 points can be distinguished from noise.

### M2. One allocator that learns

Depth, retrieval and seeking are separate rules with hand-set thresholds.

- Replace the ad hoc agreement counter with the existing
  `nsa.cognition.trust.TrustLedger`, which already withholds trust on a
  confidence bound and per answer class.
- Learn per kind of task, not one global rate.
- Count cost (calls, time) in the decision, not only error.

**Exit:** on held-out tasks, the learned policy beats the best fixed policy on the
accuracy-cost curve. If not, keep the fixed rules.

### M3. One cognitive path

The repository has several: `nsa.NSA`, `UnifiedCognitiveRuntime`, the continuous
CCE state and the sensory assistant, each with its own state.

- Decide which is the core (see D1).
- Give the others adapters onto it, following the
  [state ownership audit](../../research/NSA_STATE_OWNERSHIP_AUDIT.md).

**Exit:** one end-to-end task runs through one state-transition path.

### M4. Continuous operation

Only after M1-M3: allocation across many goals over long runs, consolidation when
idle, parallel model calls where hardware allows.

## Open decisions

- **D1. Which runtime is the core?** Recommended: `UnifiedCognitiveRuntime`, since
  allocation lives there, with `nsa.NSA` kept as the stable governance API until
  it can sit on top. Not yet decided.
- **D2. Model size.** A 7B model does not fit the current development machine.
  Claims beyond 3B need other hardware.

## Parked

Kept, not scheduled, unless a milestone needs them: neural residency, state
algebra and kernels, HSF, consciousness-inspired harnesses, self-modification,
multi-agent safety. See the [previous roadmap](PLAN_2026-10.md).

Maintenance and security fixes are always in scope, as is hardening the trust
boundary that existing safety results depend on.
