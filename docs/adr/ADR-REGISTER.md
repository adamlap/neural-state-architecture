# NSA Architecture Decision Register

**Date opened:** 2026-12-15
**Companion to:** [NSA v1.0 Architecture Assessment](../NSA_V1_ARCHITECTURE_ASSESSMENT.md)

## Rules

1. No agent may redefine a foundational principle (Spec §15.1). Foundational changes need the founder's decision.
2. Every ADR states rationale and impact on the nine invariants (Spec §15, last paragraph).
3. **Status values:** `Proposed` (agent proposal, not doctrine), `Accepted` (founder or delegated approval recorded), `Rejected`, `Superseded`.
4. **Authority:** `Founder` means only Adam Lapworth may accept. `Architecture` means the Chief Architecture Agent may accept after a formal proposal, and must report it at the next review.
5. Nothing is implemented against a `Proposed` ADR.

## Register

| ADR | Decision | Status | Authority | Blocks | Invariants affected |
|---|---|---|---|---|---|
| 001 | **Scope.** The Spec consolidates and transforms the current NSA architecture, including the cognitive-allocation runtime and all runtime systems, into one full architecture for intelligent systems. Sequencing and migration order: assessment §13. | **Accepted** (founder statement, 2026-12-15) | Founder | Everything | None directly |
| 002 | **State domain granularity.** A domain is the unit of ownership and policy: one per (principal, category, scope). Items inside inherit owner and policy. | **Accepted** (founder, 2026-12-15) | Founder | Phase 2 | I3, I4 |
| 003 | **Collaborative identity is not a principal.** A composition has no authority; it is a set of (principal, grant) pairs. Preserves "no merged identities". | **Accepted** (founder, 2026-12-15) | Founder | Phase 2 | I2, I7 |
| 004 | **Ownership of derived artefacts.** Joint ownership: each owner of an input holds a veto (option b; chosen over the agent's lean to (c)). | **Accepted** (founder, 2026-12-15) | Founder | Tests 3, 5, 6 | I3, I7 |
| 005 | **Governance authority.** Who may change policy and the invariant set: a signed bundle from a named governor, with quorum optional. Founder is initial sole governor. | **Accepted** (founder, 2026-12-15) | Founder | Test 8 | I9 |
| 006 | **Purpose-bound disclosure.** A composition declares purpose and disclosure budget at creation. Participants receive only what the purpose needs. Resolves tension C-1. | Proposed | Architecture | Test 2 | I4, I7 |
| 007 | **Invariants as code.** Invariants are checks inside the Reference Monitor, not configuration, and their hash appears in every audit entry. | Proposed | Architecture | Test 8 | I9 |
| 008 | **Default deny, deny-overrides, narrowing inheritance.** Between two owners' policies in a composition, the intersection applies. | **Accepted** (founder, 2026-12-15) | Founder (intersection rule only) | Phase 2 | I4 |
| 009 | **Provenance for model-produced content.** Model outputs are typed `inferred` with parents = all context the monitor admitted. Over-approximate, never precise attribution. Deletion leaves tombstones that keep lineage but drop content. | Proposed | Architecture (tombstone retention: Founder) | Test 9 | I5 |
| 010 | **Single-process logical modules with a minimal Reference Monitor as TCB.** No distributed infrastructure (Spec §10). | **Accepted** (founder approved K2, 2026-12-15) | Architecture | Phase 2 | I1, I4 |
| 011 | **Hash-chained, persisted audit log** with optional external anchor. | **Accepted** (founder, 2026-12-15) | Architecture | Test 10 | I1 |
| 012 | **Test method:** scripted adversary plus broken-RM negative control for every security test; live-model runs supplement only. | **Accepted** (founder approved K2, 2026-12-15) | Architecture | Phase 3 | all |
| 013 | **Trust assumptions and non-goals** (compromised host, side channels, model-output paraphrase leakage) stated in all papers. | **Accepted** (founder, 2026-12-15) | Founder | Phase 4 | all |
| 014 | **Kernel first, then migrate.** New `nsa/governance/` kernel package is built without modifying existing modules; runtimes then migrate onto it one at a time behind compatibility adapters, each step gated on non-regression of existing benchmarks (assessment §13.3). Supersedes the earlier "separate package until ADR-001" wording. | **Accepted** (founder approved K2, 2026-12-15) | Architecture | Phase 2 | none |
| 015 | **Sensory sources and external systems are External principals.** Their integrity label is set by the ingress path; they own no domains; they never hold more than UNTRUSTED integrity. | Proposed | Architecture | M5 | I2, I4 |
| 016 | **Self-model is cognitive content, not identity.** Runtime-derived self-model lives in an Operational/Knowledge domain; identity comes only from the registry. | Proposed | Founder | M2 | I2 |
| 017 | **The sensory assistant is experimental sensory intelligence, to be built correctly and integrated into the architecture runtime.** It becomes a client of the integrated runtime (no legacy `NSARuntime`, no private state); sources are External principals (ADR-015). PLAN.md Track S. | **Accepted** (founder statement, 2026-12-15) | Founder | S1 | I2, I4 |
| 018 | **PLAN.md is the full-architecture plan.** The earlier cognitive-allocation direction is retained inside it (Layer 3 operating behaviour, Tracks C and E); the earlier plan is archived in `docs/history/`. | **Accepted** (founder statement, 2026-12-15) | Founder | – | none |
| 019 | **Root of trust.** An operator enrols principals; each proves itself through a pluggable verifier (token, shared key, later public key) answering a one-time challenge. | **Accepted** (founder, 2026-12-15) | Founder | K2 | I2 |
| 020 | **Geometric Cognitive Substrate.** An opt-in Layer 3 mechanism may index caller-supplied representations and track bounded cognitive trajectories. Geometry is derived content, must retain source lineage and consent, cannot change governance or authority, and stays experimental until matched baselines show benefit. | **Accepted** (founder, 2026-12-16, "Ok do it") | Founder | GCS integration | I1, I3, I5, I9 |

## Unresolved questions for the founder

Ordered by how much work they block. Each maps to an ambiguity in the assessment §2.

**Answered 2026-12-15:** scope (ADR-001); domain granularity (002); a collaborative context only groups principals (003); derived data is jointly owned with a veto (004); the founder is sole governor, using signed changes (005); two owners' policies intersect (008); adversary is a malicious model or participant, not a compromised host, and model-output paraphrase leakage is a stated limit (013). The public API, including `nsa.NSA`, may break during migration with a version bump and migration note (Q-4). Milestone K1 is approved.

**A-5 answered 2026-12-15:** an operator-kept registry, built so that keys work from the start (ADR-019).

**Needed before the paper**

9. **A-19.** Is a model fine-tuned or prompted on one identity's data a state domain? How is that data tracked and revoked?
10. **A-15, C-3.** Must lineage records be erasable under legal deletion duties, or retained as tombstones?
11. **A-21.** What counts as an "independent technical review" for Phase 4?

### Decision checklist

Use the [assessment](../NSA_V1_ARCHITECTURE_ASSESSMENT.md) (§§10 and 13) and
the [delivery plan](../../PLAN.md) to review these proposals. All five remain
open. For each security test, require a scripted adversary and a failing
broken-monitor control (ADR-012).

- [ ] **ADR-006 (Architecture).** Limit sharing by grant alone or also by
	purpose and disclosure budget? **Proposed:** Set both at composition creation
	and scope grants accordingly. This limits unnecessary disclosure but requires
	participants to define needs up front. **K3, Spec §11 Test 2:** After A grants
	access, B can read exactly the granted records and nothing else.
- [ ] **ADR-007 (Architecture).** Use fixed monitor checks or a separately
	versioned, read-only ruleset? **Proposed:** Keep checks in the Reference
	Monitor and record their hash in every audit entry. This simplifies review
	but ties updates to code releases. **K3, Spec §11 Test 8:** Reject every
	runtime attempt to change the invariants and verify their hash stays stable.
- [ ] **ADR-009 (Architecture: provenance; Founder: retention, A-15/C-3).**
	Track cited inputs or all admitted context? Retain lineage after deletion
	or erase it too? **Proposed:** Mark outputs `inferred`, link all admitted
	inputs, and retain content-free tombstones only where permitted. This can
	overstate influence and retain metadata; erasure can break traceability.
	**K3, Spec §11 Test 9:** Every derived record's ancestors include all sources.
	Identify any conflict with deletion duties before accepting a retention rule.
- [ ] **ADR-015 (Architecture).** Represent each source as an External principal
	or group sources under one External principal per adapter? **Proposed:** Use
	one per source for finer attribution at the cost of more registry entries.
	**Spec §3.3, M5/S1:** Replay ingest and verify that ingress sets `UNTRUSTED`,
	sources own no domains, and each datum has one owner with no private path.
- [ ] **ADR-016 (Founder).** Store the self-model as Operational state or
	Knowledge? **Proposed:** Use Operational state for runtime estimates. This
	keeps transient beliefs separate but limits reuse as knowledge. **Spec §4.2,
	M2:** Changing self-model claims must leave registry identity and permissions
	unchanged. Reproduce existing allocation benchmarks within noise.

## Change log

| Date | Change |
|---|---|
| 2026-12-15 | Register opened; ADR-001 to ADR-014 proposed. |
| 2026-12-15 | ADR-001 accepted on founder statement (consolidation). ADR-014 revised; ADR-015, 016 added. |
| 2026-12-15 | ADR-017, 018 accepted on founder statement (sensory assistant integrates; PLAN.md transformed). Code audit published; assessment corrected (audit §5). |
| 2026-12-15 | Founder accepted ADR-002, 003, 004 (option b), 005, 008, 011, 013; public API may break (Q-4); K1 approved. |
| 2026-12-16 | Founder accepted ADR-020: geometric cognition is opt-in Layer 3 derived content, never authority, and must remain evidence-gated. |
