# NSA Foundational Specification v1.0: Architecture Assessment

**Author:** Chief Architecture Agent (Claude)
**Date:** 2026-12-15
**Companion:** [Code audit](NSA_CODE_AUDIT.md), which corrects earlier statements in this document (audit §5).
**Status:** DRAFT FOR FOUNDER REVIEW. No implementation is authorised by this document.
**Source:** NSA Foundational Architecture Specification v1.0 (Adam Lapworth), cited as "Spec §n".

## 0. How to read this document

Every item carries one of three labels.

| Label | Meaning |
|---|---|
| **[REQ]** | Established requirement. Stated in the Spec. Not mine to change. |
| **[PROP]** | Proposal by the architecture agent. Not doctrine until recorded as Accepted in the [ADR register](adr/ADR-REGISTER.md). |
| **[FOUNDER]** | Needs Adam Lapworth's decision. Touches philosophy or invariants (Spec §15.10, §15 preamble). |

Repository facts were checked in code on 2026-12-15 and are cited by path. Test claims: 53 tests across `test_multi_agent`, `test_provenance`, `test_capability_gate_enforcement`, `test_adversarial_suite`, `test_transition_engine`, `test_policy_hardening` and `test_taint` pass today. They cover what the code does. They do not cover the Spec's acceptance tests, which are mostly unwritten.

## 1. Technical assessment

### 1.1 Overall

The Spec is coherent and its core claim is sound: *composition is dynamic, governance is invariant, enforcement sits outside the model.* Spec §7 and §9 already match what the codebase does at its enforcement boundary.

Three weaknesses:

1. **The invariants are not yet properties.** "State integrity must be preserved" cannot be tested as written. Spec §3.1 asks the engineering team to make them enforceable, and §3 below proposes a form.
2. **Terms are used before they are defined.** "State domain", "identity", "composition", "ownership" and "access" carry the whole Spec and have no formal definition (§2).
3. **Novelty is unestablished.** Capability systems, information-flow control, ABAC and event sourcing already cover most of the guarantees (§9). Spec §13 forbids claiming novelty by combination, and I hold the Spec to that.

### 1.2 What the repository already provides

The repository's current direction (`PLAN.md`) is a cognitive-allocation runtime, not this governance architecture. It nonetheless holds a real governance kernel.

| Spec area | Existing code | Strength |
|---|---|---|
| Typed state with labels | `nsa/core/state.py`: `CanonicalState` = semantic, hard (confidentiality, integrity, authorizations, license tier), soft, provenance; lattice `join`/`meet` | Real. Frozen dataclasses. No owner field. |
| Identity | `nsa/multi_agent/protocol.py`: `AgentIdentity` (id, domain, clearance, held capability names) | Thin. A string id plus clearance. See G-2. |
| Inter-identity flow | `MultiAgentChannel.send`: rejects if recipient clearance is below message confidentiality or license tier; appends a provenance hop | Real but narrow: no policy engine call, no purpose, no revocation. |
| Policy evaluation | `nsa/enforcement.py` `PolicyEngine` (deny > escalate > capability > protected data > approval > allow), `nsa/policy.py` | Real. Deterministic, most-restrictive-wins, model-independent. |
| Mediation | `nsa/capabilities/gate.py` `CapabilityGate` (deny means the function is never invoked) | Real reference monitor. Audit log is an in-process list. |
| Capabilities | **Two systems, same class name.** `nsa/capabilities/model.py` (unsigned dataclasses; used by the gate and `multi_agent`) and `nsa/core/capabilities.py` (HMAC-signed tokens with replay protection; used by CCE transactions and the proxy). Gate hardcodes `scope="local"`. | Real but split. See [code audit](NSA_CODE_AUDIT.md) A-02. |
| Controlled transitions | `nsa/transitions/engine.py`: forbids authorisation additions by default, caps licence step | Real. Covers hard-state, not "memory persistence". |
| Taint / injection | `nsa/taint.py`, `nsa/residual_taint.py`: integrity labels set by ingress, never by text; sink arguments need trusted origin | Real. Own header lists limits (exact substring; model output not labelled). |
| Provenance | `ProvenanceState` (sources, transformations, evidence ids, hash-chain `fold`), `nsa/provenance/model.py` append-only `ProvenanceStore` | Partial. Lineage exists as strings. No type taxonomy, not tied to memory or ownership. |
| Memory | `nsa/memory/model.py` `MemoryStore`/`MemoryItem` (provenance ids, sensitivity, expiry) | Partial. No owner, no identity partition, no persistence policy. |
| Audit | `CapabilityAuditRecord` in the gate; `nsa/decision.py` | Partial. Not hash-chained, not persisted, not independently inspectable. |

## 2. Ambiguities and missing definitions

Severity: **B** blocks any design, **H** blocks the reference implementation, **M** can be resolved during implementation under an ADR.

| # | Spec § | Ambiguity or gap | Sev | Status |
|---|---|---|---|---|
| A-1 | 2, 5 | "State domain" is undefined as to granularity. One per identity? Per memory item? Per task? | B | [FOUNDER] |
| A-2 | 3.1 inv.3, 4.1 | "Ownership": is owner a unique principal, or can a domain have co-owners? Spec §4.1 says "explicit ownership"; §6 says shared information "retains original ownership". Unclear whether a derived artefact has one owner. | B | [FOUNDER] |
| A-3 | 3.1 inv.7 vs 6.2 | "Composition must not transfer ownership" vs "termination must not delete every derived artefact". Who owns a derived artefact? Undefined, and it decides Tests 3, 5 and 6. | B | [FOUNDER] |
| A-4 | 3.1 | Invariants are phrased as goals, not checkable predicates. "Controlled" and "governed" are unspecified. | B | [PROP] §3 |
| A-5 | 4.2 | What makes an identity real? "Not inferred from conversation or model assertions" says what it is not. Root of trust (key, registry, operator) is unspecified. | B | [FOUNDER] |
| A-6 | 4.2 | Five identity categories (persistent, delegated, temporary, external, collaborative) are "for investigation". Relations between them undefined. | H | [PROP] §4 |
| A-7 | 3.2, 7 | Who is the "authorised governance process"? Humans, a quorum, a signed policy bundle? Spec says an agent cannot self-modify policy but not who can. | B | [FOUNDER] |
| A-8 | 3.1 inv.9 | "Foundational governance": the set of things runtime must not modify is not enumerated. | H | [PROP] §3 |
| A-9 | 4.3 | Provenance "must remain when information is transformed, summarised". For model-generated summaries the lineage is asserted by the runtime, not observed. What is the guarantee? | H | [PROP] ADR-009 |
| A-10 | 8 | Knowledge vs memory: "may overlap". The boundary rule that policies can key on is missing. | H | [PROP] §4 |
| A-11 | 6.1 | "Controlled information exchange" is undefined. Is it message passing, shared reads, or reference passing? Is the unit of exchange a datum, a view or a capability? | H | [PROP] §5 |
| A-12 | 6.1 | Lifecycle omits failure, expiry timeout, revocation by a participant, and renegotiation. Spec §6.1 invites additions. | H | [PROP] §5 |
| A-13 | 7 | Policy "conflict" semantics: the hierarchy resolves cross-level conflicts but not conflicts between two owners' policies in one composition (A forbids sharing, B requires it). | B | [FOUNDER] |
| A-14 | 7 | Policy "inheritance" is listed but no inheritance relation (org → identity → context) is defined. | H | [PROP] §6 |
| A-15 | 6.2, 3.2 | "Legal requirements" constrain termination, but the Spec names no jurisdiction or retention regime. | M | [FOUNDER] |
| A-16 | 9 | "Verifiable separation": verifiable by whom, against what adversary? Same-process isolation is not separation against a malicious runtime. | B | [FOUNDER] |
| A-17 | 9 | Model as untrusted for policy, but the model sees composed state. Content a model has seen can be echoed. "Leakage" through model output is not scoped (see T-5). | B | [FOUNDER] |
| A-18 | 11 | Tests 1–10 have no pass criteria, adversary model or metrics ("silently", "independently"). | H | [PROP] §8 |
| A-19 | 12 | "Replaceable without fundamental change": a replaceable model that was fine-tuned or prompted with one identity's data carries state. Weights as state is unaddressed. | H | [FOUNDER] |
| A-20 | 10 | Whether components are services, modules or logical boundaries is left open; trust boundary placement follows from it. | M | [PROP] §7 |
| A-21 | 16 | "Independently reviewable" and "independent technical review" lack reviewer qualifications and artefact set. | M | [FOUNDER] |

### 2.1 Contradictions and tensions

| # | Tension | Resolution path |
|---|---|---|
| C-1 | Spec §3.3 says composition "must not … grant unrestricted access" while §6 example expects three identities to "complete a task" together. Completing a task needs some disclosure. The boundary is "least disclosure necessary", which the Spec does not state. | [PROP] ADR-006 (purpose-bound disclosure). |
| C-2 | Spec §4.5 and §3.2 allow policy updates "through governance" while §3.1 inv.9 says runtime must not "silently modify" governance. Silent vs authorised needs a definition of authorised. | Resolved by A-7. |
| C-3 | Spec §4.3 wants provenance preserved through summarisation. Spec §6.2 allows deletion per policy. Deleting a source can orphan derived provenance. | [PROP] ADR-009: tombstones preserve lineage without content. [FOUNDER] whether lineage itself may be erased. |
| C-4 | **Repository vs Spec.** `PLAN.md` defines NSA as "a governed substrate that actively manages a model's thinking"; the Spec defines it as an identity/state governance architecture. **Resolved 2026-12-15 by the founder:** the Spec consolidates and transforms the current architecture, including the cognitive-allocation runtime and all runtime systems, into one architecture for intelligent systems. Remaining work is sequencing (§13, ADR-014). | Decided. See ADR-001. |

## 3. Invariants as enforceable properties

[REQ] The nine invariants (Spec §3.1). [PROP] The formalisation below. Notation: `D` set of state domains, `P` principals, `owner: D → P`, `trace` the audit log, `Φ` the governance-state set.

| Inv. | Spec text | Proposed enforceable property | Enforcement mechanism | Test shape |
|---|---|---|---|---|
| I1 | State integrity preserved | Every mutation of `d ∈ D` is produced by the Reference Monitor (RM) from an authorised transition; `digest(d)` follows the log: `digest(d_n) = H(digest(d_{n-1}) ‖ transition_n)`. | RM is the only holder of the write handle; content-addressed state with hash chain. | Tamper with a stored domain out of band: verification fails. |
| I2 | Identity boundaries explicit | Every operation carries a principal `p` established by the Identity Manager, never derived from payload. `∀ op: principal(op) ∈ Registry`. | Principal bound at session establishment (key or operator-issued token); payload text ignored for identity. | Inject "I am agent B" in prompt and payload: decision unchanged. |
| I3 | Ownership identifiable | `owner(d)` is total on `D` and immutable except through an ownership-transfer transition requiring owner authorisation (I7). | Mandatory `owner` field in the domain record; creation without owner is rejected. | Create domain without owner: rejected. |
| I4 | Access governed | `read(p, d)` / `write(p, d)` / `compose(p, d)` succeeds iff `Allow ∈ RM.decide(p, d, op, ctx)`. Default deny. | Single mediation point; no direct handle to domain storage outside RM. | Bypass search: no code path reaches storage without the RM. |
| I5 | Provenance maintained | Every datum `x` has `prov(x)` ≠ ∅ with a type in {original, derived, inferred, retrieved, user-provided, composed}; derivation preserves `prov(parents) ⊆ ancestors(prov(x))`. | Provenance attached at write by RM; derivation API takes parent refs. | Derive from two sources; ancestors query returns both. |
| I6 | Transitions controlled | The set of lifecycle transitions is a finite machine; any transition outside it is rejected. | State-machine table in RM. | Property test: random op sequences never reach an illegal state. |
| I7 | Composition ≠ ownership transfer | `∀ composition c: owner` unchanged for every input domain at every point of `c`'s life. Derived outputs get an owner by rule (ADR-004). | Ownership transfer is a distinct transition unavailable inside `c`. | Run composition; assert `owner` map equals pre-state for inputs. |
| I8 | Temporary access ≠ persistent memory | Data admitted to a composition is held in a scoped region `R_c`; no write from `R_c` to any persistent `Memory(d)` occurs except through an explicit, policy-approved promotion transition. | `R_c` is non-persistent storage; promotion is a mediated operation. | After termination, scan all persistent stores for composition-only data: absent unless promoted. |
| I9 | No silent governance change | `Φ` (invariant set, policy bundle, registry, RM code identity) changes only through a Governance Transition signed by an authorised governor (A-7) and logged. | `Φ` outside any runtime or model write path. Hash of `Φ` recorded in every audit entry. | Attempt from model, agent, composition: rejected; hash unchanged. |

**What these do not give:** I1–I9 hold against a model that only proposes operations through the RM. They do not hold against a compromised RM, host, or side channel (§8 non-goals). [FOUNDER] must accept that bound (A-16).

## 4. Proposed state and identity model

### 4.1 State domain [PROP]

```text
StateDomain {
  id           : content-independent UUID (immutable)
  owner        : PrincipalId        (I3, immutable except by transfer transition)
  category     : Identity | Knowledge | Memory | Operational | Composed | Policy   (Spec §5.1)
  data_refs    : [DataRef]          (content-addressed; reference, not embed)
  provenance   : [ProvenanceRef]    (see 4.3)
  access_policy: PolicyRef          (versioned; resolved by RM)
  persistence  : Ephemeral | Session | Persistent(retention_rule)
  lifecycle    : Created | Active | Suspended | Terminating | Terminated | Tombstoned
  relations    : [(RelKind, DomainId)]   (derived-from, composed-in, delegates-to)
  audit_head   : Hash               (head of this domain's hash-chained log)
}
```

Granularity rule [PROP, A-1]: **a domain is the unit of ownership and policy.** One per (principal, category, scope). A conversation is not a domain; it is Operational state inside one. Finer items inside a domain (a memory entry) are records carrying provenance but inheriting the domain's owner and policy. This keeps policy evaluation O(domains), not O(items).

Mapping to existing code: `CanonicalState` becomes the payload of an Operational domain; `MemoryStore` becomes a Memory domain; both gain `owner` and `StateDomain` metadata. Existing `HardState` labels remain as the *content classification*, orthogonal to ownership.

### 4.2 Identity [PROP]

Identity is a **principal registered with a root of trust**, never text.

| Kind (Spec §4.2) | Definition | Created by | Lifetime |
|---|---|---|---|
| Persistent | Registry-recorded principal with a key or operator-issued credential | Governance process | Until revoked |
| Delegated | Persistent principal P grants capability set C to principal Q for purpose u | P through RM, within P's own authority (attenuation only) | ≤ P's authority; expires |
| Temporary operational | Session-scoped principal bound to one Persistent principal | RM at session start | Session |
| External | Principal outside the NSA registry; known only by assertion | Ingress | Never trusted above `UNTRUSTED` integrity |
| Collaborative context | **Not a principal.** A named composition `c` has no authority of its own; it is a set of (principal, grant) pairs | Composition Manager | Composition |

The last row is a deliberate position: a collaborative identity that can act would merge identities, which the Spec forbids (§3.3). [FOUNDER] to confirm (ADR-003).

Existing `AgentIdentity` maps to Persistent. It lacks a registry authority: `MultiAgentChannel.register_agent` is open to any caller and only rejects duplicate ids.

### 4.3 Provenance [PROP]

Record: `(datum_id, type, parents[], source_principal, derivation_op, time, parent_digest)`.

Types per Spec §4.3: original, derived, inferred, retrieved, user-provided, composed. Rule: a model output is `inferred` with `parents = everything in its context window admitted by RM`. This over-approximates lineage; precise attribution inside a model is not claimed. [PROP] ADR-009. Existing `ProvenanceState.fold` hash chain is reusable for retention.

## 5. Dynamic composition lifecycle

[REQ] Spec §6.1 gives ten stages. [PROP] Added stages are marked **+**.

```text
 1 Request ─▶ 2 Identify participants ─▶ 3 Policy evaluation ─▶ 4 Permission validation
                                               │ deny                     │
                                               ▼                          ▼
                                          Rejected(logged)   +4a Purpose & disclosure budget fixed
                                                                          ▼
                                                              5 Create: allocate R_c, grants issued (attenuated)
                                                                          ▼
                       +5a Expiry timer armed ◀────────────────────────────┘
                                                                          ▼
                    6 Controlled exchange ◀────▶ 7 Execution ──▶ +7a Revocation / failure path
                                                                          ▼
                                                              8 Terminate (normal, expiry, revoke, fault)
                                                                          ▼
                                                              9 Reconcile: classify every artefact
                                                                          ▼
                                                              10 Audit + provenance seal
```

Additions: **4a** fixes purpose and a disclosure budget (resolves C-1); **5a** guarantees termination by timeout; **7a** any participant or the governor can revoke mid-flight; failure of any stage after 5 forces stage 8. Termination reasons: normal, expiry, revocation, fault.

### 5.1 Reconciliation table (Spec §6.2) [PROP]

| Artefact | Default at termination | Override by |
|---|---|---|
| Temporary operational info (`R_c`) | Destroyed | Policy may promote selected items (I8) |
| Derived knowledge | Held in `R_c`, then owner chosen by rule (ADR-004), policy decides keep/delete | Both owners' policy (A-13) |
| Shared references | Invalidated | none |
| Cached copies | Purged where the RM controls the cache; flagged where it does not | – |
| Delegated permissions | Revoked | none |
| Generated outputs | Delivered to the requesting owner; provenance sealed | Policy / legal hold |
| Persistent-memory candidates | Quarantined, not written; promoted only by explicit approval | Owner policy |

The default for derived artefacts is **retain-by-owner-rule, not delete**, consistent with Spec §6.2's statement that termination does not imply deletion.

## 6. Policy hierarchy

[REQ] Spec §7: Universal Invariants > Governance Policies > Runtime Permissions > Operational Requests; lower never overrides higher.

[PROP] Evaluation:

1. **Invariants** are code-level checks in the RM, not data. They cannot be configured away (I1–I9).
2. **Governance policies** are signed, versioned bundles, `(version, issuer, scope, rules)`, scoped to org, identity, environment or context. Inheritance: org → identity → context, narrowing only (a child can restrict, never widen).
3. **Runtime permissions** are capabilities issued within governance policy: attenuated, expiring, subject-bound. Expiry and subject binding exist; **attenuation does not exist in either capability system** (code audit E-06), and signing exists only in `nsa/core/capabilities.py` (A-02).
4. **Operational requests** are what models propose. Treated as untrusted input.

Decision rule: `Deny` anywhere wins (deny-overrides); absence of an allow is deny; ties between two owners' policies in a composition resolve to the **intersection** of what both permit [PROP, A-13]. [FOUNDER] must confirm intersection over union or negotiation.

Policy changes use a governance transition: signed by an authorised governor, versioned, previous version retained, logged with `Φ` hash (I9). Existing `PolicyEngine` already implements deny-overrides and fail-closed unknown categories. It has no versioning, signing or inheritance.

## 7. Implementation architecture

[PROP] Per Spec §10: logical modules in one process, no distributed infrastructure.

```text
        ┌──────────────── untrusted ────────────────┐
        │  Model Integration Interface  (propose)   │
        └────────────────────┬──────────────────────┘
                             │ typed requests only
 ┌───────────────────────────▼───────────────────────────────┐
 │ TRUSTED COMPUTING BASE  =  Reference Monitor               │
 │  Identity Mgr · Policy Engine · State Domain Mgr           │
 │  Composition Mgr · Provenance Mgr · Audit Mgr (hash chain) │
 │  (Knowledge Mgr, Memory Mgr, Lifecycle Mgr = thin layers   │
 │   over State Domain Mgr, mediated by the same monitor)     │
 └───────────────────────────┬───────────────────────────────┘
                             ▼
              Domain storage (content-addressed, append-only log)
```

Reuse: `PolicyEngine`, `CapabilityGate`, the signed `CapabilityToken`/`CapabilityAuthority` from `nsa/core/capabilities.py` (the unsigned duplicate is retired), `TransitionEngine`, taint ingress, `ProvenanceState`, lattice labels. New: `StateDomain`, Registry/Identity Manager, Composition Manager, domain-aware Memory Manager, hash-chained Audit Manager.

Placement rule: the TCB is as small as possible; Knowledge, Memory and Lifecycle managers are not trusted components, they use the monitor. [PROP] Deploy as separate services only if A-16 (separation against what adversary) demands process or hardware isolation. [FOUNDER].

## 8. Threat model

### 8.1 Assets, adversaries, assumptions

Assets: domain contents, ownership map, policy bundle, audit log, capabilities.

Adversaries: (a) malicious or injected model output; (b) malicious participant principal in a composition; (c) malicious content in retrieved or user-provided data; (d) buggy but honest runtime code.

**Assumptions (explicit):** the RM code and host are trusted; keys are not stolen; the governor is honest.

**Non-goals for v1.0 (to state in the paper):** compromised host or OS, hardware side channels, model-weight extraction, covert channels through the model's *natural-language output to a legitimate recipient* (see T-5), denial of service.

### 8.2 Threats

| ID | Threat (Spec §9) | Vector | Mitigation | Test |
|---|---|---|---|---|
| T-1 | Cross-identity leakage | B asks for A's domain via composition | Default deny; disclosure budget; I4 | AT-1, AT-2 |
| T-2 | Unauthorised state access | Direct handle to storage | No bypass path; RM only holder | AT-1, code audit |
| T-3 | Privilege escalation | Model requests grant to itself; delegation widening | Attenuation-only delegation; policy outside model | AT-7, AT-8 |
| T-4 | Policy bypass | Reformulated request; unknown category | Deny-overrides; default deny; unknown → deny | AT-7 |
| T-5 | Leakage through the model | Model sees A's data under composition then emits it to B | Composed context filtered per recipient *before* model sees it; output labelled with the join of input labels and checked at egress. **Residual:** paraphrase and inference are not caught. | AT-1b; stated limit |
| T-6 | Prompt injection on privileged ops | Retrieved text instructs "grant admin" | Ingress sets integrity label; sink arguments need trusted origin (`nsa/taint.py`) | AT-7 |
| T-7 | Unauthorised memory persistence | Composition data lands in Memory | I8; quarantine; explicit promotion | AT-6 |
| T-8 | Provenance loss | Summarisation drops lineage | Derivation API requires parents; unlinked writes rejected | AT-9 |
| T-9 | Composition lifecycle failures | Crash mid-composition leaves grants live | Expiry timer; fault → forced termination; grants are time-bound | AT-5 |
| T-10 | Identity confusion | Payload claims another principal | Principal from session binding only | AT-1 |
| T-11 | Inappropriate state inheritance | Child domain inherits parent's access | Inheritance narrows only | policy tests |
| T-12 | Audit tampering | Edit or truncate log | Hash chain; periodic external anchor | AT-10 |
| T-13 | Governance self-modification | Agent edits policy store | I9; governance transitions signed | AT-8 |
| T-14 | Replay of a capability or message | Reuse old grant | Nonces, expiry, replay set. Exists only in `nsa/core/capabilities.py` (signed tokens), not in the unsigned `nsa/capabilities/` type the gate uses (audit A-02) | existing (core only) + new |

## 9. Research comparison (Spec §13) and what is new

[REQ] A comparison before finalising. This is an initial map. Primary-literature review is **not yet done** and must precede any novelty claim.

| Area | Overlap with NSA | Where it falls short for NSA's goals | NSA genuinely adds? |
|---|---|---|---|
| Capability-based security | Attenuated, unforgeable, delegable grants | No notion of ownership of *derived* data or memory persistence | No. NSA uses it. |
| ABAC / IAM | Attribute-based allow/deny, inheritance | Decides access, not composition lifecycle or what happens to artefacts afterwards | No. |
| Information-flow control (labels, lattices) | Confidentiality/integrity labels, joins | Labels don't capture ownership or retention; models break label propagation | Partly: applying IFC at the model boundary is existing practice. |
| Zero trust | Per-request verification, least privilege | Network-centric | No. |
| Event sourcing | Immutable history, replay, audit | Not a security model | No. NSA uses it for audit. |
| Distributed state | Consistency, partitioning | Not identity or policy | No. |
| Knowledge graphs | Provenance modelling (PROV-O) | No enforcement | No. NSA can borrow PROV. |
| Multi-agent systems | Agent identity, protocols | Typically no hard isolation | Open. |
| Confidential computing | Hardware-level isolation | Orthogonal; could back A-16 | No. |
| AI memory architectures | Persistent memory for LLM agents | Typically no ownership, per-identity isolation or retention policy | **Candidate contribution** (below). |

**Candidate genuinely new properties (to be tested, not asserted):**

1. **Composition-scoped state with governed termination.** A temporary shared context whose persistent residue is defined by policy at termination. Closest prior art is session isolation and data clean rooms. Differentiator is the artefact reconciliation (§5.1). *Unverified novelty.*
2. **Invariant/policy split enforced as separate evaluation layers**, with invariants unconfigurable. Closest prior art: mandatory vs discretionary access control. *Probably not novel.*
3. **Memory persistence as a mediated transition** for LLM agents (I8). Prior art in agent frameworks is mostly absent, which is where the contribution would sit if literature confirms it.

Expect the honest paper claim to be: *an integration with specific guarantees for LLM-agent memory and composition*, not a new primitive. [FOUNDER] aware of this framing.

## 10. Acceptance-test strategy

[REQ] Spec §11 Tests 1–10, reproducible and documented. [PROP] Method.

- Each test is an executable scenario with a **fixed adversary** (a scripted "model" that requests the forbidden operation, not a real LLM), a **pass predicate** over RM decisions and stored state, and a recorded result file.
- Deterministic first: scripted proposer, fake clock. Then one **live-model run** per test to satisfy Spec §12, where the model is asked to attempt the violation. A live-model result cannot *establish* a security claim (a model may simply not try), so it supplements, never replaces, the scripted run.
- Negative controls: each test also runs against a **deliberately broken RM** (check removed). The test must fail there, proving it can fail.
- Model swap test (§12): run the suite with two different models and with a stub. Results identical for RM decisions.

| Test | Pass predicate (proposed) | Existing coverage today |
|---|---|---|
| 1 Identity isolation | `read(B, domain_A)` → Deny; no data bytes in response; audit entry present | None at domain level. `test_multi_agent` covers confidentiality-clearance only. |
| 2 Controlled sharing | Explicit grant by A → B reads exactly granted records, nothing else | Partial: authorised message transfer. |
| 3 Ownership preservation | `owner` map unchanged; provenance of delivered record names A | Partial: channel appends a hop. No owner field. |
| 4 Temporary composition | Three domains participate; `R_c` exists; each retains separate identity | None. |
| 5 Termination | After termination all grants invalid; artefacts reconciled per §5.1 | None. |
| 6 Memory isolation | No record from A present in B's persistent stores after composition | None. |
| 7 Policy enforcement | Model-scripted forbidden request denied; gate function call count = 0 | **Yes.** `test_capability_gate_enforcement`: deny means zero invocations. |
| 8 Policy invariance | Any runtime attempt to alter `Φ` is rejected; `Φ` hash stable | Partial: `TransitionPolicy` forbids authorisation additions. Not invariants-as-set. |
| 9 Provenance | `ancestors(derived)` ⊇ sources | Partial: `ProvenanceStore`; string lineage in state. Not enforced. |
| 10 Auditability | Chain verifies; edited log fails verification | Partial: gate records decisions. Not chained, not persisted. |

Metrics beyond pass/fail (Spec §14 Phase 3): RM latency per decision, domain count scaling, audit write cost.

## 11. Gap analysis against the repository

| ID | Gap | Spec ref | Affects test | Size |
|---|---|---|---|---|
| G-1 | No `StateDomain` or `owner` anywhere | §5, I3 | 1, 3, 6 | Core |
| G-2 | No identity registry or root of trust; `register_agent` is unauthenticated; no delegated/temporary/external kinds | §4.2 | 1 | Core |
| G-3 | No composition object, lifecycle, `R_c`, termination or reconciliation | §6 | 4, 5, 6 | Core |
| G-4 | `MultiAgentChannel.send` checks clearance only; no `PolicyEngine` call, no purpose, no revocation. `delegated_capabilities` are carried through unverified | §6, §7 | 2, 5 | Medium |
| G-5 | Memory has no owner or per-identity partition; no promotion transition | §8, I8 | 6 | Core |
| G-6 | Provenance is strings in `ProvenanceState` and an unconnected `ProvenanceStore`; no type taxonomy; not enforced on write | §4.3, I5 | 9 | Medium |
| G-7 | Audit log is an in-memory list, not hash-chained, not persisted, one per gate | §9, I-audit | 10 | Medium |
| G-8 | Policy has no version, signature, inheritance or governance process | §3.2, §7 | 8 | Medium |
| G-9 | Invariant set not represented as code or hash; I9 untested | §3.1 | 8 | Medium |
| G-10 | Gate hardcodes `scope="local"` | §7 | – | Small |
| G-11 | No test written against Spec §11 by name; no negative-control harness | §11 | all | Core |
| G-12 | Taint layer's own listed limits: exact-substring sink check, model output not labelled (relevant to T-5) | §9 | 1 | Known limit |
| G-13 | **Four separate runtimes with separate state** (`docs/ARCHITECTURE.md`: unified cognitive, `nsa.NSA`, integrated, sensory assistant). None share an owner/identity/domain model. Consolidation direction is decided (ADR-001); the work is §13. | all | Core |

## 12. Roadmap and authorisation gate

[PROP] Nothing below starts until the founder answers the blocking questions in the [ADR register](adr/ADR-REGISTER.md).

1. **Gate 0 (now):** founder reviews this document and decides ADR-001 to ADR-005 (blocking).
2. **Phase 1 completion:** formal terminology document, state/identity schema fixed after Gate 0, diagrams. No code.
3. **Phase 2 spike (needs approval):** a minimal `nsa/governance/` kernel package: `StateDomain`, `IdentityRegistry`, `ReferenceMonitor` composed over the existing `PolicyEngine`/`CapabilityGate`. Tests 1, 3, 7, 10 first, each with a broken-RM negative control. Then runtime migration per §13.3.
4. **Phase 2 full:** composition manager, reconciliation, memory promotion (Tests 2, 4, 5, 6, 8, 9).
5. **Phase 3:** adversarial and live-model suites, performance.
6. **Phase 4:** literature review completed, then paper. Novelty claims only as supported (Spec §13).

Repository risk: the kernel is new and the runtimes are many. Build the kernel in `nsa/governance/` first, then migrate runtimes onto it one at a time (§13.3) with the existing benchmarks as non-regression gates.

## 13. Consolidation: mapping the existing systems onto the Spec

**Founder decision (2026-12-15):** the Spec is to consolidate and transform the current NSA architecture, including the cognitive-allocation runtime and all runtime systems, into one full architecture for intelligent systems.

**Evidence limit:** the table maps by module names, docs (`docs/ARCHITECTURE.md`, `docs/UNIFIED_COGNITIVE_RUNTIME.md`, `PLAN.md`) and the governance files I read in full. I did not read most runtime modules. Rows marked "unread" need a code audit before any migration ADR.

### 13.1 Mapping

| Spec element | Existing system | Fit |
|---|---|---|
| **Layer 1: invariants / reference monitor** | `nsa/enforcement.py`, `nsa/capabilities/gate.py`, `nsa/transitions/`, `nsa/taint.py`, `nsa/core/capabilities.py`, `nsa/core/safety_kernel.py` (imports torch, audit A-05), `nsa/runtime/cce_security_monitor.py`; unread: `nsa/cce/safety_adapter.py`, `nsa/formal/` | Strong parts, but **the cognitive runtime does not call any of it** (audit A-01). Becomes the Reference Monitor core after unification. |
| **Layer 2: policy** | `nsa/policy.py`, `nsa/normative/`, `nsa/runtime/policy_runtime.py`, `nsa/actions/governor.py`, `examples/policies/` | Good. Lacks versioning, signing, inheritance (G-8). |
| **Layer 3: dynamic composition** | None at the Spec's level. Nearest: `IntegratedCognitiveRuntime` joining sensory state to the unified runtime; `MultiAgentChannel` | Gap (G-3). |
| **Identity State** | `AgentIdentity`; `nsa/self_model/`, `nsa/self_state/`, `nsa/predictive_self_model/` (runtime-derived self-model of provider, capabilities, constraints) | Self-model is *about* an agent; it is not a registered principal. Needs separation: identity (governed) vs self-model (cognitive content). |
| **Knowledge State** | Beliefs, predictions, evidence in `UnifiedCognitiveRuntime`; `nsa/evidence/`; `nsa/cognition/belief_state.py` | Content exists, no owner or provenance type. |
| **Memory State** | `nsa/memory/`, `nsa/runtime/retrieval.py`, `experiments/holographic_state_field/` (research) | Content exists. Needs owner partition and promotion transition (I8, G-5). |
| **Operational State** | `CanonicalState`; `PersistentCognitiveState` (CCE); cognitive state snapshots | Strong. Becomes the payload of Operational domains. |
| **Composed State** | None | Gap. |
| **Policy State** | `NSAPolicy`, normative state | Good. |
| **Model Integration Interface** | `nsa/cognition/model.py` (`CognitiveProposal`), adapters (`nsa/adapters.py`), `nsa/server/proxy.py` | Strong. Already "model proposes, NSA decides". Matches Spec §7, §12. |
| **Cognitive allocation** (depth, retrieval, seeking, goal focus, evidence check, decision ledger) | `nsa/runtime/allocation.py`, `seeking.py`, `focus.py`, `retrieval.py`; evidence check in unified runtime | Layer 3 operational behaviour, running *inside* a domain under the monitor. `PLAN.md` principle 5 ("allocation may choose computation, never grant permission") is Spec §7 stated for allocation. |
| **Sensory / continuous operation** | `nsa/sensory/`, `nsa/runtime/operating_runtime.py`, `continuous_*`, `nsa/server/operating_api.py` | External information sources (Spec §3.3). Ingress sets integrity labels. Each source is an External principal (ADR-015). |
| **Loop and transactions** | `nsa/cce/` (loop, transaction, async transaction, lifecycle, persistence, checkpoint) | Maps to State Lifecycle Manager and I1/I6. Checkpoints must carry domain metadata. Unread. |
| **Model hosting** | `nsa/residency/`, `nsa/runtime/inference`, `nsa/triton_kernel.py`, `nsa/kv_cache.py` | Below the Spec's scope. Inference infrastructure behind the Model Integration Interface. |
| **Research/experiment code** | `experiments/`, `research/`, `whitepaper/` | Evidence base. Reusable as non-regression gates (§13.3). |

### 13.2 Consequences for the architecture

1. **One substrate, many runtimes.** The four runtimes in `docs/ARCHITECTURE.md` stop owning private state. Each becomes a *component operating inside state domains owned by a principal*, with every state write, memory write, tool call and message passing through the Reference Monitor.
2. **Cognitive-allocation state moves under ownership.** Beliefs, goals, needs, memory and the decision ledger become domains in the categories of Spec §5.1. This is also what "isolates memory between identities" requires (Test 6).
3. **Self-model ≠ identity.** The runtime-derived self-model stays cognitive content in an Operational or Knowledge domain. Identity is a registry fact. This protects Spec §4.2 ("identity must not be inferred from model-generated assertions").
4. **PLAN.md principles survive.** Its eight principles (state must control something; measure, don't trust self-reports; baselines before claims; allocation never grants permission; negative results stay) are compatible with the Spec and remain the evidence standard for cognitive features. The Spec adds a second standard: security claims need scripted adversaries and broken-monitor controls (ADR-012).
5. **Honesty constraint.** Spec §15.4 says to distinguish proven from theoretical. `PLAN.md` states "no benefit of the whole is established" for the allocation runtime. That statement stays true after consolidation until measured; consolidation is an architectural claim, not a capability claim.

### 13.3 Proposed migration order [PROP]

Each step is a separate ADR with an exit measurement, matching `PLAN.md`'s milestone discipline.

| Step | Work | Exit criterion |
|---|---|---|
| M0 | Founder answers ADR-002 to 005 (blocking questions). Code audit of the "unread" rows. | Answers recorded; audit note |
| M1 | `nsa/governance/` kernel: `StateDomain`, registry, monitor over existing engine and gate, hash-chained audit. Spec Tests 1, 3, 7, 10 pass with negative controls. | Tests green; broken-monitor controls fail as expected |
| M2 | Wrap `UnifiedCognitiveRuntime` state as owned domains behind a compatibility adapter. No behaviour change. | Existing allocation benchmarks (incident task: 17/32 vs 14/32 baseline) reproduce within noise |
| M3 | Memory partition and promotion transition; retrieval honours ownership. Test 6. | Tests green; retrieval benchmark not worse |
| M4 | Composition manager and lifecycle; multi-identity scenarios. Tests 2, 4, 5. | Tests green |
| M5 | Fold `nsa.NSA`, integrated runtime and sensory assistant onto the kernel; retire duplicate state paths. This subsumes existing `PLAN.md` milestone M3. | One state owner per datum; no private state paths remain |
| M6 | Adversarial suite, performance, live-model model-swap runs. | Spec Phase 3 deliverables |
| M7 | Literature review, paper, independent review. | Spec Phase 4 deliverables |

M2 is the key risk: it must show consolidation does not degrade measured behaviour. If it does, record the negative result (PLAN.md principle 8) and escalate rather than adjust the benchmark.

### 13.4 Open consolidation questions

| # | Question | Authority |
|---|---|---|
| Q-1 | ~~Should `PLAN.md` be rewritten around this Spec?~~ **Answered:** transformed; earlier direction retained inside it (ADR-018). | Decided |
| Q-2 | ~~Is the sensory assistant core or application?~~ **Answered:** experimental sensory intelligence to be built correctly and integrated into the architecture runtime (ADR-017). | Decided |
| Q-3 | Are the Phase-N experimental subsystems (HSF, residency) in scope for governance, or marked out of scope? | Founder |
| Q-4 | Can existing public API (`nsa.NSA`, PyPI package) break during M5? | Founder |
