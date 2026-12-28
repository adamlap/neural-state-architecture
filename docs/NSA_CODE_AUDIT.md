# NSA Code Audit against the Foundational Specification

**Date:** 2026-12-15
**Auditor:** Chief Architecture Agent (Claude), working directly in the repository
**Ref:** `main` at `f837f92` plus uncommitted docs
**Companion:** [Architecture Assessment](NSA_V1_ARCHITECTURE_ASSESSMENT.md), [ADR register](adr/ADR-REGISTER.md), [PLAN.md](../PLAN.md)

## 1. Scope and honesty about coverage

The request was a full audit. This pass is **not complete coverage**. The table says what was done, so nobody reads "audited" as more than it is.

| Depth | Areas |
|---|---|
| **Read in full** | `nsa/runtime/unified_runtime.py`, `integrated_runtime.py`, `nsa/multi_agent/protocol.py`, `nsa/provenance/model.py`, `nsa/memory/model.py`, `nsa/enforcement.py`, `nsa/capabilities/{gate,model}.py`, `nsa/transitions/engine.py`, `nsa/core/state.py` (state, provenance fold), `nsa/core/capabilities.py` (signing and replay section) |
| **Read in part** | `nsa/server/assistant.py` (structure, ingest, ask, threading), `nsa/server/operating_api.py` (auth, routes, limits), `nsa/server/proxy.py` (auth, host, body limit), `nsa/core/safety_kernel.py` (header), `nsa/runtime/cce_security_monitor.py`, `nsa/runtime/governed_harness.py`, `nsa/taint.py` (docstring), `nsa/sensory/bus.py`, `nsa/runtime/state_contracts.py` |
| **Machine-checked** | Whole `nsa/` tree: duplicate class names, `torch` imports in governance modules, swallowed exceptions, dangerous calls (`eval`, `exec`, `shell=True`, `pickle`, `torch.load`), secrets, modules never imported by a test |
| **Run** | Full test suite: **1413 passed, 21 warnings, 57 s** (`.venv`, 285 test files). Warnings not individually reviewed. |
| **Not read** | `nsa/residency/` (4,253 lines, model hosting), `nsa/verifier/` (1,293), `nsa/cce/` transaction/loop internals, `nsa/strategy/`, `nsa/cognition/` beyond interfaces, `nsa/formal/`, most of `nsa/sensory/`, `nsa/server/proxy.py` body, triton kernels, `experiments/` (about 100 scripts), `whitepaper/`, `scripts/`, CI workflows |

Next audit passes are scheduled in PLAN.md milestone A0.

**Severity:** **S1** breaks a Spec invariant or a security claim. **S2** weakens enforcement or auditability. **S3** design debt or correctness risk. **S4** note.
**Basis:** *read* = I saw the code. *grep* = pattern search only. *inferred* = reasoning, needs a test to confirm.

## 2. What is in good shape

Credit where tested and read.

1. **Model-as-proposer holds in the unified runtime.** The model's proposal is deep-copied before use (`unified_runtime.py:662-670`). Tool risk, reversibility and required capability come from the trusted registry, not model metadata (`:449-462`). The default authorizer denies everything (`:45-50`). Memory cannot be self-verified (`:649-659`). Evidence-failed answers are not committed (`:364-375`). *read*
2. **Policy engine is deny-overrides and fails closed** on unknown categories (`enforcement.py`). Text is Unicode-normalised before matching. *read*
3. **Capability gate never invokes a denied function**, counts denials, and audits every attempt (`capabilities/gate.py`). *read*, plus 53 passing tests.
4. **HMAC-signed capability tokens with replay protection, reservation, and a warning when the public demo secret is used** (`core/capabilities.py`). `ephemeral()` and `from_environment()` exist. *read*
5. **Servers fail safe by default in the operating API:** bearer token compared with `hmac.compare_digest`, minimum 24-character token, refusal to bind beyond loopback without a token, Pydantic length limits on every input (`operating_api.py:27-87, 169-176, 586`). *read*
6. **Sensory text is labelled untrusted at ingress** in the assistant: `untrusted_sources=("sensor","thought")` (`assistant.py:117`), and labels are stripped of non-printables and truncated (`sanitize_label`). *read*
7. **No dangerous-call patterns** (`eval`/`exec` of data, `shell=True`, `pickle.load`, `torch.load`, `yaml.load`) anywhere in `nsa/`. Only `model.eval()` calls. *grep*
8. **Strong provenance primitive:** `ProvenanceState.fold` keeps a tamper-evident hash chain while bounding growth (`core/state.py:107-124`). *read*
9. **Negative results are kept** in `PLAN.md` and `research/`. This is the evidence culture the Spec §15.4 asks for.

## 3. Findings

### 3.1 Architecture-level (consolidation blockers)

| ID | Sev | Finding | Evidence | Basis |
|---|---|---|---|---|
| **A-01** | S1 | *Partly fixed: `GovernedCognitiveRuntime` uses the kernel; the integrated runtime does not.* **The cognitive runtime does not use the governance kernel.** `UnifiedCognitiveRuntime` and `IntegratedCognitiveRuntime` import nothing from `enforcement`, `capabilities.gate`, `taint`, `transitions`, `normative`, `memory`, `provenance` or `multi_agent`. Authorisation is whatever `ActionAuthorizer` the caller injects; the default denies all. There is no production authorizer in the tree that wires `PolicyEngine` + `CapabilityGate` + taint into this runtime. The kernel is used by `governed_harness.py`, `policy_runtime.py`, `server/proxy.py` and `runtime/engine.py` (the `nsa.NSA` path). | grep of imports in `runtime/`, `server/`, `cognition/`, `sensory/`, `cce/`, `actions/`; `unified_runtime.py:1-31` | read, grep |
| **A-02** | S1 | *Fixed: one `CapabilityAuthority` in `core/capabilities.py`.* **Two incompatible capability systems with the same class name.** `nsa/capabilities/model.py` (`Capability`, `CapabilityAuthority`): plain frozen dataclasses, unsigned, no replay protection, no attenuation. `nsa/core/capabilities.py` (`CapabilityToken`, `CapabilityAuthority`): HMAC-signed, nonce, replay set, reservation, constraints. The CCE transaction path and `proxy.py` use the second. `CapabilityGate`, `multi_agent`, `actions/governor.py`, `governed_harness.py` and `runtime/engine.py` use the first. A capability from one cannot be validated by the other. | `capabilities/model.py:33`, `core/capabilities.py:76`; import grep | read, grep |
| **A-03** | S2 | *Partly fixed: the same-named types were different concepts and are renamed (`LineageRecord`, `ThoughtDecision`, `EscalationTicket`). The many state classes remain (K2, R).* **Duplicate types for the same concept.** Two `ProvenanceRecord` (`provenance/model.py`, `core/omega.py`). Two `Capability` and two `Decision`. Provenance additionally exists as strings in `ProvenanceState`. At least 17 distinct "state" classes with no shared base or owner: `CanonicalState`, `UnifiedCognitiveState`, `CognitiveRuntimeState`, `PersistentCognitiveState`, `CognitiveStateSnapshot`, `HeterogeneousState`, `SubstrateState`, `NormativeState`, `cognition.substrate.CognitiveState`, `BeliefState`, `SelfState`, `IdentityState`, … | duplicate-class scan; state-class scan | grep |
| **A-04** | S2 | **No owner or identity on any state.** `CognitiveRuntimeState` is single-tenant: beliefs, goals, memory, observations and the decision ledger carry no principal. `MemoryItem` has `provenance_ids` and `sensitivity` but no owner. Spec invariants I3, I2 and Tests 1, 6 have no hook to attach to. | `unified_runtime.py:106-141`, `memory/model.py:11-23` | read |
| **A-05** | S2 | *Fixed for `safety_kernel.py`, `omega.py` and the epistemic types; `core/typed_*` still use torch and the kernel does not import them.* **The security-critical modules import `torch`.** `core/safety_kernel.py`, `core/omega.py`, `core/typed_*`, `epistemic.py` pull in PyTorch. The "Immutable Safety Kernel" therefore has a multi-hundred-MB dependency inside its trusted computing base. `enforcement`, `capabilities`, `transitions`, `taint`, `multi_agent` do not, which is the correct shape. Spec §9 asks for deterministic, independently verifiable enforcement and a small TCB. | `safety_kernel.py:8-11` | grep |
| **A-06** | S3 | **Four runtimes with separate state** (`nsa.NSA`/`NSARuntime`, `UnifiedCognitiveRuntime`, `IntegratedCognitiveRuntime`+CCE `PersistentCognitiveState`, sensory assistant). Already recorded in `docs/ARCHITECTURE.md` and the earlier ownership audit; confirmed in code. The assistant builds its own `NSARuntime` (`assistant.py:117`) and not the unified runtime. | `assistant.py:117`; `docs/ARCHITECTURE.md` | read |

### 3.2 Enforcement and audit

| ID | Sev | Finding | Evidence | Basis |
|---|---|---|---|---|
| **E-01** | S2 | *Fixed: every authorization in the unified runtime is logged.* **Authorisation decisions in the unified runtime are not audited.** `authorizer.authorize()` returns a bare `bool`: no reason, no policy id, no record. A `DecisionRecord` is created only when an `allocator` is configured (`if depth is not None`). Without one, a denied or executed action leaves only `CognitiveRuntimeStep` fields in a returned object, with no log. Spec Test 10 and §9 need an inspectable record of every policy decision. | `unified_runtime.py:466-478, 499-530` | read |
| **E-02** | S2 | *Fixed for the unified runtime, gate and monitor (violations): `core/audit.py`. Persistence is opt-in.* **Audit stores are in-memory, per-instance lists** (`CapabilityGate._audit_log`, `ContinuousHardAuthorityMonitor._audit_trail`). Not hash-chained, not persisted, not shared, lost on restart. Gate `record_id` is a hash of a timestamp and fields, not a chain link. | `gate.py` `_record_audit`; `cce_security_monitor.py:46-49` | read |
| **E-03** | S2 | *Fixed in `3e54c44`.* **With an empty tool registry, model-supplied action metadata reaches the authorizer unchanged.** The registry override of risk/reversibility/capability runs only when `tools.get(...)` finds the tool; with no registry (`self.tools.all()` empty) the model's own `risk`, `reversible` and `required_capabilities` pass through. A custom authorizer that trusts `action.risk` can be fooled. The default deny-all authorizer is unaffected. | `unified_runtime.py:449-466` | read |
| **E-04** | S2 | *Fixed: the unified runtime plans and authorizes under the lock, runs the tool without it, then applies the cycle to the latest state.* **Executor runs while the state lock is held.** The `async with self._lock` that begins at `:359` spans `executor.execute()` at `:469`. An executor that calls back into `add_observation`, `add_memory` or `record_prediction_outcome` (all take the same non-reentrant `asyncio.Lock`) deadlocks; a slow tool blocks all evidence intake, contradicting the class docstring's claim that intake continues. | `unified_runtime.py:256, 359, 469` | read; deadlock *inferred*, needs a test |
| **E-05** | S2 | *Fixed in `3e54c44`.* **Capability gate hardcodes `scope="local"`** and uses `action="execute"`, so scoped capabilities cannot be expressed through the gate. `Capability` has `scope` but the gate cannot use it. | `gate.py` `authority.allows(..., scope="local")` | read |
| **E-06** | S3 | **`CapabilityAuthority.issue` (unsigned system) has no attenuation or delegation.** The Spec's delegated identity needs attenuation-only delegation; neither authority class implements it. The assessment's earlier wording that attenuation is "already modelled" was wrong (corrected). | `capabilities/model.py` | read |
| **E-07** | S3 | **`MultiAgentChannel`:** `register_agent` is unauthenticated; `delegated_capabilities` ride on envelopes and are **not validated** in `send`; checks are clearance only; the message log is unbounded; no revocation. | `protocol.py:59-110` | read |
| **E-08** | S3 | **Taint tracking's own stated limits stand:** exact-substring sink check; model output carries no label, so laundering through model text is uncovered. | `taint.py` docstring | read |
| **E-09** | S3 | **Two swallowed exceptions in persistence paths**, plus about eight `except…: continue` patterns. A corrupted checkpoint or log line is skipped silently. | `cce/persistence.py:16`, `core/state_codec.py:27` | grep |
| **E-10** | S3 | **`proxy.py` binds `0.0.0.0` by default** and only logs a warning if no token is set, unlike the operating API which refuses. Request bodies are limited (1 MiB). A single shared bearer token means no per-principal identity. | `proxy.py:1065, 1101, 56-61` | grep, read |
| **E-11** | S4 | *Fixed: the default secret is random.* **Public demo secret still exists** (`DEMO_SECRET`) as a fallback with a `RuntimeWarning`. Tests cover that library defaults avoid it. Remove the fallback in the kernel rewrite. | `core/capabilities.py:84-91` | read |
| **E-12** | S1 | *Fixed.* **`CapabilityGate` ran actions the policy marked ESCALATE.** Only DENY, REDACT and REQUIRE_APPROVAL stopped execution. | `gate.py` `require` | test |
| **E-13** | S2 | *Fixed: the gate accepts only a signed, one-use token for that caller, capability and arguments.* **Any non-empty `approval_token` satisfies REQUIRE_APPROVAL** in `CapabilityGate`; the token is never checked. The kernel passes none. | `gate.py` `require` | read |
| **E-14** | S3 | *Fixed: the signed payload is a JSON list, so tokens signed by earlier code no longer verify.* **Signed token fields are joined with `:`**, so fields that contain `:` can be re-split without breaking the signature. Approvals are not affected: their digest binds the whole call. | `core/capabilities.py` `_payload` | read |

### 3.3 Cognitive runtime correctness and efficiency

| ID | Sev | Finding | Evidence | Basis |
|---|---|---|---|---|
| **R-01** | S3 | *Fixed in the kernel: provenance type, owners and integrity labels. The standalone unified runtime still carries none.* **Beliefs, predictions and goals committed from model proposals carry no provenance type or source.** They are plain `Mapping`s appended to tuples. Spec §4.3 (original/derived/inferred) and I5 are unmet. Observations from sensors enter as arbitrary objects with no integrity label inside the unified runtime. | `unified_runtime.py:368-387`; `IntegratedObservation` | read |
| **R-02** | S3 | **Evidence check is optional and domain-supplied.** With `evidence=None`, every model belief is committed. Correct by design (documented), but means the "reject unsupported answers" protection is off by default. | `unified_runtime.py:364-375` | read |
| **R-03** | S3 | **Full deep-copies on every access.** `.state` returns `copy.deepcopy(self._state)`; `step` deep-copies state, observations, tools and the proposal several times; `_replace` deep-copies every field. Retention limits bound size (≤512 items per channel) but the cost is O(state) per call. `PLAN.md` already says the incident run is slow. | `unified_runtime.py:259-261, 294, 319-322, 686` | read; cost *not measured* |
| **R-04** | S3 | **`unified_runtime.py` is 699 lines with a 330-line `step()`** mixing allocation, focus, retrieval, evidence, seeking, authorisation, execution and ledger. Hard to verify against the invariants as a unit. | `unified_runtime.py:273-546` | read |
| **R-05** | S4 | **Prediction ids are derived from metadata** (`metadata["prediction_id"]`); an empty id matches `""` and the `ValueError("ambiguous…")` path. A model-proposed prediction with no id cannot be resolved. Fine, but silently unresolvable. | `:673-674` | read |

### 3.4 Sensory assistant (experimental sensory intelligence)

The assistant is the user-facing sensory layer. It works and has tests, but it does not meet the standard the consolidated architecture needs.

| ID | Sev | Finding | Evidence | Basis |
|---|---|---|---|---|
| **S-01** | S2 | **Not on the architecture runtime.** It owns a legacy `NSARuntime`, its own memory, its own episode store and its own model-calling policy. Sensor observations reach cognition through `sanitize_label` + a prompt, not through `NeuralSignal` → `OperatingRuntime` → `IntegratedCognitiveRuntime`. Result: no shared state with the operating runtime's regional predictions, no governed action path, no provenance beyond log strings. | `assistant.py:117`; operating-runtime callback `tap`→`assistant.record` | read |
| **S-02** | S2 | **God object.** One `SensoryAssistant` class, dozens of mutable attributes and about 45 methods, mixes episode compression, thought generation, watch and expectation books, presence, habituation, recap, consolidation, and model prompting. It is 875 lines in one file. | `assistant.py:110-850` | read |
| **S-03** | S2 | *Partly fixed, confirmed by test: reading the log while events arrived raised `deque mutated during iteration`; readers now copy first. Writers are still not serialized, so two threads calling `record` can still race.* **Probable thread-safety hazards.** Events arrive from the API event loop (`record` → `_ingest`) and mutate many deques and dicts (`_pending`, `_vocab`, `context`, `_history`, `_moving`…) without a lock, while worker threads (`threading.Thread(daemon)`) run `think`/`digest`/`narrative` over the same structures. Only `_flush` takes `_lock`; `_xlock` guards something narrower. Iterating a `deque` while another thread appends raises `RuntimeError`. Not reproduced. | `assistant.py:122, 156, 174, 189-205` | read; race *inferred*, needs a stress test |
| **S-04** | S3 | **Output policing by regex.** `_INVENTED`, `_BAD_THOUGHT` and similar patterns reject model text after the fact; behaviour depends on English phrasing and a model's prompt echo. Brittle, and not a security boundary. | `assistant.py:50-56` | read |
| **S-05** | S3 | **Sensor labels are client-controlled** (browser-side perception) and are the model's only view of the world. They are labelled untrusted and sanitised for printability, but that is not injection defence. Blast radius is small today (no tools; at most five watches, only for ≥7B models), which makes it safe now but not once sensor-driven actions exist. | `assistant.py:104-108, 530-548` | read |
| **S-06** | S3 | **Model-written watches and expectations** depend on `detect_model_size ≥ 7.0` heuristics. Capability gating by model-size guess is not governance. | `assistant.py:140-148` | read |
| **S-07** | S3 | **Heuristic thresholds throughout** (settle seconds, half-life, repeat counts, 0.8 habituation). Plausible and tested but with no recorded sweep against a baseline. | `assistant.py:44-58` | read |
| **S-08** | S4 | **Daemon threads and no shutdown handshake** for in-flight thoughts. | `assistant.py:174` | read |

### 3.5 Sensory substrate

| ID | Sev | Finding | Basis |
|---|---|---|---|
| **N-01** S3 | `nsa/sensory/dynamics.py`, `bus.py` are imported by experiments but not by name in tests. They are exercised through `test_sensory_*` and runtime tests, so this is probably a false positive of the heuristic; not verified. | grep |
| **N-02** S4 | Bus has bounded queues with explicit drop-oldest / reject-new policy and per-subscriber isolation. Good design. | read |

### 3.6 Test coverage (heuristic)

A script listed modules in `nsa/` that no test imports by full module path. 46 results, which includes false positives when a test imports through a package re-export (for example `nsa.multi_agent.protocol` is tested via `nsa.multi_agent`). **Needs a real coverage run (`coverage.py`) before conclusions.** Largest candidates to check: `nsa/runtime/engine.py` (189 lines, the `nsa.NSA` runtime core), `nsa/cce/async_transaction.py`, `nsa/cce/engine.py`, `nsa/cce/async_loop.py`, `nsa/cce/orchestrator.py`, `nsa/self_model/core.py`, `nsa/predictive_self_model/predictor.py`, `nsa/sensory/capture.py` (camera and microphone I/O), `nsa/strategy/*`.

### 3.7 Second pass (2026-12-28): coverage and concurrency

`coverage.py` over `nsa/` with the full suite (1880 tests): **84% of
statements**. This says what ran, not what was checked.

| Coverage | Packages |
|---|---|
| Under 75% | `cli` 55%, `evidence` 65%, `environment` 65%, `transitions` 69%, top-level modules 70%, `verifier` 73% |
| 75 to 90% | `cce` 81%, `server` 84%, `sensory` 84%, `runtime` 86%, `residency` 89%, `provenance` 89% |
| 90% and over | the rest, including `governance` 98% and `capabilities` 99% |

Never run by any test: `nsa/_triton_kernel_next.py`, `nsa/sensory/capture.py`,
`nsa/vllm_plugin.py`, `nsa/cli/cce_cli.py`.

| ID | Sev | Finding | Basis |
|---|---|---|---|
| **R-06** | S3 | Each observation sent to the integrated runtime deep-copies the whole cognitive state, so a fast event stream queues behind copying (R-03 under load). | stack dump in a stress run |

**Still not done for A0:** the areas listed as not read in section 1 have still
not been read.

## 4. Spec invariants against code

| Invariant | Status | Notes |
|---|---|---|
| I1 State integrity | Partial | Immutable frozen state; digests exist; no chained verification; checkpoints validated in `checkpoint_io` |
| I2 Identity boundaries | Not met | No principal on operations (A-04) |
| I3 Ownership | Not met | No owner field (A-04) |
| I4 Governed access | Partial | Enforced for tool calls and channel sends; absent for state/memory reads |
| I5 Provenance | Partial | Strings and a hash chain; not typed; not enforced on write (R-01) |
| I6 Controlled transitions | Partial | `TransitionEngine`, CCE transactions; cognitive-state commits go through `UnifiedCognitiveRuntime` only |
| I7 Composition ≠ transfer | Not applicable yet | No composition |
| I8 Temporary ≠ persistent | Not met | No scoped region or promotion transition |
| I9 No silent governance change | Partial | Policy objects frozen; no governance transition, no versioning |

## 5. Corrections to my earlier assessment

Recorded here and applied to the assessment document.

1. I said `CapabilityGate`'s capability model was "attenuated, expiring, subject-bound (already modelled)". **Attenuation is not implemented** in either authority (E-06).
2. I treated "capabilities" as one system. **There are two with the same class name** (A-02).
3. I cited `Capability.nonce` and the nonce-replay adversarial test as covering T-14 for the gate's capability type. Replay protection lives in `core/capabilities.py`, not in `nsa/capabilities/model.py`.
4. I described `multi_agent` as carrying capabilities that the Spec's delegation could build on. They are carried but not validated (E-07).
5. I wrote the unified runtime "stays cognitive content". I had not yet confirmed that it bypasses the kernel entirely (A-01).

## 6. Priorities

Ordered by what unblocks consolidation.

1. **A-01, A-02, A-03** Unify onto one kernel: one capability system, one decision type, one provenance type, one audit sink. Choose the signed `core/capabilities.py` design as the basis; drop the unsigned duplicate.
2. **A-04, R-01** Introduce owner/principal and typed provenance into state. The cognitive runtime's state becomes owned domains.
3. **E-01, E-02** Add a decision log: every authorisation yields a recorded decision with a reason, chained and persistable.
4. **A-05** Split the torch-dependent parts of the safety kernel out of the TCB.
5. **E-03, E-04** Small runtime fixes with tests: no model metadata to authorizer; release the lock around execution.
6. **S-01 to S-03** Rebuild the assistant as a client of the integrated runtime with a thread-safe ingest boundary.
7. Run `coverage.py`; finish the audit of the unread areas.
