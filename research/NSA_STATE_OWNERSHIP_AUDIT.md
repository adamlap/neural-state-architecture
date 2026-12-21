# NSA State Ownership and Data-Flow Audit

**Status:** Code audit; recommendations are proposals, not merged policy  
**Audit date:** 2026-12-10  
**Audited ref:** `research/architecture-audit-reset` at `ca28e17491025eae3c01c7a8775e8a9421a678eb` plus the current branch contents at audit time  
**Repository base:** `597658c6e20db2c0a64a55d5cbec3b50a8219f60`  
**Scope:** Operating runtime, sensory processing, CCE soft state, HTTP sensor adapters, and sensory-assistant state.

---

## 1. Executive finding

NSA does not currently have one unified cognitive state. It has **two substantial, separately owned runtime/state paths**, plus adapter and assistant-local state:

1. **Numeric operating substrate:** typed signals → event bus → per-source/modality predictors and trailing fields → attention → deterministic hash projection → governed CCE feedback → `PersistentCognitiveState`.
2. **Sensory assistant:** sensor labels → event/episode buffers → temporal summaries, presence, expectations, watches and prototype memories → a separate `NSARuntime`/language-model path.

The API connects them through a callback: processed numeric signals with labels are copied into the assistant. The assistant does not read the operating runtime's persistent cognitive state as its canonical working context, and its own `NSARuntime` does not own the operating runtime's region state. These are parallel paths, not one cognitive loop.

The operating path is the better candidate for the core substrate. The assistant path should remain an application and evaluation adapter. Do **not** solve this by merging all fields into one giant state object. First establish explicit state contracts, persistence semantics, provenance and ownership.

A critical implementation finding from the audited base was that `PersistentCognitiveState.restore_from()` restored working/self/goal vectors and numeric dynamics, but omitted `_normative` and `_memory`; the lightweight snapshot also omitted `_memory`. The single implementation PR now introduces a complete versioned `CognitiveStateCheckpoint` and makes `restore_from()` delegate to validated checkpoint restoration. The lightweight snapshot remains a telemetry view; checkpointing is the complete state-transfer contract. Focused tests have been added, but still need execution in CI.

## 2. End-to-end data flow verified in code

### A. Numeric operating substrate

```text
POST /signals, /frames, /audio, /detections
             |
             v
       NeuralSignal
             |
             v
       NeuralEventBus
             |
             v
       SensoryRuntime
       |             |
       |             +--> per-(source, modality) TrailingField
       |             +--> per-(source, modality) PredictiveRegion
       |
       +--> AttentionCandidate / SalienceCompetition
                         |
                         v
              SensoryCCEProposalBridge
              (deterministic signed hash projection)
                         |
                         v
              CognitiveFeedbackProposal
                         |
                         v
              GovernedCognitiveFeedback
              (confidence scaling + norm clipping)
                         |
                         v
              PersistentCognitiveState.observe()
                         |
                         v
                 CognitiveStateSnapshot
```

Verified modules:
- `nsa/sensory/signals.py`: immutable typed `NeuralSignal` with source, modality, numeric values, timestamp, confidence, salience, sequence and metadata.
- `nsa/sensory/bus.py`: bounded per-subscriber queues, drop-oldest or reject-new backpressure.
- `nsa/sensory/runtime.py`: local state keyed by `(signal.source, signal.modality.value)`; every received signal updates local predictor and trailing field before attention selection.
- `nsa/sensory/dynamics.py`: `TrailingField` is an exponential trace; `PredictiveRegion` is a constant-velocity baseline with EMA prediction error. The source comments explicitly describe this as a transparent baseline, not a learned predictor.
- `nsa/sensory/attention.py`: fixed weighted score over signal salience, prediction error, goal relevance and novelty; top-k selected.
- `nsa/sensory/cce_bridge.py`: deterministic SHA-256 signed hash projection into the CCE dimension. It explicitly is not a learned semantic embedding.
- `nsa/runtime/cce_governed_feedback.py`: validates vector sizes/finiteness and confidence, scales by confidence and clips the combined proposal norm.
- `nsa/runtime/cce_persistent_state.py`: owns working, self, goal, uncertainty, elapsed time, update count, normative state and a string-to-float memory dictionary.
- `nsa/runtime/operating_runtime.py`: composes the above and is the only route from sensory proposals to that CCE state.

Important interpretation: the local predictive region state and trailing field are not the same as the CCE persistent state. They are separate state layers. The CCE state receives only selected projected proposals, while every event updates its local region.

### B. Sensor adapters in the API

`nsa/server/operating_api.py:create_app()` creates additional mutable adapter state in closures:
- `vision: dict[source, VisionPerception]`: per-source background, previous frame, foreground history and velocity.
- `trackers: dict[source, ObjectTracker]`: per-source object presence/debounce counters.
- `hearing: dict[source, AudioPerception]`: per-source moving average loudness.
- `activity_log`: bounded in-memory deque (default 300) of processed-event diagnostics.
- `counters["det"]`: process-local detection sequence counter.

The routes transform raw adapter inputs into numeric signals and metadata:
- `/frames`: 80×60 grayscale frame → handcrafted motion/lighting label and thumbnail vector; optionally writes raw frames to the debug recorder.
- `/audio`: frequency-band energies → rule-based sound label and numeric band vector.
- `/detections`: detector boxes → appearance/leave/movement events and a deterministic class-hash feature vector.
- `/signals`: accepts numeric vectors directly.

These adapter stores are **not** inside `NSAOperatingRuntime`. They are created per API app instance and are lost when that app process is recreated. The runtime's own region state is also separate from these adapter states.

### C. Assistant/application path

`create_app(runtime, assistant=...)` installs an activity-log tap on `runtime.on_step`. For each processed event it:
1. builds a diagnostic record (prediction error, novelty, attention rank/selection, state-change norm, uncertainty);
2. appends that record to the bounded activity deque;
3. if the event has a label, calls `assistant.record(entry)`.

The assistant then owns a separate collection of state:
- `assistant.runtime`: a separately constructed `NSARuntime(backend, ...)`, with its own canonical/legacy state, history, trace, retrieval indexes and optional memory subsystem.
- `episodes`, `_open`, `_pending`: bounded episode and ingestion buffers.
- `thoughts`, `summaries`, `_notes`, `_resolved`: generated/application narrative and resolution buffers.
- `trigger`, `_due`, `_owed`, `_last_label`, `_seen`, `_act`, `latency_ema`: scheduling, novelty and load state.
- `percepts: PerceptLibrary`: learned prototype names/fingerprints for habituation.
- `system1: System1`: manually featured nearest-prototype classifier and its learned prototypes.
- `expectations: ExpectationBook`: pending predictions and their outcomes.
- `presence: Presence`: debounced per-thing presence state.
- `context: TimescaleContext`: bounded activity/event windows.
- `watches`, `_vocab`, `_confirmed`, `_history`, `_moving`, `_pending_events`, `_repeat`: application-level attention requests, vocab and event bookkeeping.

The assistant calls `assistant.runtime.observe(..., source="sensor"/"thought", ...)` to index sensor episodes and thoughts as text observations. This is a second memory/cognition path. It is not a state update to `PersistentCognitiveState`.

The API's watch route can also change the incoming signal's salience before publication. Thus application-level assistant state can influence the numeric substrate's attention input, but the reverse direction is primarily a copied event callback and status/snapshot endpoints. There is no single owner arbitrating all state transitions.

## 3. State inventory and lifecycle

| State store | Owner | Updated by | Readers | Lifetime / persistence | Authority |
|---|---|---|---|---|---|
| Event bus queues and counters | `NSAOperatingRuntime` / `NeuralEventBus` | `publish`, consumer | `SensoryRuntime`, metrics | Runtime instance only; queues drain/drop; not checkpointed | Transport, not memory |
| Local predictive regions | `SensoryRuntime._regions` | Every processed signal, before attention | Region snapshots, next local prediction | Runtime instance; keyed by source/modality; no persistence API | Local model state |
| Trailing fields | `SensoryRuntime._regions` | Every processed signal | Local processing/snapshots | Runtime instance; no persistence API | Derived short-term trace |
| Attention results | `SalienceCompetition` | Each batch | Bridge, activity callback | Per batch; not retained as canonical state | Ephemeral decision |
| CCE soft state | `PersistentCognitiveState` | Governed feedback proposals; explicit normative/memory setters | API `/state`, feedback and callers | Object lifetime only in inspected implementation; no disk store here | Authoritative numeric soft state for this runtime |
| CCE normative channel | `PersistentCognitiveState._normative` | `set_normative` / initialization | `normative`, snapshot, composite state | Object lifetime; omitted by restore_from | Semantic/normative data, not hard authority |
| CCE memory map | `PersistentCognitiveState._memory` | `update_memory` | `composite_state()` only in inspected module | Object lifetime; omitted by snapshot and restore_from | Small scalar map, not episodic memory |
| Vision background/history | API closure `VisionPerception` per source | `/frames` | Next frame, returned perception | App-process lifetime; explicit per-camera reset | Adapter state |
| Object tracker | API closure `ObjectTracker` per source | `/detections` | Next detection batch | App-process lifetime | Adapter/debounce state |
| Audio average | API closure `AudioPerception` per source | `/audio` | Next audio batch | App-process lifetime | Adapter state |
| Activity log | API closure deque | Runtime callback | `/activity`, dashboard | Bounded in-memory, 300 by default | Diagnostics only |
| Assistant episodes/thoughts | `SensoryAssistant` | `record`, flush, thinking, System 1 | Ask/thinking/status/dashboard | Bounded in-memory deques; no persistent store shown in these paths | Application memory |
| Assistant `NSARuntime` | Assistant | `observe` on episodes/thoughts | Assistant ask/retrieval | Object lifetime unless explicit checkpoint/memory features are configured; assistant constructor uses defaults plus selected config | Separate application cognition |
| PerceptLibrary | Assistant | Model answers / reinforcement | Next fingerprint match | In-memory dictionary; no save/load path shown | Provisional learned labels |
| System 1 prototypes | Assistant | Built-ins, model answers, `teach` | `decide` | In-memory; no persistence path shown | Provisional classifier state |
| Expectations / presence / watches / timescale context | Assistant | Event ingest and model/user requests | Trigger, summaries, API | In-memory; bounded/expiry cleanup varies | Application control state |
| Debug/session log | Debug recorder (optional) | API callback and sensor routes | Offline diagnostics/replay | Disk files when enabled | Evidence/recording, not live authoritative state |

“Persistent” in `PersistentCognitiveState` currently means persistent across updates/inference steps while the Python object remains alive. The inspected class itself does not provide disk serialization. The assistant's event and prototype stores are also process-local. Do not equate this with durable, restart-surviving memory.

## 4. Specific inconsistencies and risks

### 4.1 Incomplete CCE state snapshot/restore — correctness issue

In `nsa/runtime/cce_persistent_state.py`:
- `snapshot()` returns working/self/goal vectors, uncertainty, elapsed time, update count and normative state, but not `_memory`.
- `composite_state()` includes a copy of `_memory`, but this is a separate representation from the snapshot.
- `restore_from()` restores decay, learning rate, working/self/goal vectors, uncertainty, elapsed time and update count, but not normative state or `_memory`.

Therefore a restore can silently leave the destination with different normative and memory values from the source. A snapshot alone cannot preserve the memory map. The current `tests/test_cce_persistent_state.py` covers observation updates, the target channel and non-finite input, but has no snapshot/restore round-trip test. This needs a typed complete checkpoint contract and tests before snapshot/restore is used for experiment replay.

### 4.2 Region state and CCE state have different survival rules

The API restart path creates a new `NSAOperatingRuntime(runtime.state, ...)` around the same CCE state object after stop. This preserves the CCE object but constructs a new event bus, `SensoryRuntime`, region map, trailing fields, predictors, attention selector and counters. So a restart preserves only part of the numeric runtime state. This is an intentional boundary in the current code, but it is not exposed as an explicit checkpoint policy.

### 4.3 Assistant memory is not the core's memory

The assistant's episodes, narratives, prototype stores and `NSARuntime` history are separate from the CCE state and local predictive regions. The assistant can therefore answer questions from its textual log while the core numeric state has no equivalent episodic record. Conversely, CCE updates do not automatically become assistant facts except through the event callback's diagnostic record.

### 4.4 "Memory" refers to several incompatible things

The code uses memory to mean:
- a decaying numeric working vector (`_working`);
- a self-state and goal vector;
- a string-to-float map (`_memory`);
- local trailing fields and predictor last-value/velocity;
- assistant event episodes and recap summaries;
- prototype fingerprints and labels;
- `NSARuntime` history/retrieval and optional `TemporalMemoryStore`.

These should be named by function and lifecycle, not collapsed under one generic memory term.

### 4.5 Attention is not yet a global cognitive workspace

Current `SalienceCompetition` is a fixed weighted ranker over candidates within each batch. `goal_relevance` defaults to zero in `SensoryRuntime` unless a callback is supplied; the operating runtime constructs it without one. The selected set becomes proposals, but there is no explicit cross-region workspace object with a lifecycle, reader registry or competition across asynchronous batches. Batch boundaries therefore affect which signals compete.

### 4.6 Bridge semantics are deliberately non-semantic

The bridge uses deterministic signed hashing of source/modality/index, not a learned projection. This is a valid transparent plumbing baseline, but the CCE working vector should not be described as a semantic understanding of the sensor input without evidence.

### 4.7 Predictive state is a simple baseline

Each `PredictiveRegion` estimates constant velocity from the previous numeric observation. `TrailingField` is an exponential trace. They are valuable reference mechanisms, but the predictor is not learned world-model dynamics and does not by itself establish hierarchical predictive cognition.

### 4.8 Model-derived labels can become durable within the process without validation

System 1 and PerceptLibrary learn from assistant model answers and user teaching. The code stores prototype text/name and source metadata, but the path described here does not implement a general validation/approval state machine or durable provenance record. A bad model answer may be reused until verification/relearning conditions intervene.

## 5. Minimal target ownership model

Do not start by migrating all stores. Define these owners and contracts first:

| Owner | Owns | Must not own |
|---|---|---|
| Sensor adapter | Device-specific calibration, frame/audio history, detector tracking, conversion to typed signals | Global cognition or semantic memory |
| Region runtime | Region-local predictor, local temporal trace, region model version and local metrics | Assistant thoughts, user watches, durable global memory |
| Cognitive state service | Explicit global working state, active task/context, cross-region attention/workspace state | Raw device buffers or UI state |
| Memory service | Episodic records, semantic/prototype knowledge, provenance, confidence, validation and retention | Hard policy authority |
| Prediction service | Typed predictions, deadlines, outcomes, calibration | Mutating trusted memory without outcome validation |
| Governance service | Allowed transitions, trust labels, proposal validation, authority and audit | Perceptual inference |
| Application adapter | UI state, user watches, assistant narration, model session | Direct mutation of canonical cognition except through typed commands |

The first state contract should distinguish:
- immutable `Observation` (source, modality, timestamp, sequence, numeric payload/reference, metadata, provenance, confidence);
- `Prediction` and `PredictionOutcome` (model/version, target, horizon/deadline, distribution or value, observed result, error);
- `RegionStateSnapshot` (region identity/version, predictor state, temporal trace, update time);
- `WorkspaceSnapshot` (active task, selected items, integration window, expiration);
- `MemoryRecord` (episodic/semantic type, content or vector reference, evidence links, provenance, confidence, validation state, retention);
- `StateProposal` and `StateTransitionRecord` (requesting component, proposed delta, policy decision, applied delta, reason, trace id).

Do not put the full payload of every modality into one global vector. Preserve typed region-local representations and define explicit, testable integration.

## 6. Migration plan: smallest safe sequence

### Step 1 — Fix and test state completeness (no architecture rewrite)
- Add a complete checkpoint representation for all state owned by `PersistentCognitiveState`, including normative state and the memory map.
- Make snapshot/restore round-trip every owned field, or explicitly rename the methods/contracts to state that they are partial.
- Add tests proving equality after restore and proving no aliasing of mutable tensors/maps.
- Define whether restore is in-place and what happens to incompatible dimensions/schema versions.

### Step 2 — Declare current runtime state boundaries
- Add a state ownership/lifecycle document to the operating runtime docs.
- Explicitly label region state as runtime-ephemeral unless a checkpoint is supplied.
- Explicitly label CCE soft state as in-process state until durable persistence is implemented.
- Document API restart semantics: CCE state retained, region predictors and adapter state recreated.

### Step 3 — Introduce a versioned run/checkpoint envelope
Before persistence, define a versioned envelope that can capture:
- CCE state and complete memory/normative channels;
- region predictor/trailing-field state;
- adapter state only when required for exact replay;
- model/config/code versions and timestamps;
- provenance and integrity metadata.

Keep raw recordings separate from compact state checkpoints. A replay should state whether it replays inputs from a clean state or resumes from a checkpoint.

### Step 4 — Connect assistant through a read-only event/memory adapter
- Keep the assistant's existing UX intact.
- Make its event feed consume canonical observations and state-transition records, not an independently invented representation.
- Do not let its textual episodes silently become trusted semantic memory.
- Keep watches as bounded application requests that affect attention through a typed, auditable salience/goal-relevance proposal.
- Treat thoughts and model labels as untrusted annotations with evidence references.

### Step 5 — Build the first cross-layer task and compare baselines
Use a temporal task with independent annotations and at least:
- stateless label/rule baseline;
- current per-region predictor + trailing field;
- predictor + attention + CCE state;
- same pipeline with assistant/model path disabled;
- same pipeline with equal-budget periodic processing.

Measure task performance and resource use. This determines whether the extra state and cross-layer path contribute anything beyond the adapter and rules.

## 7. Explicit non-actions

This audit does not:
- change runtime code;
- merge the assistant and operating runtime;
- introduce a new global state class;
- delete or rewrite any current memory implementation;
- assert durable persistence where code only provides in-process lifetime;
- claim the current numeric vector is semantic understanding;
- authorize merging PR #116.

## 8. Files inspected

- `nsa/runtime/operating_runtime.py`
- `nsa/runtime/cce_persistent_state.py`
- `nsa/runtime/cce_governed_feedback.py`
- `nsa/sensory/runtime.py`
- `nsa/sensory/dynamics.py`
- `nsa/sensory/bus.py`
- `nsa/sensory/signals.py`
- `nsa/sensory/attention.py`
- `nsa/sensory/cce_bridge.py`
- `nsa/server/operating_api.py`
- `nsa/server/assistant.py`
- `nsa/server/context.py`
- `nsa/server/expectations.py`
- `nsa/server/presence.py`
- `nsa/server/system1.py`
- `nsa/server/recap.py`
- `nsa/sensory/vision.py`
- `nsa/sensory/audio.py`
- `nsa/sensory/objects.py`
- `nsa/sensory/percepts.py`
- `nsa/agent.py`

This is a source-level ownership and data-flow audit. It is not a full call-graph proof or a runtime experiment. No tests were run because this change is documentation-only.


## 9. Implementation status on the coherent-state foundation PR

The first implementation increment adds the following contracts without migrating the assistant or changing runtime topology:

- `PersistentCognitiveState.checkpoint()` captures every field owned by the CCE state: dynamics configuration, all three vectors, uncertainty, elapsed time, update count, normative channel and memory map.
- `restore_checkpoint()` validates schema version, dimensions, finite numeric values, counters, normative values and unique memory keys before committing any changes. Restore is all-or-nothing with respect to validation.
- `restore_from()` now uses that complete checkpoint path, preserving the destination object's identity while restoring normative and memory channels as well as numeric channels.
- `nsa/runtime/state_contracts.py` introduces explicit prediction/outcome, bounded workspace and evidence-linked memory record types. Existing `NeuralSignal`, `SensoryRegionSnapshot` and `CognitiveFeedbackProposal` remain the canonical observation, region telemetry and proposal types; the new module deliberately avoids duplicating them.
- Model-derived memory can be represented as `PROVISIONAL`; it is not implicitly promoted to verified knowledge.

The checkpoint schema is currently version 1 and in-process. It is not yet a durable on-disk serialization format. A later change must define serialization, compatibility/migration and integrity before promising restart-safe persistence. Region predictors and sensor-adapter state are not yet included in the CCE checkpoint.

Tests added in this increment cover CCE checkpoint round-trip, normative/memory restoration, alias isolation, unsupported schema rejection, and validation of the new contracts. They have not yet been executed in this environment; the implementation PR must obtain a passing CI run before merge.


## 10. CCE checkpoint JSON envelope (implementation increment)

The coherent-state foundation branch now includes `nsa/runtime/checkpoint_io.py`:

- `checkpoint_to_json()` emits deterministic UTF-8 JSON with a format identifier, envelope version, CCE checkpoint schema version, and SHA-256 digest over canonicalized payload JSON.
- `checkpoint_from_json()` rejects malformed envelopes, unknown envelope versions, missing/unknown payload fields, non-standard JSON numeric constants, digest mismatches, and payloads that fail the canonical `PersistentCognitiveState.restore_checkpoint()` validator.
- Compatibility is intentionally strict. There is no implicit migration or fallback to partial state. A future schema change must add an explicit migration path and fixtures.
- The digest detects accidental corruption; it is not an authenticity mechanism and does not protect against an attacker who can rewrite both payload and digest. Use authenticated storage/signatures if checkpoints cross an untrusted boundary.
- The envelope serializes only CCE-owned state. It does not include region predictors, trailing fields, event queues, sensor adapter histories, assistant episodes/prototypes, model weights, code revision, or raw recordings. It must not be described as a complete operating-runtime or exact-replay checkpoint.

Tests cover deterministic round-trip, restored normative metadata and memory, tamper detection, and strict version/field rejection. The CI run for the commit preceding this envelope passed; this new increment requires its own CI result before it can be considered validated.

## 11. R2 migration and replay parity (proposed)

For [R2](../PLAN.md), map each write to one governed domain. Keep the current
path as the reference and run the candidate on an isolated copy. Never let both
write to live state. The tests below are starting points to extend, not evidence
that parity has passed.

Replay the same ordered inputs from identical fixtures. Fix the principal,
policy, configuration, clock, IDs, seeds, batch boundaries, and tick schedule.
Stub model and tool results and capture requested effects without executing
them. After each step, compare the public result and the corresponding state
delta, including denied writes. Require exact discrete values and ordering;
declare numeric tolerances before replay. Repeat from a mid-run checkpoint,
rebuilding omitted state from the input prefix in isolation.

| Current path | Proposed owner and implementation | Replay assertions and tests to extend | Rollback point |
|---|---|---|---|
| Legacy `nsa.NSA` / `NSARuntime` in [agent.py](../nsa/agent.py) | Keep the public facade. Route observations and turns to domain-owned history and memory. Derive retrieval indexes from those records. | Compare turn results, ordered history, retrieved evidence, and the next turn after restore in [test_checkpoint.py](../tests/test_checkpoint.py). | Restore the legacy session and index before the first redirected turn. |
| [CCE state](../nsa/runtime/cce_persistent_state.py) and [feedback](../nsa/runtime/cce_governed_feedback.py) | Give one numeric domain the complete checkpoint. Apply each accepted proposal once through governed feedback. | Compare acceptance, clipped deltas, all vectors, dynamics, counters, normative data, and memory. Invalid restores must leave state unchanged. Extend [test_cce_checkpoint.py](../tests/test_cce_checkpoint.py) and [test_cce_governed_feedback.py](../tests/test_cce_governed_feedback.py). | Restore the pre-proposal CCE checkpoint, not telemetry. |
| [Integrated runtime](../nsa/runtime/integrated_runtime.py) | Keep cycle orchestration here. Submit transitions through the [governed runtime](../nsa/runtime/governed_cognitive.py) and read domain views. | Compare observation order, workspace selection, memory evidence, decisions, and requested actions per cycle in [test_integrated_cognitive_runtime.py](../tests/test_integrated_cognitive_runtime.py). | Resume the original cycle driver at the last matched boundary. |
| [Proxy server](../nsa/server/proxy.py) | Keep HTTP translation and queues local. Delegate memory and CCE writes to their owners. | Compare response status and body, active memory, sensory order, and CCE changes with CCE on and off in [test_nsa_server.py](../tests/test_nsa_server.py) and [test_cce_sensory_and_server.py](../tests/test_cce_sensory_and_server.py). | Switch back to the original proxy handler between requests. |
| [Operating API](../nsa/server/operating_api.py) and [operating runtime](../nsa/runtime/operating_runtime.py) | Keep calibration and trackers in the app and predictors in regions. Forward only selected proposals to the numeric owner. | Compare emitted signals, region updates, ranks, selected IDs, CCE deltas, and retained versus reset state on restart in [test_operating_api.py](../tests/test_operating_api.py) and [test_operating_runtime.py](../tests/test_operating_runtime.py). | Drain the batch and restore the original bridge with matching region and adapter history. |
| [Sensory assistant](../nsa/server/assistant.py) | Keep watches and narration local. Consume read-only events and submit evidence-linked memory proposals instead of writing a second history. | Compare labeled callbacks, episode boundaries, watch triggers, expectation outcomes, and recall. Check that model labels stay provisional in [test_sensory_assistant.py](../tests/test_sensory_assistant.py). | Reconnect the original `record` callback at the last delivered event, without duplicate ingestion. |

**Cutover gate:** On any unexplained mismatch, stop at the row's rollback
point and restore the reference state before resuming. Keep the original
writers available but inactive after switching. Record intentional behavior
changes separately from parity results.

**R2 exit:** Require passing replay evidence, one owner per datum, and a trace
of one end-to-end task through a single transition path. For example, follow a
labeled signal through selection and feedback to an assistant read with no
second cognitive write. Under Q-4, bump the version and publish a migration
note for any public API break. Verify the trace again after removal. This
matrix doesn't establish completion or authorize removal.
