# NSA Architecture Audit and Research Reset

**Status:** Proposed direction; no production architecture changes implied  
**Audit date:** 2026-12-10  
**Audited repository head:** `597658c6e20db2c0a64a55d5cbec3b50a8219f60`  
**Comparison baseline:** `118c84f9b30f20923130c73d8c3ef8f41b30e969`  
**Scope:** 28 commits after the baseline, the resulting code and research notes, the sensory assistant, operating runtime, System 1, Arena, and current CI status.

---

## 1. Executive decision

NSA should return to being a **general-purpose, persistent, predictive and governed cognitive substrate**. The sensory assistant should remain a useful application and experimental fixture, but it must not define the core architecture or the research agenda.

The recent work is not to be discarded. It has delivered useful infrastructure and exposed real failure modes. The problem is one of emphasis and evidence: the project has accumulated a capable rule-based sensory application faster than it has validated the central cognitive-substrate hypotheses.

**Recommendation: pause feature expansion in the sensory assistant and establish a unified cognitive-state model, then run controlled experiments against strong baselines before adding further cognitive features.**

This is a research reset, not a rewrite and not a judgement about individual contributors or tools.

## 2. Original research thesis

The central question remains:

> Can a persistent, event-driven, predictive and governed substrate give existing neural models useful cognitive properties—such as continuity, selective attention, adaptation and efficient allocation of computation—that they do not reliably exhibit when used as stateless prompt-response systems?

The target is not to imitate a human brain superficially, claim consciousness, or accumulate brain-inspired terminology. It is to identify computational properties, implement them in falsifiable ways, and measure whether they improve capability, efficiency or reliability.

The original principles remain:

1. **Persistent state:** information about the ongoing process survives individual model calls.
2. **Prediction:** regions maintain expectations and measure prediction error.
3. **Event-driven computation:** processing effort is allocated according to meaningful change, uncertainty and task relevance.
4. **Selective attention:** limited capacity is allocated among competing inputs.
5. **Learning and adaptation:** repeated experience changes future processing in measurable, bounded ways.
6. **Memory and consolidation:** useful information is retained and reorganised without blindly preserving every observation.
7. **Governance:** perception, memory and model outputs are proposals or untrusted inputs; authority is explicit and separately controlled.
8. **Model optionality:** the substrate remains useful when no language model is attached; larger models are invoked when their capabilities are needed.

## 3. What changed since the December 4 baseline

The 28-commit delta introduced or substantially expanded:

- Backend-first webcam perception, audio features and optional object detection.
- The sensory assistant and its event-triggered language-model integration.
- Prototype-based System 1 recognition and model-backed System 2 reasoning.
- Habituation, expectations, temporal context and presence tracking.
- Camera/session recording, deterministic replay and a synthetic Arena.
- Session recaps, prompt-injection filtering, load feedback and operational diagnostics.
- The local operating dashboard and API.

These are valuable capabilities. They also shift the centre of gravity towards a camera-first assistant that describes events in language.

### What the work demonstrates

- A backend sensory pipeline can be made reusable and replayable.
- Handcrafted perception rules can detect a bounded set of motion and lighting events.
- Event-driven scheduling can reduce model invocations in the tested scenarios.
- A prototype classifier can reuse previously stored situation labels.
- Expectations and debouncing can be implemented as explicit mechanisms.
- Recorded sessions make some bugs reproducible.
- The assistant has encountered real failure modes: false departures, lighting/background confusion, dropped events, and model-generated details unsupported by observations.

### What it does not yet demonstrate

- That the substrate learns general-purpose representations.
- That persistent cognitive state improves reasoning or task performance.
- That the current predictor learns useful world dynamics rather than applying a transparent baseline.
- That prototype reuse preserves semantic accuracy on unfamiliar or shifted data.
- That the current attention mechanism makes useful choices under realistic competition.
- That consolidation preserves information needed for later questions.
- That learned state transfers across sessions, modalities or tasks.
- That the architecture outperforms equally budgeted stateless, periodic, retrieval-based or conventional recurrent baselines.

The Arena's scores are evidence about the tested scenarios and scoring rules, not a general measure of intelligence. Synthetic scenes are useful for mechanism development, but independent held-out data and annotated real sessions are required for broader claims.

## 4. Architecture audit

### 4.1 Sensory pipeline — retain, but make it an adapter

**Current:** `nsa/sensory/vision.py`, `audio.py`, `objects.py`, `nsa/client.py`, and the browser dashboard.

**Assessment:** Useful engineering. The current vision pipeline is mostly handcrafted image processing and explicit labels. Audio is band-energy features, not speech understanding. Optional object detection is a separate model path.

**Decision:** Retain as one sensory adapter and demonstration. Do not make camera labels the canonical representation of the cognitive substrate. Preserve raw or minimally transformed numeric features alongside any labels, with timestamps, provenance and uncertainty. Keep modality-specific processing replaceable.

### 4.2 Event bus and operating runtime — retain as the execution substrate

**Current:** `NeuralEventBus`, `SensoryRuntime`, `NSAOperatingRuntime`, predictive regions, attention and feedback.

**Assessment:** This is the strongest foundation for the intended core. It provides bounded asynchronous delivery, local region state, prediction error, salience/attention and governed feedback. However, the current numerical state is not yet shown to carry useful task-relevant information downstream.

**Decision:** Retain. Define explicit contracts for signal, prediction, state update, attention decision and proposal. Add observability for why a state changed and which downstream computation used it. Avoid adding new parallel state stores until ownership and lifecycle are specified.

### 4.3 Assistant and memory — isolate from the core

**Current:** `nsa/server/assistant.py`, `context.py`, `presence.py`, `expectations.py`, `recap.py` and the assistant's use of `NSARuntime`.

**Assessment:** This is an application-level orchestration layer. It maintains episodes, summaries, watches, expectations and thoughts, while the operating runtime separately maintains sensory and cognitive state. These layers are connected, but their relationship is not yet a unified cognitive-state architecture.

**Decision:** Keep the assistant as an optional application adapter. Do not let its episode format, text narrative or camera-specific event taxonomy become the canonical memory or cognition model. Document the boundary between operating state, episodic memory, semantic/learned memory and application state.

### 4.4 System 1 — retain as a baseline, not as the completed fast cognitive system

**Current:** `nsa/server/system1.py` and prototype learning in `assistant.py`.

**Assessment:** The implementation is a lightweight prototype matcher over manually extracted features, with fixed decision rules and confidence/abstention. This is a useful baseline and can reduce repeated model calls in its narrow domain. It is not yet evidence of a learned neural fast path.

A particularly important risk is that model-generated answers can be used to teach System 1. If an incorrect answer is stored as a prototype, it can become a confidently repeated error.

**Decision:**
- Keep the implementation and name it accurately in documentation: prototype-based fast-path baseline.
- Preserve provenance for every prototype: source, teacher, evidence, confidence, validation status and version.
- Treat model-generated labels as provisional, not verified truth.
- Do not promote a prototype into trusted/general knowledge without independent confirmation or an explicit user correction/teaching signal.
- Measure false reuse, abstention, calibration, novelty detection and performance under distribution shift.
- Compare it against simple nearest-neighbour, linear and learned representation baselines before replacing it.

### 4.5 Habituation and expectations — retain as hypotheses under test

**Current:** `PerceptLibrary`, `ExpectationBook`, `TimescaleContext` and associated experiments.

**Assessment:** These ideas are close to the original thesis. Their current implementations are early mechanisms, not validated cognitive capabilities.

**Decision:** Keep them modular and experimental. Test whether habituation reduces compute at matched accuracy, and whether expectations improve detection of meaningful deviations without increasing false alarms. Do not infer success from model-call reduction alone.

### 4.6 Arena and replay — retain, but strengthen evaluation discipline

**Current:** `experiments/arena/`, `experiments/organic/`, recorded sessions and research logs.

**Assessment:** Replay and repeatable scenarios are high-value infrastructure. The present Arena is vulnerable to correlated design: scenario generators, detectors and scoring criteria are hand-built together. A high score can reflect shared assumptions.

**Decision:** Keep the harness, but separate:
- development scenarios,
- held-out synthetic scenarios,
- independently annotated real recordings,
- adversarial/noisy conditions.

Freeze test sets and scoring rules before evaluating candidate changes. Report per-scenario results, confidence intervals, false positives/negatives, latency, compute, memory and model calls. Include negative results.

### 4.7 Governance — preserve as a hard architectural boundary

**Current:** runtime feedback constraints, integrity labels, input sanitisation, restricted model authority and API authentication.

**Assessment:** The separation between proposal and authority is essential. Pattern-based prompt-injection filtering is only a supplementary defence; it cannot establish that arbitrary sensor text is safe.

**Decision:** Preserve the principle that sensory inputs and model outputs are untrusted. Make permissions and state-transition authority explicit and testable. Keep application security (loopback defaults, authentication, upload limits, privacy) separate from cognitive governance.

## 5. Target architecture

The target should have a small number of clearly owned layers. This is a conceptual boundary map, not a demand to create one class per box.

```text
             External models / tools
          (language, vision, planning)
                     |
             governed proposals
                     |
+------------------------------------------------+
|              Governance boundary               |
| policy | provenance | validation | authority   |
+------------------------------------------------+
                     |
+------------------------------------------------+
|             Cognitive orchestration            |
| task context | arbitration | compute allocation|
+------------------------------------------------+
          |             |              |
+----------------+ +-------------+ +-------------+
| Predictive     | | Attention &  | | Memory      |
| regions        | | uncertainty  | | systems     |
| local state    | | competition  | | episodic    |
| learned models | | escalation   | | semantic    |
| prediction err.| |              | | consolidation|
+----------------+ +-------------+ +-------------+
          ^             ^              |
          +-------------+--------------+
                     |
             typed event substrate
                     |
       modality-specific sensory adapters
                     |
       vision | audio | text | structured | self
```

### State ownership and lifecycle

A core design task is to define these state categories without conflating them:

| State category | Purpose | Expected lifecycle |
|---|---|---|
| Signal/event | Immutable observation with source, time and provenance | Short-lived transport; optionally recorded |
| Region state | Local predictive state for one processing region | Persistent while region is active; snapshot-able |
| Global working state | Current task-relevant integrated context | Updated continuously; bounded |
| Predictive state | Expectations/distributions and their outcomes | Until resolved, expired or consolidated |
| Episodic memory | Time-indexed events and experiences | Persistent under retention policy |
| Learned/semantic memory | Reusable concepts, associations and model parameters | Persistent, versioned and validated |
| Application state | UI, camera session, watches and user controls | Owned by application, not core cognition |
| Governance state | Policies, permissions, audit and trust decisions | Explicit, durable and independently controlled |

The authoritative state-transition path must be unambiguous. Application code must not silently mutate core state through a parallel memory mechanism.

### Representation principle

Do not force every modality into text before the substrate can process it. Signals should carry numeric features or learned embeddings, plus optional human-readable descriptions for inspection. Text is useful for interfaces, debugging and model prompting, but it should not be mistaken for the underlying representation.

The first version need not train a large multimodal model. A small frozen encoder, a transparent numeric baseline and a learned projection can be compared experimentally. Representation learning should be introduced only with a defined task, dataset, baseline and evaluation.

## 6. Research priorities and falsifiable experiments

The next milestone should answer three foundational questions before adding more assistant features.

### Experiment 1 — Does persistent predictive state help?

**Hypothesis:** A persistent state updated by prediction error improves performance on temporally dependent tasks compared with a stateless per-event baseline at the same compute budget.

**Conditions:**
1. Stateless event processing.
2. Persistent state without prediction.
3. Persistent state with prediction-error updates.
4. Persistent state with prediction plus attention.

**Tasks:** Held-out temporal sequences requiring context across gaps, order, recurrence and change detection.

**Metrics:** Task accuracy, time-to-detection, false alarms, compute, memory and latency.

**Falsifier:** No reliable improvement over the stateless or simpler persistent baselines at matched resource budgets.

### Experiment 2 — Do learned representations beat handcrafted labels?

**Hypothesis:** A representation that preserves useful continuous structure generalises better than a pipeline that converts observations into hand-authored labels.

**Conditions:**
1. Handcrafted labels and rules (current baseline).
2. Raw/engineered numeric features with a simple classifier.
3. Frozen pretrained encoder embeddings.
4. A small trained representation or projection, if data and compute justify it.

**Tasks:** Held-out variations in viewpoint, lighting, speed, object identity and background; include non-camera modalities when available.

**Metrics:** Generalisation accuracy, calibration, robustness, sample efficiency and inference cost.

**Falsifier:** No meaningful improvement in held-out generalisation or resource efficiency.

### Experiment 3 — Does event-driven allocation beat equal-budget alternatives?

**Hypothesis:** Prediction-error, novelty and task relevance allocate limited computation better than periodic or random scheduling at the same total compute budget.

**Conditions:**
1. Per-event processing.
2. Fixed periodic sampling.
3. Random sampling at the same budget.
4. Salience-only selection.
5. Prediction-error/novelty selection.
6. Full attention and governance pipeline.

**Metrics:** Important-event recall, false escalations, time-to-notice, model calls, CPU/GPU time, memory and dropped events.

**Falsifier:** No repeatable Pareto improvement over the best equal-budget baseline.

### Evaluation rules for all experiments

- Use fixed seeds and multiple independent runs.
- Split by scenario generator, recording session or environment—not merely by adjacent frames.
- Keep a held-out test set untouched during tuning.
- Annotate real recordings independently of the algorithm under test.
- Report sample sizes and uncertainty, not only a single aggregate score.
- Compare at equal compute, latency or memory budgets where appropriate.
- Track regressions and negative results.
- Avoid scoring the same heuristic with labels generated by that heuristic.
- Separate model-call reduction from task-quality improvement.
- Require reproducible commands and machine-readable result files.

## 7. Immediate implementation plan

### Phase 0 — Freeze and map (now)

- Pause new camera-assistant features.
- Keep bug fixes and security fixes allowed.
- Inventory modules, public interfaces, state ownership and runtime dependencies.
- Identify duplicate or disconnected state stores.
- Document data flow from signal to region update, global state, memory and model proposal.
- Establish a stable baseline commit and preserve existing tests.

**Exit criterion:** Every stateful component has a documented owner, purpose, persistence policy and relationship to the core.

### Phase 1 — Unify the state contract

- Define typed contracts for observations, predictions, prediction outcomes, region state, global working state, memory records and governed proposals.
- Specify which component is authoritative for each state category.
- Make provenance and uncertainty first-class fields.
- Define snapshot/restore and deterministic replay expectations.
- Keep the sensory assistant behind an adapter boundary.
- Avoid a large migration until the contract is reviewed and tested.

**Exit criterion:** A minimal end-to-end task can run through one explicit state-transition path, with no hidden parallel authority.

### Phase 2 — Build the three baseline experiments

- Implement matched-budget stateless, periodic and simple recurrent baselines.
- Add held-out scenario/session splits and independent annotations.
- Re-run the existing Arena only as a regression suite, not as the primary research score.
- Publish metrics and negative findings.

**Exit criterion:** Results can distinguish whether the architecture—not merely a particular detector or prompt—causes an improvement.

### Phase 3 — Learn from evidence

Only after Phase 2:
- Improve predictive regions where measured.
- Replace prototype-only fast paths only if learned alternatives win.
- Integrate embeddings only where they improve held-out performance.
- Revisit selective neural residency using measured memory/latency/accuracy trade-offs.
- Add new application features only when they exercise a validated core capability.

## 8. Explicit non-goals for the next milestone

- No claim of consciousness, sentience or biological equivalence.
- No large rewrite of the working sensory assistant.
- No new camera features or dashboard polish unless needed for evaluation or reliability.
- No automatic promotion of model-generated text into trusted learned knowledge.
- No new collection of state stores without a state-ownership decision.
- No architecture complexity justified solely by neuroscience terminology.
- No claim that a high synthetic Arena score establishes general intelligence.

## 9. Risks and open questions

1. **State semantics:** What exactly should the global state encode, and which tasks prove that it is useful?
2. **Learning signal:** How will regions update their predictive models without leaking evaluation data or reinforcing incorrect pseudo-labels?
3. **Representation:** Which frozen encoders are affordable and suitable for the target hardware, and what is the actual benefit over simpler features?
4. **Memory:** What should be episodic versus semantic, and how is consolidation evaluated by future retrieval/task performance?
5. **Compute allocation:** What is the correct unit of budget—CPU time, accelerator time, energy, latency or a multi-objective constraint?
6. **Governance:** Which state changes can be automatic, which require validation, and which require explicit user authority?
7. **Reproducibility:** Can a recorded run reproduce the same state transitions across versions and machines, and how are incompatible versions handled?

These are research questions, not reasons to build more abstractions immediately.

## 10. Decision record

The following decisions are proposed for review:

- **D1:** NSA core is the persistent predictive and governed substrate; the sensory assistant is an application.
- **D2:** Keep the recent sensory and Arena work as reusable infrastructure and baselines.
- **D3:** Treat current System 1 as a prototype-classifier baseline, not a completed learned cognitive system.
- **D4:** Keep model-generated knowledge provisional until independently validated.
- **D5:** Establish one explicit state ownership and lifecycle model before adding more stateful subsystems.
- **D6:** Prioritise the three matched-budget experiments over new application features.
- **D7:** Preserve negative results and avoid claims beyond the evidence.

**Review status:** Proposed. These decisions should be reviewed before they are treated as immutable architecture policy.

---

## Appendix A — Key implementation areas reviewed

- `nsa/server/operating_api.py`: operating API, sensory routes, assistant attachment and dashboard.
- `nsa/server/assistant.py`: event ingestion, episodes, System 1/System 2 orchestration, expectations, watches, recaps and consolidation.
- `nsa/server/system1.py`: prototype-based fast-path classifier.
- `nsa/server/context.py`, `expectations.py`, `presence.py`, `recap.py`: application context and event bookkeeping.
- `nsa/sensory/vision.py`, `audio.py`, `objects.py`, `percepts.py`: current sensory and percept mechanisms.
- `nsa/client.py`: client interface.
- `experiments/arena/` and `experiments/organic/`: synthetic scenarios, replay and current experimental evidence.
- `research/COGNITIVE_SUBSTRATE_DIRECTION.md`, `ARENA_LOG.md`, `HABITUATION_EXPECTATIONS.md`, `THOUGHT_TRIGGER_COST.md`: stated thesis and recorded results.

## Appendix B — Evidence and interpretation notes

The current repository documents frame-by-frame parity between the former browser perception and Python port on 3,700 generated frames. This is a useful porting check, not an independent accuracy benchmark.

The research log records real sessions and several fixes, but also explicitly notes unverified interpretations, detector failures and model hallucinations. Those limitations are retained as evidence, not treated as disqualifying the work.

The recent main-branch NSA tests and residency-smoke workflows completed successfully at the audited head. CI success establishes that the tested suite passed; it does not establish the research hypotheses above.
