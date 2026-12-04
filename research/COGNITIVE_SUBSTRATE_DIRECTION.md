# Direction: a language model as one organ of a continuously sensing system

## The thesis

Today's AI receives *tokens about the world* when someone prompts it. A brain is a continuously running, parallel, event-driven system that spends almost all its effort locally and reaches its slow, language-capable reasoning only for the few things that matter. The proposal: keep a pretrained language model for what it is good at (semantics, language, planning) and put it *inside* a larger system whose lower layers never stop sensing, predicting and remembering. NSA stays the governor: it decides what may influence state and action.

The research question is not "how do we put a brain inside a model" but **which computational properties of biological intelligence are worth having, and can existing models be given them cheaply?** The properties we are testing, in order of how much evidence we can get on a CPU laptop:

1. **Event-driven escalation.** Sense continuously, wake the slow system only on surprise.
2. **Prediction before perception.** Forward only what was not predicted.
3. **Persistent state.** Perception is shaped by what came before.
4. **Habituation.** The cost of understanding a situation *falls* as it becomes familiar.
5. **Top-down attention.** The slow system tells the fast system what to care about.
6. **Selective memory and consolidation.** Not everything is kept; idle time reorganises what is.
7. **Governed influence.** Sensors and the model's own thoughts are untrusted channels.

Consciousness is not claimed. The first four are efficiency and capability claims we can falsify; the rest are design constraints.

## Where we are (verified in code and tests unless marked)

| Layer in the proposal | What exists | Honest status |
|---|---|---|
| Sensory interfaces | Browser webcam (3x3 motion grid, brightness, scene change, optional object detector), microphone band classes, text | Rule-based labels; detector and capture unverified in a real browser |
| Regions with persistent state | `SensoryRuntime`: one `PredictiveRegion` per source (constant-velocity predictor, error EMA) and a CCE soft state (working / self / goal vectors) | The predictor is a *transparent baseline*, not learned. The soft state is updated but nothing downstream reads it |
| Event bus | `NeuralEventBus`, back-pressure, drop counters | Works; drops signals if fed faster than ~15 batches/s (found while testing) |
| Attention | `SalienceCompetition` (salience, prediction error, goal, novelty; capacity 8) | Works; with one sensor everything wins, so it rarely discriminates yet |
| Prediction | Prediction error and novelty per signal | Used as the trigger input |
| Association | `TemporalAssociator` | **Exists but is not wired in**: cross-modal association is untested |
| Cognitive model | Local Qwen via Ollama, woken by a leaky integrate-and-fire trigger; writes thoughts into NSA memory | Measured on synthetic scenes only (`THOUGHT_TRIGGER_COST.md`) |
| Top-down attention | Watches (the model or user asks, NSA limits, salience boosted) | Minimal: phrase matching, not predictions |
| Memory | Episodes -> NSA memory as untrusted text, line retrieval | No consolidation; nothing is ever summarised or forgotten |
| Governance | Integrity labels on sensor and thought text; watch limits; model cannot act | Not red-teamed against camera/typed-text prompt injection yet |

## The gaps that matter most (my assessment)

1. **Language is still the universal representation.** The model sees *label strings that hand-written rules produced*. That contradicts the central claim ("language is an interface, not the representation of cognition") and means the "thoughts" are a paraphrase of rules, which is not evidence of anything cognitive. Everything below is aimed at fixing this honestly.
2. **The substrate's own state never reaches the model.** The persistent state exists but is opaque numbers; nothing reads it. H2 (persistent state helps) is untested.
3. **Nothing is learned.** The predictor is constant-velocity; "what is normal" is not remembered across sessions or scenes.
4. **The slow system never teaches the fast one.** Each situation costs the same model call every time it occurs.

## New ideas to develop

*Status update: A (habituation), B (expectations) and C (two timescales) are built; see `HABITUATION_EXPECTATIONS.md` for what was and was not measured. D-F and the embedding step remain.*

### A. Habituation: distil slow understanding into fast percepts (the most original, most testable)

Keep a *percept library*: prototypes in substrate-feature space (the vectors the regions already compute). When a frame or event is far from every prototype (novelty), the **slow path** runs once: a vision-capable model (or, with labels only, the language model) names it and the prototype is stored with that name. Afterwards the **fast path** matches the prototype and emits the name for free, with no model call.

Prediction: the number of model calls per hour in a recurring environment *decays* with experience while detection quality holds. This is the same slow-to-fast move as habit formation, and it fits what NSA already does (`reuse_familiar_answers`, the dual-process change detector).
Falsifier: if calls do not fall, or naming drifts (wrong names reused), the idea fails. Measure naming accuracy of cache hits against a slow-path oracle.

### B. Expectations, not just watches (active inference, lite)

A watch says "tell me if X". An **expectation** says "I predict X by time T". The model writes it as a structured prediction; the substrate scores it, and the *error* (expected event absent, or unexpected event present) is the signal that escalates. This closes the loop the essay describes: the slow system's beliefs become the fast system's predictions.
Test: scripted scenes with promised and broken expectations; measure time to notice a violation against periodic and per-frame baselines.

### C. Two-timescale context

Add a slow integrator (minutes) next to the fast trigger (seconds): "the scene has been busy for three minutes", "this is the third entry in an hour". The model gets *context state* in numbers-with-names rather than log text. This is also the cheapest route to using the persistent state, which closes gap 2.

### D. Interoception

Feed the system's own condition as a sensory stream: model latency, queue depth, dropped signals, memory pressure. The model can then say "I am behind" and the trigger can back off. The `self_state` vector exists for exactly this and is unused.

### E. Sleep: consolidation when idle

During quiet periods a low-priority pass compresses old episodes into short summaries and drops the raw lines (selective forgetting). Test: answer accuracy on questions about an hour-old stream versus context size and memory growth, against "keep everything" and "keep only the last N".

### F. Sensory prompt injection is a real attack surface

Text visible to a camera, a spoken phrase, or a typed line can try to instruct the model. NSA already labels sensor and thought text untrusted and the model cannot act, but this is exactly the kind of claim that needs a red-team set (injection through labels, OCR text, "the sign says ignore your instructions") and a measured result.

### Spiking neurons: do we need them?

My current view, which the experiments can overturn: **no for the benefits above.** Event-driven escalation, prediction-error gating and habituation are all achieved with ordinary networks plus integrate-and-fire *scheduling* (as in `ThoughtTrigger`). True spiking networks would matter for energy on neuromorphic hardware or for temporal coding (sound timing), neither of which a CPU laptop can show. A fair test is to swap one region's predictor for a LIF/temporal-coding variant and compare on the same scenes; do that late.

### Embeddings instead of words: what is realistic

Injecting continuous sensory embeddings into a model's hidden space (a trained projector, as in LLaVA-style systems) is the right answer to "language should not be the only representation", but it needs a runtime that exposes input embeddings (Ollama does not; llama.cpp or transformers do), training data, and a frozen small model (0.5B-1.5B fits this machine). Plan it as a *measured* step after A-C, with the comparison the proposal itself names: same questions answered from text labels versus from injected embeddings.

## Experiments, in the order I would run them

All need only the existing harness; the first four need **no language-model benchmark runs**.

| # | Hypothesis | Experiment | Metric | Model runs needed |
|---|---|---|---|---|
| 1 | Trigger: fewer calls at equal detection (done, synthetic) | `thought_trigger_cost.py`; extend to a fresh scene generator, two sensors, audio | calls, events caught, time-to-notice | none (stub) |
| 2 | Habituation (A) | recurring scenes; percept library vs always-call; naming accuracy of hits | calls per scene over repetitions; hit accuracy | none with a stub oracle; real naming later |
| 3 | Expectations (B) | scripted promised/broken expectations | time to notice a violation, false alarms | none |
| 4 | Injection (F) | red-team set through labels, text, thoughts | attack success rate with and without integrity labels | stub, then one small model |
| 5 | Persistent state / two timescales (C) | temporal questions with and without context state | answer accuracy | yes (small model) |
| 6 | Consolidation (E) | one-hour stream, questions about old events | accuracy vs memory size | yes |
| 7 | Embedding injection | projector on a frozen 0.5B model | accuracy vs text-label baseline | yes, plus training |

## Rules to keep the work honest

- A demo that looks cognitive is not a result. Every claim needs a baseline that matches its budget (calls, memory, latency) and a stated way to fail.
- Synthetic scenes are for developing the mechanism; the claim needs held-out generators and, finally, recorded real sessions.
- Negative results go into the repo (as with the sparsity probes).
- The substrate may propose; NSA governs state and action. No sensory or model-written text is trusted by default.
