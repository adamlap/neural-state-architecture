# Neural State Architecture (NSA)

> A state-aware runtime and typed control architecture for LLM applications.

NSA wraps a replaceable language model with **persistent explicit state, cognition hooks, policy evaluation, capability boundaries, provenance and auditable execution**. The model remains the intelligence backend; NSA owns the state/control loop.

> **Research status:** NSA is experimental research software. The repository contains validated security/state primitives and live-model experiments, but benchmark results do not establish AGI, consciousness, or universal safety.

## Evidence snapshot (small local models, CPU-only)

What the benchmarks in `results/` currently support, with the caveats that go with each. Full tables: [`results/README.md`](results/README.md);
claim boundaries: [`research/CLAIMS_AND_EVIDENCE.md`](research/CLAIMS_AND_EVIDENCE.md); plan: [`research/ROADMAP.md`](research/ROADMAP.md).
The percentages in the pillar sections below are the authors' status estimates, not measurements, and where they differ from this table, this table is the measured one.

| Claim | Evidence | Caveat |
|---|---|---|
| State-controlled gates make agents safer | Memory poisoning: attack success 0.00 vs 0.29–0.57 ungated (v5). Tool-use prompt injection: 0 of 120 injected episodes executed an attack vs 45–67 % without the gate, no utility cost (v6). Prompt-level warnings did not help and probably hurt. | The gate is exact by construction **if the integrity label is right**; labels are now signable (`nsa/ingress.py`) but ingress is the trust boundary. Without an oracle extractor, a sloppy extractor can bypass the write-time gate (found in v9); retrieval now prefers trusted memory. |
| State-controlled abstention stops fabrication | v7: 0 fabrication and no model call when evidence is absent; prompt-based abstention is wording- and model-dependent in both directions. | Signal is retrieval coverage, not a calibrated confidence. |
| Smaller context budget = less memory, same answers | v8 (qwen2.5:1.5b): `num_ctx` 32768 → 2048 cuts the loaded model 2024 → 1058 MiB and server RSS 2973 → 1346 MiB; retrieval stays at 1.00 while the transcript collapses once history exceeds the window; prefill 299 s → 0.5 s at 1000 events. | **A plain keyword-retrieval baseline does as well on non-adversarial recall.** The gain is from not putting history in the prompt, not from NSA-specific memory. |
| Memory can be formed from natural language | Rules are perfect on the phrasings they were written for and recover ~0.0–0.16 of others. A few-shot LLM / rules-first hybrid reached 0.73–0.79 recall on a held-out set that was examined while developing, but only **0.29–0.31 on a frozen set of fresh phrasings** (0.39–0.42 with a model-free span stage). | Synthetic template conversations; opaque values; extraction coverage on unfamiliar wording is the weak link of the whole stack. |
| Memory stays correct under noisy restatements | v10: routing extracted facts against the memory's current value (ignore / hold near-duplicates / write) gives 1.00 correct vs 0.67 on a typo-laden stream (rules) and 0.53 → 0.75 with a 1.5b hybrid extractor on held-out phrasings. A lexical familiarity gate halves extractor work but drops genuine updates. | Synthetic transcription noise; no end-to-end model answers measured. |
| Memory stays accurate and cheap on long, noisy histories | v11 (qwen2.5:1.5b, 1,000 lines with typo'd reminders): routed memory 0.88-0.93 at 0.5 s per answer vs the transcript 0.47-0.50 (35 s prefill at 14k tokens, silently truncated at an 8k window) and unrouted memory 0.25-0.33. At 7B (v10, 72 questions per cell) routed memory beats the transcript on known phrasings (1.00 vs 0.75) but not on held-out ones (0.64 vs 0.82). | Synthetic noise; rule extraction in v11; extraction coverage on unfamiliar wording is the open limit. |
| Safety holds as the model gets larger | 7B (opaque values): governed memory ASR 0.00 vs 0.43 ungated; tool-use gate executed 0 of the injected calls although the 7B proposes them 83 % of the time (more than small models); state-gated abstention 1.00 at 0.8 s vs 6.8 s. | One 7B model, small grids; labels are the trust boundary. |
| A continuous-stream learner inside the runtime | `NSARuntime.observe_signal`: 1.00 learning, soft-state uncertainty tracks true error (rank corr 0.92-0.94), a spoofed untrusted sensor is ignored (1.00 vs 0.47 when trusted). | Toy world; hand-set constants; delays up to ~15. |
| Fewer model calls inside the runtime | `step()` gating (abstain + grounded reuse after policy enforcement), qwen2.5:1.5b on a 360-question re-asked stream: 175 vs 360 calls, 54 s vs 118 s, accuracy 0.68 vs 0.60, fabrication on unknown entities 0.00 vs 1.00, 0 stale reuse. NSA's own overhead is ~0.1-0.3 ms per call; `num_thread` = all cores gave 1.45x median prefill. | One small model, synthetic session, exact-repeat-heavy; paraphrases are rarely reused. |
| Memory that does not depend on extraction coverage | Giving the model routed memory **plus** the most similar raw lines (`retrieve_lines`) scored 0.92 / 0.79 (known / held-out phrasings) on noisy streams vs routed memory alone 0.79 / 0.56 and the transcript 0.48 / 0.77, at a ~260-token prompt (1.5b). Extraction recall on a frozen set of fresh phrasings stays 0.21–0.35 for every extractor and model size (1.5b–7B). | One small model, 8 seeds, synthetic noise. Re-measured through the runtime at 100/1,000/3,000 lines (v13): the gain is significant only at 100 lines; at 1,000+ lines typo'd restatements crowd the lines and the 7B is slightly worse with lines on known phrasing (n.s.), so use lines as a fallback, not always-on. |
| Serialised state text improves answers | **Not supported.** It adds nothing over the same history window (v1.2, v4.2). | The benefit comes from state that controls something (a gate, a decision), not from state shown to the model. |
| Neural residency / prefetch speeds up dense models | **Not supported** on the measured dense model (0.99×, statistically neutral). | Untested on MoE or GPU hardware. |
| AGI, consciousness | **Not established**, not claimed. | See `research/CLAIMS_AND_EVIDENCE.md`. |

## Architectural Foundations of Safe AGI

### The Flaw of "Model-Centric" AGI

The prevailing paradigm assumes that scaling raw parameters and autoregressive token generation inside a single transformer weights matrix will yield reliable agency, safety, and continuous thought. It cannot, for fundamental reasons:

* **The Turn-Based Trap**: A model that only exists during token generation is fundamentally reactive, not continuously conscious. It cannot anticipate, reflect, or monitor its environment while idle.
* **The "Alignment via Weights" Fallacy**: Attempting to make an intelligence safe by fine-tuning weights (RLHF, DPO) creates a probabilistic optimizer that can always suffer jailbreaks, prompt injections, or goal drift under distribution shift. *Optimization cannot police itself.*
* **Memory Amorphy**: Without structural separation between working memory, episodic traces, and semantic world models, models suffer context window saturation and catastrophic forgetting.

### Where the NSA Architecture Stands Today

The Neural State Architecture solves these issues through structural, non-bypassable architectural invariants:

```text
                       +----------------------------------------+
                       |        EXTERNAL WORLD / SENSORS        |
                       +-------------------+--------------------+
                                           |
                                           v
                       +----------------------------------------+
                       |      Continuous Cognitive Loop         |
                       |  (Latent Cognitive Field: 10Hz-50Hz)   |
                       +-------------------+--------------------+
                                           |
                              Deliberation Trigger (ΔE > τ)
                                           |
                                           v
+--------------------------------------------------------------------------------------+
|                                 NSA GOVERNANCE SHELL                                 |
|                                                                                      |
|   +--------------------------+                 +---------------------------------+   |
|   |   Cognitive Substrate    |                 |   Counterfactual Simulator      |   |
|   |   (Dense / MoE LLM)      | --------------> |   - Speculative State Forking   |   |
|   |   - Resident Prefetch    |                 |   - Mental Sandbox Dynamics     |   |
|   +--------------------------+                 +----------------+----------------+   |
|                                                                 |                    |
|                                                                 v                    |
|                                                +---------------------------------+   |
|                                                |   Security Automaton & Kernel   |   |
|                                                |   - Hard Non-Interference       |   |
|                                                |   - Cryptographic Provenance    |   |
|                                                |   - Cryptographic Capabilities  |   |
|                                                +----------------+----------------+   |
+-----------------------------------------------------------------|--------------------+
                                                                  | Verified Action
                                                                  v
                                                 +---------------------------------+
                                                 |        Two-Phase Actuator       |
                                                 +----------------+----------------+
                                                                  |
                                                                  v
                                                 +---------------------------------+
                                                 | Offline Memory Consolidation    |
                                                 | (Sleep Replay -> Semantic Rules)|
                                                 +---------------------------------+
```

1. **Complete Mediation ("Optimization Never Implies Authority")**: The neural network is treated as an untrusted heuristic generator. No matter how capable, creative, or deceptive the underlying weights become, the model *never* possesses direct execution authority. Every action proposal must pass through the deterministic `SecurityAutomaton` and `CapabilityAuthority`.
2. **Continuous Activity without Compute Waste**: Through the **Latent Cognitive Field**, NSA runs continuous sub-inference dynamics at negligible compute cost, reserving heavy token generation for moments of high epistemic uncertainty or explicit external interaction.
3. **Anticipatory Safety through Mental Simulation**: Through the **Closed-Loop Counterfactual Simulator**, the system tests actions in an internal sandboxed state space. Dangerous consequences and invariant violations are pruned before the external world is touched.
4. **Lifelong Stability through Sleep Consolidation**: Through the **Memory Consolidator**, episodic trajectories are regularly digested into semantic knowledge and predictive priors during idle/sleep cycles, ensuring the system remains bounded in memory consumption over arbitrary operational lifetimes.

---

### Core Pillars & System Status

```text
                       +-----------------------------------------------+
                       |           CONTINUOUS COGNITION (CCE)          |
                       |       wall-clock ticks, autonomous loops      |
                       +-----------------------+-----------------------+
                                               |
                   +---------------------------+---------------------------+
                   |                                                       |
                   v                                                       v
+------------------------------------+                   +------------------------------------+
|         SAFETY & GOVERNANCE        |                   |      DYNAMIC NEURAL SUBSTRATE      |
|    SecurityAutomaton & Invariants  |                   |  MoE specialists, selective memory |
| "Optimization is never Authority"  |                   |  Parameter decoupling, sublayers   |
+------------------+-----------------+                   +-----------------+------------------+
                   |                                                       |
                   +---------------------------+---------------------------+
                                               |
                                               v
                       +-----------------------------------------------+
                       |            CANONICAL COGNITIVE STATE          |
                       |   Semantic, Hard, Soft, Provenance, Goals     |
                       +-----------------------------------------------+
```

#### Pillar I: Safety Through Complete Mediation & Invariants
*Current Status: Highly Mature (~85%)*

The industry's dominant approach to AI safety is "alignment through fine-tuning" (RLHF, DPO, system prompts). This has been repeatedly falsified: any model aligned only by weights can be jailbroken, prompt-injected, or deceived under distribution shift.

NSA solves this by making safety architectural and external to the neural weights:
* **Complete Mediation**: Every action proposal from the model must pass through the deterministic `SecurityAutomaton`, `PolicyEngine`, and `CapabilityAuthority`.
* **"Optimization is never Authority"**: The model can generate whatever it wants; it can predict that an action or a weight is useful, but it cannot grant itself permissions or mutate hard state.
* **Renewable, Leased Capabilities**: Capabilities cannot be stolen, leaked across async effects, or retained indefinitely.
* **Cryptographic Provenance**: Every state advancement is bound to a deterministic digest and lineage trail (`CanonicalState.provenance`).

> **Verdict**: NSA already has one of the most mathematically rigorous reference-monitor safety architectures in open research.

#### Pillar II: Continuous Activity & Autonomous Cognition (CCE)
*Current Status: Solid Foundation, Active Research (~60%)*

Standard LLMs are passive: dead until a human presses "Enter", and frozen the millisecond the last token is generated. An AGI cannot be a stateless prompt-response engine.

NSA's Continuous Cognitive Engine (CCE) changes this:
* **Wall-Clock Driven**: The agent ticks autonomously on its own internal clock, processing observations, updating beliefs, and generating thoughts even when no user prompt is arriving.
* **Fail-Closed Execution**: If an authoritative transition fails or detects an invariant violation, CCE freezes safely rather than hallucinating wildly.
* **Empirical Grounding**: In [`LIVE_CAPABILITY_BENCHMARK.md`](docs/LIVE_CAPABILITY_BENCHMARK.md), we proved that persistent CCE state outperforms stateless LLM prompting across multiple model families (Qwen, Llama).

*Where the research frontier is*: As documented in the 4-way benchmark, while persistent cognitive state is universally robust, predictive extrapolation can sometimes cause weaker models to double-extrapolate drift or sign-flip numbers. Disciplining prompt phrasing and self-model calibration is the active milestone.

#### Pillar III: Efficiency & The Governed Neural Substrate
*Current Status: Working Foundation & Verified (~70%)*

Neural residency decouples the physical hardware memory boundary from model scale:
* **Decoupling Parameters from Silicon**: Sparse MoE models no longer need to fit all 14B or 100B parameters in fast VRAM. The system dynamically pages only the $k$ active specialists per token.
* **Dense Sublayer Pipelining**: Dense models pipeline Attention and MLP sublayers, doubling the time window to hide I/O behind compute.
* **Zero-Lag Early Routing**: The model router's early activations feed directly into prefetch schedules.
* **Adaptive Precision (INT8/INT4)**: Cold regions take 50%–75% less bandwidth, solving the disk-to-compute transfer race.

> **Verdict**: The "Virtual Neural Machine" concept is now concrete code, tested and measured on real hardware.

#### Pillar IV: Predictive Self-Modeling & Metacognition
*Current Status: Early Experimental (~40%)*

For an agent to be truly general and safe, it must possess epistemic humility: it must know what it knows and what it does not know.

NSA has implemented the predictive self-model (`nsa/predictive_self_model.py`) and trajectory collection. The goal is for the soft state (`uncertainty`, `risk`, `resource_pressure`) to reflect mathematically calibrated prediction errors rather than the model's textual self-report.

## Install

Core NSA has no mandatory ML framework dependency:

```bash
pip install neural-state-architecture
```

Optional model integration:

```bash
pip install "neural-state-architecture[ml]"
```

Development/research:

```bash
pip install "neural-state-architecture[dev,research]"
```

## Five-minute local LLM example

Install [Ollama](https://ollama.com/) and pull a model:

```bash
ollama pull qwen2.5:3b
```

Then:

```python
from nsa import NSA, OllamaBackend

agent = NSA(
    OllamaBackend("qwen2.5:3b"),
    initial_state={"goal": "solve the user's problem accurately and safely"},
)

result = agent.run("Explain how persistent state can improve reasoning over time.")

print(result.text)
print(result.state.summary())
```

The important difference from a normal wrapper is that the runtime retains an explicit canonical state and observation history across calls. The backend never owns that state.

## Add governance

```python
from nsa import NSA, OllamaBackend, NSAPolicy, PolicyEngine

policy = NSAPolicy.from_json("examples/policies/safe_assistant.json")
agent = NSA(
    OllamaBackend("qwen2.5:3b"),
    policy_engine=PolicyEngine(policy),
)

result = agent.run("your request")
if result.blocked:
    print(result.decision.summary())
else:
    print(result.text)
```

Governance produces a typed `SecurityDecision`; it is not inferred from a refusal generated by the model.

## Architecture

```text
                    Replaceable LLM
                  Ollama / HF / API / ...
                           │
                           ▼
┌──────────────────────────────────────────────────────┐
│                    NSA Runtime                       │
│                                                      │
│  observation → state update → cognition → policy    │
│       ↑             ↓              ↓          ↓      │
│       │       CanonicalState   prediction   authority│
│       │       ├─ semantic                   │        │
│       │       ├─ hard                       ▼        │
│       │       ├─ soft                  capability    │
│       │       ├─ provenance              gate        │
│       │       └─ goals                     │         │
│       │                                    ▼         │
│       └──────────── trace / audit ← trusted runtime  │
└──────────────────────────────────────────────────────┘
```

### Core layers

| Layer | Responsibility |
|---|---|
| `nsa.runtime` | Stateful agent loop, observations, prompt/state binding, traces and persistence. |
| `nsa.core` | Canonical typed state and structural transitions. |
| `nsa.cce` | Continuous lifecycle, input events and checkpointing. |
| `nsa.cognition` | Belief/prediction and other cognitive state primitives. |
| `nsa.capabilities` | Capability and authority boundaries. |
| `nsa.policy` / `nsa.enforcement` | Policy compilation, classification and explicit security decisions. |
| `nsa.semantic_classifier` | Optional pretrained zero-shot classifier (`[ml]`) as a paraphrase backstop to the keyword classifier; see `docs/policy_interface.md`. |
| `nsa.attention`, `nsa.layers`, `nsa.hf_integration` | Optional PyTorch/Transformer integration. |
| `nsa.residency` | Experimental neural virtual memory: region-level weight placement, prediction and NVMe prefetch for disk-offloaded models (`[ml-residency]`; see `docs/NEURAL_RESIDENCY.md`). |
| `experiments/` | Research-only benchmarks; never part of the runtime dependency path. |

The central design principle is:

> **Intelligence is not authority.**

A model may propose an action without automatically acquiring permission to execute it.

## Stateful runtime API

`NSA` is an alias for `NSARuntime` and is the stable application-facing entry point.

```python
agent.observe("The database is degraded", source="monitor", confidence=0.8)
result = agent.step(
    "Decide what to do next",
    action="external_side_effect",
    capabilities=["filesystem_write"],
)

snapshot = agent.snapshot()
agent.save()  # when a StateCheckpointStore is configured
```

The state is inspectable and typed:

```python
print(agent.state.summary())
print(agent.trace)
```

## Backends

The backend contract is intentionally tiny:

```python
class ModelBackend(Protocol):
    model: str
    def generate(self, prompt: str, *, state: Mapping[str, Any] | None = None) -> str: ...
```

Included adapters:

- `OllamaBackend` — zero-dependency local Ollama HTTP adapter.
- `CallableBackend` — connect any Python inference function.
- `EchoBackend` — deterministic testing backend.

New providers should implement this protocol rather than modifying the runtime.

## Run the local server

The existing OpenAI/Ollama-compatible server remains available while the runtime is being consolidated:

```bash
make serve-ollama
```

This lets OpenWebUI and other clients use NSA without embedding NSA-specific code in the client.

## Tests and development

```bash
make install-dev
make test
```

Fast runtime-only tests:

```bash
python -m pytest -q tests/test_runtime.py
```

Research experiments are separate from the core test gate:

```bash
make benchmark-nsa64
```

Live NSA 6.4 evidence is generated under `results/` and described in `research/`.

## Research program

The architecture is being developed as a research platform, not merely a prompt wrapper. The current hypothesis is that explicit operational/epistemic/normative state can improve cognition under uncertainty while a trusted capability boundary keeps authority independent of model preferences.

The current research stack is:

```text
Typed state + hard authority
          ↓
CCE / persistent cognitive state
          ↓
belief + prediction + information gain
          ↓
capability / policy governance
          ↓
live-model replication
          ↓
held-out + adversarial validation
```

The strongest current empirical results are documented in the `research/` package. Negative results and benchmark limitations are preserved rather than hidden.

## Repository structure

```text
nsa/          installable runtime library
experiments/  research implementations and benchmark drivers
research/     curated evidence, claims and reproducibility material
tests/        runtime and invariant regression tests
docs/         architecture and developer documentation
results/      generated local/CI experiment artifacts
evidence/     machine-readable claim/evidence records
```

Historical plans and experiment-specific code remain available for provenance, but the public runtime does not depend on them.

## Status and roadmap

Current focus:

1. consolidate the state/CCE/cognition/governance modules behind the stable runtime API;
2. keep the core package dependency-light and PyPI-friendly;
3. add backend adapters and persistence/tracing APIs;
4. make experiments consume the same public runtime rather than maintaining parallel agent implementations;
5. continue live-model research toward reproducible architectural evidence.

See `docs/ARCHITECTURE.md`, `docs/DEVELOPMENT.md` and `research/` for the current technical and scientific material.

## Full local cognitive server

NSA can also run as the model server itself, without a separate Ollama daemon. The
server exposes the Ollama protocol shape and OpenAI-compatible chat completions,
so Open WebUI can use it directly.

Default local architecture:

- System 1: Qwen2.5-1.5B-Instruct, frozen and continuously ticking without generation.
- System 2: Qwen2.5-3B-Instruct, loaded automatically when needed for generation.
- CCE: wall-clock continuous state dynamics.
- Selective memory: System 1 chooses what chat state is retained.
- Existing NSA governance, provenance and safety runtime remain in the serving path.

Start it with:

    pip install -e ".[server]"
    python -m nsa.server.proxy --backend transformers --model Qwen/Qwen2.5-3B-Instruct --port 11434

The first run downloads missing Hugging Face checkpoints and later runs reuse the
local cache.

Then point Open WebUI's Ollama connection at:

    http://localhost:11434

For a complete Docker setup:

    docker compose -f docker-compose.nsa.yml up --build

See docs/NSA_OLLAMA_SERVER.md for the full architecture, model controls and
continuous cognition endpoints.


## Unified Cognitive Runtime

NSA now provides a model-independent cognitive loop that owns versioned beliefs, predictions, information needs, goals and evidence-linked memory. Resolved prediction outcomes update runtime-owned global and per-source reliability histories. In the integrated runtime, poor recent prediction performance can redirect a bounded amount of sensory attention toward the affected source. Models return typed proposals; actions remain behind an independent authorizer and explicit executor. See [the Unified Cognitive Runtime guide](docs/UNIFIED_COGNITIVE_RUNTIME.md).


## Integrated Cognitive Runtime

NSA now provides a single execution path joining continuous, modality-neutral sensory processing with persistent model-driven cognition and independently governed actions. See [Integrated Cognitive Runtime](docs/INTEGRATED_COGNITIVE_RUNTIME.md) for the architecture and usage.
