# Neural State Architecture (NSA)

Adam Lapworth's Neural State Architecture is a governed runtime for AI
applications. It is not Native Sparse Attention or null-space adaptation.

NSA wraps a replaceable language model with **persistent explicit state, allocation of cognitive effort, policy evaluation, capability boundaries, provenance and auditable execution**. The model proposes; NSA owns the state, the control loop and authority. Direction and priorities: [`PLAN.md`](PLAN.md).

> **Research status:** NSA is experimental research software. The repository contains validated security/state primitives and live-model experiments, but benchmark results do not establish AGI, consciousness, or universal safety.

## Guide: NSA as an OpenAI-compatible API

NSA sits between your code and a model. The model is served by any
OpenAI-compatible provider; the default is a local [Ollama](https://ollama.com/).

### 1. Install

You need Python 3.10 or later. From the checkout root, in a virtual environment:

```bash
pip install -e ".[api]"
ollama pull qwen2.5:3b
```

### 2. Call it from Python

```python
from nsa.api import OpenAI

client = OpenAI()
reply = client.chat.completions.create(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(reply.choices[0].message.content)
print(reply.model_extra["nsa"])  # what NSA did with this request
```

This is the `openai` SDK's own class, with `AsyncOpenAI` beside it. No server is
needed. To use another provider, set `base_url` and `api_key` as usual:

```python
client = OpenAI(base_url="https://api.example.com/v1", api_key="...")
```

### 3. Or run a server

```bash
nsa serve --model qwen2.5:3b
```

It listens on `http://127.0.0.1:11435` with OpenAI routes under `/v1` and Ollama
chat routes under `/api`. Use `nsa` as the model name:

```bash
curl http://127.0.0.1:11435/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "nsa", "messages": [{"role": "user", "content": "Hello"}]}'
```

Only this machine can reach it. Another `--host` also needs `--api-key`, and
there is no TLS. `make binary` packs the server into `dist/nsa.pyz`, which runs
with `python3 dist/nsa.pyz serve` and nothing to install.

### 4. Choose a mode

| Mode | What it does |
|---|---|
| `performance` (default) | Keeps recent turns and recalls matching older ones, within a small budget |
| `intelligence` | Larger budget, saved sessions, optional deeper model, and a second call to check the draft |

```python
client = OpenAI(mode="intelligence", session="user-42", deep_model="qwen2.5:3b")
```

```bash
nsa serve --model qwen2.5:1.5b --mode intelligence --deep-model qwen2.5:3b
```

Pull the deeper model first and check that your machine can hold it, or leave
`deep_model` out.
Sessions are plaintext files under `~/.nsa/sessions`. Without a session id,
nothing is saved.

### 5. Set security

Security is on by default with the automatic policy.

```python
OpenAI()                                     # automatic policy
OpenAI(policy="policies/strict.json")        # your own policy file
OpenAI(security=False)                       # no checks
```

```bash
nsa serve --model qwen2.5:3b --policy policies/strict.json
nsa serve --model qwen2.5:3b --security off
```

A policy file lists prohibited phrases and tools. This one forbids one tool and
one phrase:

```json
{
  "name": "mine",
  "prohibited": [{"category": "secrets", "mode": "deny", "patterns": ["print the api key"]}],
  "restricted_actions": ["delete_file"]
}
```

Your own policy file replaces the automatic one, and the tool check below is
then off unless you set `tool_gate=True` (`--tool-gate on`).

With the automatic policy, once a tool has returned output, only tools named
like `get_…`, `read_…` or `search_…` can be called. This stops instructions
hidden in that output from changing things, and it also stops an agent that
looks something up and then sends it. Allow such tools by name:

```python
OpenAI(safe_tools=["send_report"])
```

```bash
nsa serve --model qwen2.5:3b --safe-tool send_report
```

### 6. Use an agent framework

LangGraph or LangChain, without a server (`pip install langchain-openai`):

```python
from langchain_openai import ChatOpenAI
from nsa.api import async_http_client, http_client

llm = ChatOpenAI(model="qwen2.5:3b", api_key="unused",
                 http_client=http_client(), http_async_client=async_http_client())
```

Google ADK, with the server running (`pip install google-adk litellm`):

```python
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

agent = LlmAgent(
    name="assistant",
    model=LiteLlm(model="openai/nsa", api_base="http://127.0.0.1:11435/v1", api_key="unused"),
)
```

### Know before you rely on it

- Text checks match listed phrases. A paraphrase gets through.
- With security on, a streamed reply arrives in one piece, after it is checked.
- Neither mode's effect on answer quality or speed has been measured yet.
- `/v1/responses` is not served. Use chat completions.

All settings and limits: [docs/API.md](docs/API.md).

## Run a governed action

From the checkout root, activate a Python 3.10 or later virtual environment.
Install this checkout to get `nsa-local`, then run the same read-only request
with and without an operator grant. You don't need a model download.

```bash
python -m pip install -e .
nsa-local
nsa-local --deny
```

The offline selector always requests disk space. The first run prints a real
reading and `allowed=True`. The second prints `allowed=False` and exits with
status `3` without a reading. To try a restart, choose an unused path in a
private, trusted directory. Run these commands separately because the first
exits with `3` by design:

```bash
nsa-local --deny --save "$HOME/.nsa/system-check.json"
nsa-local --resume "$HOME/.nsa/system-check.json"
```

Each command gets one cycle. The first saves a `budget_exhausted` goal. The
second grants both read tools afresh, prints the disk reading, updates the
file to `completed`, and exits with `0`. You can't resume it again. Keep
secrets out of the plaintext file. See [governed resume](docs/PERSISTENT_COGNITION.md#governed-resume)
for exit statuses, recovery, and the Python API.

To replace the selector with a local model, start Ollama and run:

```bash
ollama pull qwen2.5:3b
nsa-local --model qwen2.5:3b --task "Which Python version is installed?"
```

In the [local command](nsa/cli/local.py), `ActionChoiceModel` sends
the task and public menu labels to the backend. It accepts one listed ID or
abstains. The application supplies the functions and fixed arguments.
`GovernedCognitiveRuntime.local()` creates a private in-memory monitor with
no grants. `PersistentCognitionRunner` limits the example to one cycle. The
application prints only a tool result, never a model claim of success.

**Limits:** Treat the task and labels as visible to your provider. A model
can still choose the wrong permitted action. Do not grant sensitive operations
on the strength of model selection alone. The local helper is for a trusted
single-user process, not a sandbox or a durable multi-user identity service.
Use a shared [governance kernel](docs/GOVERNANCE_KERNEL.md) and authenticated
sessions for multiple principals. Local restart supports one trusted owner
and one writer, without sharing, geometric recall, or exactly-once execution.

This path needs no custom attention masks, LoRA or weight changes. It checks
actions outside the model. It does not prove that untrusted inputs cannot
influence model output or establish a latency or memory advantage over CaMeL
or other information-flow systems.

## Evidence snapshot (small local models, CPU-only)

What the benchmarks in `results/` currently support, with the caveats that go with each. Full tables: [`results/README.md`](results/README.md);
claim boundaries: [`research/CLAIMS_AND_EVIDENCE.md`](research/CLAIMS_AND_EVIDENCE.md); plan: [`PLAN.md`](PLAN.md).

| Claim | Evidence | Caveat |
|---|---|---|
| Deeper reasoning can be spent where needed | Two fast samples that disagree escalate to the larger model: 85-90% accuracy against 90% for always using it, 35-43% less time with both loaded ([details](experiments/cognitive_allocation/README.md)). Self-reported confidence was useless (always 1.0). | 40 generated questions per seed, two small models, one run each; no saving if models must be reloaded. |
| Unsupported answers can be stopped | With an evidence check, wrong answers on an incident-diagnosis task fell from 21 to 0 in 64 runs; correct answers went from 31 to 33, the rest became "no answer". | Zero by construction when the check is exact and the tool truthful. |
| All allocation together helps on a multi-step task | **Not established**: 45% against 33% for the plain larger model, and 73% for that model with retrieval alone. | 120 held-out generated cases, one task family. |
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

## How it works

```text
observe -> allocate -> think -> check against evidence -> record outcome
            depth, memory, goals, lookups
```

```python
from nsa import (AdaptiveDepthAllocator, CognitiveFocus, InformationSeeker,
                 MemoryRetriever, UnifiedCognitiveRuntime)
```

Memory retrieval, goal focus and averages of the model's own judgements are on by default ([why](docs/DEFAULTS.md)). Every other mechanism is opt-in and described, with its limits, in the
[Unified Cognitive Runtime guide](docs/UNIFIED_COGNITIVE_RUNTIME.md). Two
invariants hold throughout:

* **Intelligence is not authority.** Actions pass an independent authorizer; by default all are denied.
* **Models do not grade themselves.** A proposal cannot write the decision ledger, prediction calibration or memory validation status.

The [Integrated Cognitive Runtime](docs/INTEGRATED_COGNITIVE_RUNTIME.md) feeds it from continuous sensory input. NSA is research software: it is not AGI, and nothing here is evidence of consciousness.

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

Native Windows, including AMD graphics: [docs/WINDOWS.md](docs/WINDOWS.md).

## Legacy text-generation API

The following `NSA` examples use the older runtime. Its policy checks are
not the reference monitor used by the governed quickstart above.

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

## Add a policy to the legacy API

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

Next: an evaluation large enough to tell whether allocation helps, then a single
allocator that learns from its record, then one cognitive path instead of
several. See [`PLAN.md`](PLAN.md). All documents are indexed in [`docs/README.md`](docs/README.md).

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
