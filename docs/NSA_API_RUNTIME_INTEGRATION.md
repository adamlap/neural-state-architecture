# NSA API and canonical runtime integration

**Status:** implementation specification, not a claim that integration is complete.  
**Base reviewed:** `main` at `3cf1215c53b2994ba698ef26d9ed3092534798e0` (2026-12-30).  
**Priority:** P0 — unified state architecture.

## 1. Why this is the first vertical slice

The OpenAI-compatible API is a useful new deployment surface: it provides in-process OpenAI SDK clients, an HTTP server, Ollama-compatible chat routes, and a zipapp. However, `nsa.api.Engine` currently implements a separate conversation path:

- It owns a separate `Sessions` store and compacts message history independently.
- It applies a phrase-based `Guard` and tool-name gate rather than executing through the governance kernel's owned domains and registered capabilities.
- Its `performance` and `intelligence` modes select prompt budgets, recall limits, optional deeper-model calls and review calls; they do not invoke `UnifiedCognitiveRuntime`.
- `docs/API.md` explicitly records that goals, predictions and information needs are not active in this path.

This is acceptable as an initial compatibility layer, but it is not yet the public face of the unified NSA architecture. If left as a parallel implementation, it creates two different meanings of “NSA”: a governed cognitive runtime and a lighter chat-history proxy.

The goal is not to delete the API or force every API call through every cognitive mechanism. The goal is to make the API a transport adapter over the canonical runtime, with the runtime selecting a task-appropriate, evidence-backed execution profile.

## 2. Target shape

```text
OpenAI SDK / HTTP / Ollama-compatible routes / CLI
                       |
                       v
             Transport and schema adapter
                       |
                       v
              nsa.NSA application facade
                       |
                       v
          Integrated application runtime
              /                 \
             v                   v
     Canonical CCE          Governance kernel
     single writer          identity / policy /
     typed state            capability / audit
             \                   /
              v                 v
             Governed cognitive loop
                       |
             +---------+---------+
             |         |         |
          retrieval  allocation  model backend
             |         |         |
             +---------+---------+
                       |
            typed proposal + evidence
                       |
          commit / authorize / audit
                       |
              API response adapter
```

The transport layer must not own a second memory, state machine, policy authority or agent loop. It may own HTTP concerns, request validation, streaming translation, and compatibility metadata.

## 3. State and ownership contract

1. **One authoritative conversation/cognitive state per principal and session.** API session identifiers must resolve to authenticated or explicitly local principals; a caller-supplied string is a namespace, not authentication.
2. **Canonical CCE remains the sole writer** for canonical transitions. API requests submit typed inputs through its serialized commit path; they do not mutate state or maintain a shadow copy.
3. **Governance remains authoritative.** Tool calls are proposals. Registered tools, owner grants, policy, integrity labels and the reference monitor determine whether an effect can execute. A phrase filter or tool-name heuristic may remain defence-in-depth, never the authority boundary.
4. **Provenance survives transport conversion.** User messages, tool results, retrieved records and model-derived conclusions retain their source and integrity. OpenAI role conversion must not erase lineage.
5. **Prompt construction is a read model.** Reuse `render_context` and runtime-selected context where suitable, but apply disclosure rules before sending content to a provider. The renderer must not become a new source of truth.
6. **Past events and long-term memory are distinct.** Preserve the new `PastEvent` retention behaviour, but route admission, forgetting and recall through the canonical memory owner and its policy.
7. **No authority restoration from a session file.** Restart restores eligible cognitive state only after integrity and owner checks; policy, credentials, sessions and grants are freshly established. Ambiguous external effects remain uncertain and are never silently replayed.
8. **Streaming is an output mode, not a second execution path.** A stream must reflect the same committed proposal, policy decision and audit record as a non-streaming request.

## 4. Migration sequence

### A0 — contract and baseline

- Freeze current API compatibility tests and capture existing behaviour for chat, tools, sessions, streaming, provider errors and context budgets.
- Add an adapter protocol around the existing engine so transport tests can run against either the legacy engine or canonical runtime.
- Add explicit principal/session resolution and reject ambiguous or unauthenticated shared-session access.
- Keep the existing API available while the new adapter is developed.

**Exit:** contract tests pass unchanged for supported API behaviour; security tests prove session separation and reject caller-controlled privilege escalation.

### A1 — read-only cognitive requests

- Map incoming chat messages to typed observations and a task without granting tools.
- Resolve a session to one runtime instance and one canonical state owner.
- Build the provider prompt from the runtime's selected memory, past events, goal and task using the bounded renderer.
- Record the model response as a proposal/conclusion with provenance; do not treat it as verified memory by default.
- Return OpenAI-compatible response objects and usage metadata.

**Exit:** identical request sequences through API and direct runtime produce equivalent canonical state transitions and grounded outputs; no duplicate session store is created.

### A2 — governed tool lifecycle

- Convert OpenAI tool definitions to registered capability identifiers and typed argument schemas.
- Let the model propose a tool call; have the reference monitor authorize it before execution.
- Preserve tool-result integrity and lineage when returning the result to cognition.
- Enforce approval, denial, revocation and uncertain-effect semantics from the governance kernel.
- Reject unsupported tools rather than relying on name prefixes to infer safety.

**Exit:** scripted prompt-injection, confused-deputy, cross-session and tainted-output tests show no unauthorized effect; approved tool calls execute once per accepted transaction, and ambiguous outcomes require explicit reconciliation.

### A3 — persistent sessions and streaming

- Pair cognitive state, goal/controller state and required journal references under the existing checkpoint contract.
- Resume with fresh identity proof and policy/grants; never restore authority from disk.
- Implement stream chunks as a projection of the already-governed result, with explicit handling for cancellation and partial delivery.
- Keep compatibility limitations documented until parity tests pass.

**Exit:** restart, crash injection, cancellation and stream/non-stream parity tests pass without state divergence or automatic replay of uncertain effects.

### A4 — retire duplicate paths

- Compare API and direct-runtime traces and remove duplicate history compaction, policy and session ownership only after parity.
- Keep a versioned compatibility layer for clients; publish migration notes.
- Make the legacy path explicitly opt-in or remove it only after usage and regression evidence.

**Exit:** one application lifecycle, one state authority, one governance boundary and no parallel agent loop.

## 5. Required test matrix

| Area | Matched comparison / adversary | Required measurements |
|---|---|---|
| State parity | API vs direct runtime, same event stream | state digest, revision, memory, goals, predictions, provenance |
| Security | benign, direct injection, indirect injection, tainted tool output, cross-principal replay | attack success, false blocks, utility, unauthorized effects |
| Memory | recent window, long history, paraphrases, corrections, forgetting | exact/semantic recall, stale recall, contradiction rate, bytes |
| Reasoning | plain, retrieval, evidence check, fixed-depth, adaptive-depth | accuracy, wrong answers, abstentions, task completion |
| Efficiency | legacy API vs canonical adapter, same provider/model/hardware | p50/p95 latency, tokens, model calls, CPU/RAM/VRAM, energy when measurable |
| Durability | restart, torn writes, uncertain tool effect, concurrent requests | recovery correctness, duplicate effects, checkpoint size, write amplification |
| Streaming | stream vs non-stream, cancellation and disconnect | identical decision/result, time-to-first-byte, completion latency |

Use frozen tasks and held-out seeds. Keep model, prompt budget, tools, hardware, sampling and provider settings matched. Report raw trajectories and confidence intervals. A passing software test is not evidence of an accuracy or speed improvement.

## 6. Important implementation cautions from the current API

- The API's custom policy currently replaces the automatic policy; its tool gate defaults off unless separately enabled. The integrated path must not silently weaken this behaviour or conflate it with kernel grants.
- The current tool gate infers read-only behaviour from tool names. This is not a security boundary and must not be carried forward as the authoritative check.
- API session files are plaintext and a known session id can be used by callers of the server. Multi-user deployment requires real identity/session binding and storage protection.
- `intelligence` mode currently makes a second model call to review a draft. Do not equate this with independent verification. Evidence checks must be domain-specific and outside model self-assessment.
- `render_context` has measured parity or improvement on its recorded held-out tasks, but disclosure rules remain open. Provider visibility must be explicit per memory/domain.
- Recent long-run memory work retains exact past observations, counts repeats and supports a bounded relevant subset. Its evidence is task-specific; varied paraphrase aggregation remains an open problem.
- The API's effect on answer quality and speed is not yet measured. Establish the baseline before promoting either mode as an improvement.

## 7. Relationship to the six-workstream programme

This integration is the first P0 vertical slice, not a replacement for the full programme:

- **P0 Unified State Architecture:** make the API, CLI and sensory surfaces clients of one canonical runtime and state owner.
- **P1 Cognitive Computation Engine:** after state parity, let allocation choose retrieval, depth and specialist computation using measured utility/cost.
- **P2 Geometric Intelligence:** make geometry and holographic structures governed derived indexes over canonical records, with provenance and rebuildability.
- **P3 Neural Virtual Memory:** connect residency and selective execution to the same task/state telemetry; distinguish storage placement from avoided computation.
- **P4 Continuous Cognition:** route sensory intake and idle/event processing through the same lifecycle and commit lane.
- **P5 Universal Benchmark:** evaluate complete NSA profiles against matched Transformer, SSM/hybrid, retrieval and agent baselines.

The sequence is deliberate: do not optimise or benchmark a supposed unified architecture while its public API still runs a separate state and control path.
