# API integration with the governed cognitive runtime

**Status:** migration contract; implementation is not complete.  
**Reviewed main:** `3cf1215c53b2994ba698ef26d9ed3092534798e0` (2026-12-30).

## 1. Architecture that exists today

NSA currently has distinct execution paths. They must not be described as one runtime before the integration is implemented and measured.

- `nsa.governance.ReferenceMonitor` owns identity, state domains, access decisions, provenance and governed tool execution.
- `nsa.runtime.GovernedCognitiveRuntime` places `UnifiedCognitiveRuntime` behind that monitor. It admits observations and memory through the monitor, checks revocation, records model conclusions with lineage, and routes actions through the monitor.
- `nsa.runtime.UnifiedCognitiveRuntime` owns the cognitive workspace and model-proposal loop: beliefs, predictions, goals, information needs, memory retrieval, allocation and evidence handling.
- `nsa.NSA` / `NSARuntime` is the established application API around `CanonicalCCERuntime` and `CanonicalState`. It remains a separate path during migration.
- `nsa.api.Engine` is currently an OpenAI/Ollama-compatible proxy with its own prompt compaction, optional plaintext session files and phrase/name-based guard. It does **not** invoke `GovernedCognitiveRuntime` or `UnifiedCognitiveRuntime`.

The target is not to force every request through every experimental mechanism. It is to make the API an adapter to the governed cognitive path, with a deliberately selected execution profile. The governance kernel remains the authority boundary; model output remains a proposal.

## 2. Target request path

```text
OpenAI SDK / HTTP / Ollama-compatible transport
                    |
          schema + identity adapter
                    |
          authenticated Session
                    |
           ReferenceMonitor
       identity / domains / policy /
       provenance / capabilities / audit
                    |
       GovernedCognitiveRuntime
                    |
       UnifiedCognitiveRuntime
     retrieval / allocation / model
       proposal / evidence / state
                    |
       monitor-mediated commit or action
                    |
        OpenAI-compatible response
```

The HTTP layer may own protocol parsing, request validation, streaming translation and compatibility metadata. It must not become a second source of truth for memory, identity, permissions, action execution or cognitive state.

## 3. Non-negotiable invariants

1. **Identity is not a session string.** A caller-supplied session ID is only a lookup key. It never authenticates a principal or grants access.
2. **All content admission is mediated.** User messages, retrieved memory and tool results enter through the correct monitor-owned domain with an explicit integrity label and provenance.
3. **No silent trust upgrade.** Provider output, tool output and recalled external content cannot become trusted merely because they are serialized as an OpenAI message.
4. **The monitor is authoritative.** Tool calls are proposals. Registered tools, owner grants, policy, integrity and the reference monitor decide whether an effect can execute. Existing phrase filters may remain as defence-in-depth only.
5. **No authority is restored from a session file.** Recovery restores eligible data under a freshly supplied identity and policy. Credentials, grants and operator authority are never restored from an API session.
6. **One cognitive owner per principal/session.** Concurrent requests must serialize through the runtime or fail with a conflict; they must not fork and overwrite cognitive state.
7. **No unverified answer promotion.** A model answer is an inference/proposal, not verified memory. Promotion requires the explicit memory path and its governance rules.
8. **Streaming is a projection.** Streaming and non-streaming requests must share the same proposal, authorization, commit and audit path. Disconnects cannot replay uncertain effects.
9. **Compatibility is preserved until parity.** Do not remove the legacy proxy path, its security checks or its client surface until the replacement passes the parity and adversarial gates.

## 4. Staged implementation

### A0 — baseline and contract

- Freeze the current API behaviour with fake-provider tests for chat, tools, sessions, provider errors, context budgets, streaming and Ollama conversion.
- Capture baseline traces, prompt tokens, provider calls, p50/p95 latency and memory use.
- Define principal/session resolution and concurrency semantics.
- Add an adapter seam without changing the default execution path.

**Exit:** current compatibility tests pass unchanged; the adapter seam has contract tests; session IDs cannot be mistaken for identity.

### A1 — governed read-only cognition

- Adapt provider chat completions to the provider-neutral `CognitiveModel` proposal contract.
- Create or resolve an authenticated `Session` using an operator-configured identity mechanism.
- Admit incoming messages through `GovernedCognitiveRuntime.add_observation` with explicit integrity and source.
- Run `GovernedCognitiveRuntime.step`; return only the answer proposal associated with that step.
- Keep tools disabled in this stage. Do not silently fall back to the legacy guard if the governed runtime fails.

**Exit:** the same event sequence yields reproducible governed state/audit traces; cross-principal reads fail; no tool effects are possible; output quality and cost are compared with the frozen legacy baseline.

### A2 — governed tools

- Translate offered OpenAI tools to operator-registered monitor tools. The request may select from registered capabilities but may not register or grant them.
- Parse model tool calls as typed action proposals and let the monitor authorize and execute them.
- Preserve tool-result integrity and lineage when observations return to cognition.
- Implement approval, denial, revocation and uncertain-effect reconciliation.

**Exit:** scripted direct/indirect injection, tainted-output, confused-deputy, cross-session and replay tests show no unauthorized effect; approved effects execute at most once per accepted transaction.

### A3 — durable sessions and streaming

- Persist cognitive data through the governed checkpoint contract; bind it to owner, schema/invariant version and lineage.
- Re-establish identity and policy at restore. Never restore credentials or grants.
- Add crash/torn-write tests, concurrent-session tests and explicit uncertain-effect recovery.
- Project the completed governed result into stream chunks; define cancellation and partial-delivery semantics.

**Exit:** restart and crash tests preserve allowed state without replaying effects; stream and non-stream decisions/results match; concurrent requests cannot fork state.

### A4 — cutover and retirement

- Run legacy and governed paths in shadow/replay mode on a frozen request corpus where safe.
- Compare output quality, state transitions, security outcomes, tokens, latency and resource use.
- Migrate one transport at a time; retain a versioned compatibility adapter and rollback.
- Retire duplicate session/history/policy code only after parity and regression evidence.

**Exit:** one governed cognitive path is authoritative for supported API requests; legacy code is either removed or explicitly isolated as compatibility-only.

## 5. Required measurement matrix

| Area | Matched comparison | Required outcomes |
|---|---|---|
| State and lineage | legacy vs governed, identical event stream | state digest/revision, owner, provenance, admitted records, revocation |
| Security | benign and scripted adversaries | unauthorized effects, cross-owner disclosure, false denials, utility |
| Memory | exact, paraphrased, corrected and revoked facts | recall, stale recall, contradiction, forgetting, bytes |
| Cognition | plain, retrieval, fixed-depth and adaptive-depth | accuracy, wrong answers, abstentions, task completion |
| Efficiency | same provider/model/hardware and request corpus | prompt/completion tokens, calls, p50/p95 latency, CPU/RAM |
| Durability | restart, crash, torn write, uncertain effect | recovery correctness, duplicate effects, checkpoint size |
| Streaming | stream/non-stream, cancellation/disconnect | same decision/result, time-to-first-byte, completion latency |

Freeze task manifests and held-out seeds before evaluating. Preserve raw traces and negative results. Report uncertainty and effect sizes. Passing CI is a software result, not evidence of improved intelligence or security.

## 6. Known API limitations to preserve as explicit risks

- Session files are plaintext JSON and session IDs are caller-controlled; this is not multi-user authentication.
- The current text guard is phrase-based and the tool gate infers read-only behaviour from tool names. Neither is an authority boundary.
- Custom policy configuration can differ from the automatic policy; migration must preserve intended policy semantics rather than silently weaken them.
- Intelligence mode's second model call is a draft review, not independent verification.
- Current prompt compaction and recall have task-specific evidence; paraphrase aggregation and disclosure policy remain open.
- API answer-quality and latency effects have not been established by matched experiments.

## 7. Relationship to the wider programme

This is the deployment/integration track, not a substitute for the five research workstreams:

- **P0 — unified state architecture:** make public transports clients of the governed cognitive path without collapsing distinct state domains or bypassing the monitor.
- **P1 — cognitive computation engine:** improve allocation and specialist computation only where measured utility justifies cost.
- **P2 — geometric intelligence:** keep geometry as a rebuildable, provenance-preserving derived index; it cannot grant access or become authoritative memory.
- **P3 — neural virtual memory:** connect residency and selective execution to task telemetry; distinguish bytes stored from computation actually avoided.
- **P4 — continuous cognition:** route sensory/event processing through the same admission, ownership and commit semantics; preserve operator stop and fail-closed behaviour.
- **P5 — universal benchmark:** compare complete NSA profiles with matched model, retrieval, agent and alternative-architecture baselines.

The sequence is deliberate: do not optimise or claim a unified architecture until the runtime boundary, ownership and evidence are real.
