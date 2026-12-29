# Unified Cognitive Runtime

NSA's unified runtime makes the model a replaceable cognition provider while NSA owns the cognitive loop and state lifecycle.

## What it does

A call to `UnifiedCognitiveRuntime.step()` performs one cycle, one at a time:

1. Supplies the model with a detached snapshot of current state, recent observations, task and registered tool descriptions.
2. Receives a typed `CognitiveProposal` containing any combination of belief updates, predictions, prediction errors, information needs, goal updates and candidate actions.
3. Commits soft cognitive changes into one new versioned state snapshot.
4. Selects at most one candidate action and submits it to an independent authorizer.
5. Executes an authorized action only if an explicit executor was also supplied.

The runtime retains bounded histories for observations, beliefs, predictions, prediction errors and outcomes, information needs, goals and memory. It also maintains a runtime-derived self-model describing the active provider, registered capabilities, fixed execution constraints, current confidence and uncertainty. Prediction outcomes must refer to a prediction already present in the runtime. Memory is separate from model-generated beliefs: a model cannot mark its own claims verified.

## Minimal integration

```python
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime

class MyModel:
    async def propose(self, context):
        # Replace this with an OpenAI, Gemini, Ollama or local model adapter.
        return CognitiveProposal(
            belief_updates=({"claim": "the user prefers concise answers"},),
            confidence=0.72,
        )

runtime = UnifiedCognitiveRuntime(MyModel())

async def main():
    result = await runtime.step(
        "answer the user's question",
        observations=({"kind": "message", "text": "Hello"},),
    )
    print(result.revision_after)
    print(runtime.state.beliefs)
```

The model implements the provider-neutral `CognitiveModel` protocol. It does not need to be tied to a particular inference vendor or model family.

## Actions are a separate trust boundary

The default authorizer denies every action. To enable effects, provide all three:

- A `ToolRegistry` containing trusted tool descriptors.
- An `ActionAuthorizer` implementation that makes the authorization decision independently of model rationale.
- An `ActionExecutor` implementation that performs the effect.

When a tool is registered, its capability, risk and reversibility values replace corresponding model-supplied values before authorization. An unknown action is rejected whenever a non-empty registry is configured. Supplying an executor alone does not enable actions.

```python
class MyAuthorizer:
    def authorize(self, state, action):
        return action.action_id == "read_document"

class MyExecutor:
    async def execute(self, action):
        return await document_service.read(action.payload["document_id"])
```

This boundary prevents semantic content such as a model response claiming elevated privilege from changing runtime authority. It is an application-level enforcement boundary; deployments must still protect the authorizer, executor, process and host.

## State ownership

- Beliefs, goals, predictions, prediction errors and information needs are model proposals accepted as soft cognitive state, not facts or permissions.
- The runtime-owned self-model describes the provider, available registered capabilities and non-overridable execution limits; it is not populated from model claims.
- Predictions are retained separately from their later observed outcomes.
- Memory records carry explicit provisional, verified or rejected status and evidence identifiers.
- Verified memory requires at least one evidence identifier.
- Runtime snapshots returned to callers and passed to the model are detached copies.
- Cognitive steps run one at a time and each produces one revision. Observations, outcomes and memory can be recorded while a model is thinking; they are kept, and the next step sees them. Authorization and action execution still hold the state lock.
- Retention limits are configurable to bound memory use.

This runtime is an integration point for NSA's existing CCE, epistemic, provenance, trust and policy components. It does not claim that a language model's generated text is an internal neural state, nor does it claim that soft-state bookkeeping alone creates general intelligence.

## Predictive self-calibration

Predictions are not treated as self-validating. When an external observer supplies a `PredictionOutcome`, the runtime links it to the original prediction and records the expected value, observed value, reported error and original prediction confidence.

For resolved outcomes, `CognitiveRuntimeState.prediction_calibration` maintains:

- `resolved_count`: number of resolved predictions included in the running summary;
- `mean_error`: lifetime arithmetic mean of the supplied error magnitudes;
- `recent_error`: exponentially weighted recent error (alpha 0.2);
- `reliability`: bounded trend indicator, calculated as `1 / (1 + mean_error)`;
- `last_observed_at`: timestamp of the most recently resolved outcome.

The runtime also mirrors the reliability and resolved count into `RuntimeSelfModel`, so subsequent cognitive proposals can inspect the system's historical predictive performance. The reliability value is deliberately **not** presented as a probability of correctness: error scales are domain-dependent, and the runtime does not infer error from arbitrary values. It only aggregates the error supplied with the observed outcome.

Unknown or ambiguous prediction IDs are rejected. A prediction can be resolved only once, duplicate outcomes are rejected, and unresolved outcomes are retained without changing calibration. Calibration is runtime-owned state; a model cannot directly write or reset it through a proposal.
## Prediction-guided sensory attention

The integrated runtime can use source-level prediction history to adjust which sensory regions receive scarce global attention. A model associates a prediction with a sensory source by including `source` (or `region_id` / `source_id`) in its prediction metadata. When the environment resolves that prediction, NSA updates both global calibration and that source's own calibration.

`RuntimeSelfModel.regional_predictive_reliability` exposes the current per-source trend. `IntegratedCognitiveRuntime` feeds this runtime-owned map into `SalienceCompetition` before processing the next batch. Regions with weaker recent predictive reliability receive a bounded attention bonus, scaled by the signal's own salience. This encourages the system to inspect sources it has recently modelled poorly, without allowing the model to directly set attention scores or bypass the configured capacity.

The additional influence is controlled by `predictive_attention_weight` (default `0.15`, constrained to `[0, 1]`). Standalone `SalienceCompetition` retains its original behaviour unless a reliability weight is explicitly enabled. Source-level reliability is a trend signal, not a sensor trust verdict: it changes attention allocation, not whether an observation is accepted as evidence.

## Cognitive effort allocation

Allocation is opt-in. Pass an `allocator`, and optionally a `deep_model`:

```python
runtime = UnifiedCognitiveRuntime(
    fast_model, deep_model=slow_model, allocator=AdaptiveDepthAllocator(),
)
```

Before each step the allocator chooses `fast` or `deep`. The choice is passed to the model as `context.metadata["depth"]`; deep steps use `deep_model` when one is supplied, so a single model may instead read the metadata and adjust itself.

`CognitiveRuntimeState.decisions` is a bounded ledger of each choice, its reason, inputs, wall-clock cost, prediction ids and action result. When a prediction is resolved, its error is credited to the decision that made it and to that depth's `StrategyPerformance`. A model proposal has no way to write either.

Pass `agreement=`, a function from a proposal to the answer it gives, to judge difficulty without trusting self-reported confidence. The fast model is then sampled twice, with `context.metadata["sample"]` 0 and 1 so an adapter can randomise the second. Differing or `None` answers mean deep; matching answers commit sample 0 at no further cost. This needs tasks whose answers can be compared, and it cannot catch a model that is consistently wrong.

Agreement can be wrong. Once `min_samples` outcomes of agreed fast answers are resolved, a recent error above `max_agreed_error` (default 0.25) sends agreeing steps deep as well; exploration samples let it recover. This is one rate for all tasks, not per kind of task.

`AdaptiveDepthAllocator` applies, in order (the agreement result, when present, replaces the two evidence rules): an urgent information need (from the previous step) means deep; once both depths have enough resolved predictions, deep is used only if fast has a worse recent error; otherwise uncertainty decides. Every tenth decision samples the other depth, except when a need is urgent.

Limitations:

- Uncertainty is `1 - confidence` as reported by the model, so an overconfident model is corrected only by resolved predictions and exploration samples.
- The two depths handle different situations, so comparing their errors is a heuristic, not a controlled experiment. Use `FixedDepthAllocator` as a baseline on an identical task set before claiming a benefit.
- In a [live-model test](../experiments/cognitive_allocation/README.md) the policy failed on self-reported confidence, which was always full. The agreement check reached 85-90% accuracy against 90% for always-deep, and, with both models loaded, took 35-43% less time (82.5-87.5% accuracy in those runs). Reloading models on each switch removes most of that saving.
- A step whose model call raises is not recorded.
- Evidence intake runs alongside thinking, but the runtime does not schedule several model calls in parallel.

## Goal and information-need focus

Focus is on by default. With `focus=None`, goals and needs accumulate.

- Goals are merged by `id`, else by `goal` text. A `status` of `done`, `completed`, `abandoned` or `cancelled` retires one.
- Needs are merged by question text and expire after `need_ttl` cycles unless raised again. `resolve_information_need()` retires one the caller has answered.
- The top ranked goal is passed as `context.metadata["current_goal"]`, so a model does not have to compare priorities.
- The model is shown the `max_goals` highest `priority` goals (default priority 0.5) and the `max_needs` needs with the highest urgency plus expected information gain. State keeps the rest.

Priority, urgency and gain are model-reported, so ranking reflects the model's own estimate. A low-priority goal can stay hidden indefinitely. Matching is textual: a reworded goal or question counts as a new one.

## Memory retrieval

Retrieval is on by default, as `MemoryRetriever(fallback=True)`: it shows all retained memory when nothing clearly matches. Add `linked=True` to also follow one link from a matching record to another. With `retriever=None`, the model is always shown all of it. A retriever you pass yourself uses only the options you set.

The query is the task, the goals and needs the model is shown, and the text of this step's new observations. Records sharing words with it are ranked by shared word count, then verification, confidence and recency; rejected and expired records are excluded. The retrieved ids are reported on the step result and, with an allocator, on the decision record.

This matches words, not meaning: in a [live-model test](../experiments/cognitive_allocation/README.md) word matching alone missed every paraphrased question. By default those questions now see all of memory. `MemoryRecord.representation` is not used.

To match meaning as well, pass any `embed(list_of_texts) -> list_of_vectors` function: `MemoryRetriever(embed=...)`. No model server is needed; `TransformersEmbedder()` runs a small model locally with the `ml` extra. A record then also qualifies at `min_similarity` cosine similarity (default 0.3, which depends on the embedding model). In the same test this found 6 of 10 paraphrased records.

Outcomes are not yet credited to individual memories.

## Information seeking

Seeking is opt-in: pass `seeker=InformationSeeker()` along with tools, an authorizer and an executor.

When the model proposes no action, the seeker may pick one need whose expected gain or urgency is high enough and match it to a registered tool offering one of its `preferred_capabilities`. Only reversible tools without declared side effects qualify. The action carries `{"question": ...}` as its payload and passes through the authorizer like any other.

A successful result is appended to observations as unverified evidence, never to memory, and the need is retired. A denied or failed request keeps the need and waits `retry_after` cycles.

The safety restriction relies on tools being registered with accurate `side_effect` and `reversible` flags; `side_effect` defaults to `False`, so set it explicitly. The question text is model-written and reaches the executor, which must treat it as untrusted input.

## Evidence check

Pass `evidence=`, a function `(proposal, observations) -> bool | None`, to stop unsupported answers. `None` means the proposal makes no claim to check. On `False`, its beliefs and predictions are not committed, uncertainty is set to 1, a rejection notice is added to observations and an `AdaptiveDepthAllocator` makes the next step deep. `step.supported` is `False`; the caller must not act on that answer.

The check sees only observations the runtime holds, not the proposal's claims. What counts as support is domain-specific, so there is no default. For answers copied from tool results, pass the ready-made `evidence=AnswerInResults()`; record results the runtime did not seek itself with `add_observation({"result": ...})`. [Results and limits](DEFAULTS.md#recommended-an-evidence-check). A check with a `for_task(task)` method is asked for the function to use on each task. Actions and information needs in a rejected proposal are still processed, subject to their usual controls.

## Audit record

Every authorization is written to `runtime.audit`, a hash-chained `nsa.core.audit.AuditLog`, before anything runs. If it cannot be written, the step raises and nothing executes. Payloads are stored only as a digest. The default log is in memory; pass `audit=AuditLog(path)` to persist it, and share it with `CapabilityGate(audit=...)`. Entries cut off the end are detected only against a `head` kept elsewhere.
