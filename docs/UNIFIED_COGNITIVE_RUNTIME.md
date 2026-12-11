# Unified Cognitive Runtime

NSA's unified runtime makes the model a replaceable cognition provider while NSA owns the cognitive loop and state lifecycle.

## What it does

A call to `UnifiedCognitiveRuntime.step()` performs one serialized cycle:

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
- Concurrent steps and state mutations are serialized; one cognitive step produces one revision.
- Retention limits are configurable to bound memory use.

This runtime is an integration point for NSA's existing CCE, epistemic, provenance, trust and policy components. It does not claim that a language model's generated text is an internal neural state, nor does it claim that soft-state bookkeeping alone creates general intelligence.
