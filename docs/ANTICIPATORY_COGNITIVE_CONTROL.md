# Anticipatory Cognitive Control

**Status:** opt-in runtime capability.

This increment connects the temporal trajectory memory to NSA's existing cognitive loop. It does not create another agent loop or replace the existing focus, retrieval, information-seeking, prediction-calibration or allocation systems.

## Feedback loop

1. Encode the current runtime condition into a compact, stable feature vector.
2. Retrieve a matching history from recent cognitive-state trajectories and forecast the next state (plus an optional second step).
3. When the next runtime state arrives, compare it with the previous forecast.
4. A sufficiently large forecast error becomes an explicit divergence signal; a sufficiently distant history becomes a novelty signal after the pattern warm-up.
5. Either signal raises an internal information need and increases uncertainty/urgency presented to the existing allocator.
6. The existing focus and information seeker decide whether the need deserves attention; any resulting tool action still passes the normal registry, authorizer, audit and executor checks.
7. The observed state becomes part of the bounded history used for later forecasts.

## Use

```python
from nsa.runtime.anticipation import AnticipatoryController
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime
from nsa.runtime.allocation import AdaptiveDepthAllocator

runtime = UnifiedCognitiveRuntime(
    model,
    allocator=AdaptiveDepthAllocator(),
    deep_model=deliberative_model,
    anticipator=AnticipatoryController(
        information_capabilities=("read:web",),
    ),
    focus=focus_policy,
    retriever=memory_retriever,
    seeker=information_seeker,
)
```

The default encoder uses bounded runtime signals: uncertainty, model confidence, prediction reliability/error, workspace load, memory/belief/prediction/goal/need counts, and cycle count. Supply `state_encoder` to use a task-specific cognitive representation. Its dimension and scale must remain stable.

`CognitiveRuntimeState.anticipation_state` is checkpointable and carries bounded trajectory history and the pending forecast, but the raw archive stays runtime-private. The model receives only the compact assessment through `CognitiveRuntimeState.anticipation`, `CognitiveRuntimeStep.anticipation` and context metadata.

## Behaviour and safety

- An unfamiliar trajectory uses the temporal memory's persistence fallback. Once the current task has enough patterns (`minimum_patterns`), a history outside the match radius is also treated as novelty: it raises an information need and can escalate reasoning effort even when no earlier forecast was available.
- Completed histories are retained in a bounded set of task episodes; task labels are normalized for case/whitespace and should be stable categories when cross-episode reuse is desired. A task switch closes the previous episode without treating the new task as a surprise.
- A forecast is only scored once the next actual runtime state exists.
- Divergence or novelty raises a typed `InformationNeedProposal`; it does not assert a cause.
- Anomaly urgency is fed to the existing adaptive allocator. When configured, this can select the deep model before the next proposal.
- Information seeking remains subject to existing safe-tool filtering, capability checks, independent authorization, audit and explicit execution.
- The anticipator has no capability to grant permissions, execute tools, alter verified memory or mutate canonical hard state.
- When the runtime forgets source observations, beliefs, predictions or memories, it also clears derived trajectory history and pending forecasts so those features are not retained indirectly.

The controller is opt-in. It does not automatically replace the application's encoder, allocator or information-seeking policy.

## Benchmark

Run the deterministic regime-switch benchmark with:

```bash
python -m experiments.anticipatory_cognition_benchmark
```

It reports forecast coverage and RMSE against persistence on the same resolved steps, anomaly precision/recall for a known regime switch, and how often the allocator escalates to deep reasoning. This is a wiring/sanity check, not a representative task benchmark.

## Validation still required

Unit tests prove wiring and deterministic behaviour, not cognitive benefit. Run controlled held-out episode tests against persistence, global affine and contextual affine baselines. Measure forecast error, anomaly detection precision/recall, information-request usefulness, downstream task accuracy, deep-call/token cost, latency and memory. Include distribution shifts, noisy states, irrelevant state dimensions and adversarially misleading features. Tune thresholds on validation episodes, not test episodes.
