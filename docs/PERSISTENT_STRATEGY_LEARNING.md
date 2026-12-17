# Geometric Strategy Learning

**Status:** opt-in experimental capability.

A persistent task should not keep trying the same approach simply because a
generic fallback list says what to try next. NSA can now learn which strategies
have produced useful outcomes in similar cognitive situations.

## The loop

1. NSA encodes the cognitive state with a bounded default feature vector; an application can override it with a task-specific or latent-space context encoder.
2. An application-owned progress evaluator reports the strategy used and,
   when it can measure one, a normalized reward and cost for that attempt.
3. The selector stores the context, strategy, reward and cost as an experience.
4. It compares the current context with previous experiences using Euclidean
   distance and an exponential similarity kernel.
5. It estimates the expected reward and cost of each configured strategy,
   adds a bounded exploration bonus, and recommends the best candidate.
6. The runner includes that recommendation in the next cycle's context and
   checkpoints the experience history.

## Why geometry matters

The selector does not learn one global ranking such as "search is always best".
It learns local preferences: a strategy can perform well in one region of
cognitive state space and poorly in another. The context encoder defines the
coordinates, so applications can start with stable runtime features and later
supply richer latent or geometric representations.

## Reward and cost contract

The evaluator may set `strategy_reward` and `strategy_cost` on
`ProgressSignal`, each normalized to [0, 1]. Reward should represent
objective-specific outcome quality, not model confidence or a claim that work
was completed. Cost can represent normalized latency, inference expense,
tool usage, energy, or another application-defined resource measure.

If reward is omitted, the selector does not learn an outcome from that cycle.
The progress monitor still works independently.

## Boundaries

- Strategy names come from an application-provided allowlist.
- The selector only recommends; it does not call tools, execute actions, or
  grant permissions.
- The recommendation is advisory context for the next cognitive cycle. The
  cognitive model can consider it, but the runtime's existing authorizer
  remains the only authority for external effects.
- A task-specific evaluator and context encoder remain application-owned.
- The bounded selector snapshot must be persisted with the goal checkpoint
  and matching runtime state. Restore with the same strategy set and policy.
- Exploration is bounded and deterministic; this is not online gradient
  training or a claim of statistically optimal reinforcement learning.

## Example

```python
from nsa.runtime.persistent_progress import ProgressSignal
from nsa.runtime.persistent_strategy import GeometricStrategySelector

selector = GeometricStrategySelector(
    ("retrieve_evidence", "decompose", "test_hypothesis"),
)

def evaluate(state, step):
    # The application validates the actual strategy and measures outcome.
    return ProgressSignal(
        cycle=state.cycle_count,
        strategy="retrieve_evidence",
        strategy_reward=0.8,
        strategy_cost=0.2,
    )

def encode_context(state, step):
    return (
        state.uncertainty,
        state.model_confidence,
        state.self_model.confidence,
    )
```

Pass `selector` and `evaluate` to `PersistentCognitionRunner` as
`strategy_selector` and `progress_evaluator`. The built-in
`encode_runtime_context` is used by default. Supply
`strategy_context_encoder=encode_context` when you have a better task-specific
or latent-space representation.

## Next step

The next integration should compare this learned local policy against fixed
baselines and connect its context encoder to NSA's richer geometric substrate
without making strategy learning dependent on a particular model provider.


## Synthetic sanity benchmark

Run:

    python -m experiments.persistent_strategy_benchmark

The benchmark creates two distinct cognitive-context regions with different
best strategies, trains on nearby contexts, and compares held-out contextual
recommendations against a fixed-strategy baseline. It checks that the selector
can learn local preferences; it does not establish real-world task improvement.
