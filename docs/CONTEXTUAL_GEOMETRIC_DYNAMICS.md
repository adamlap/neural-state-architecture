# Contextual Geometric Dynamics

**Status:** opt-in experimental capability.

The first learned dynamics model fits one affine map for every situation. This increment adds a small mixture of local affine maps so the same state can evolve differently in different contexts.

## How it works

- Training examples contain an explicit context vector and an ordered before/after state pair.
- A deterministic, order-sensitive clustering pass groups nearby contexts.
- Each context regime gets its own `LearnedGeometricDynamics` expert.
- At inference, the nearest regime is selected only inside a configured context-distance radius.
- An unfamiliar context falls back to persistence (the input state is returned) rather than borrowing a potentially unrelated expert.

Context vectors must use a consistent representation, scale and version. The distance threshold is therefore application-specific and should be calibrated on held-out contexts. Regime IDs are local to the fitted dataset, not durable semantic labels.

## Example

    from nsa.cognition.contextual_dynamics import ContextualGeometricDynamics

    model = ContextualGeometricDynamics(
        state_dimension=768,
        context_dimension=128,
        max_context_distance=0.35,
    )
    model.fit([
        (context_vector, state_before, state_after),
        # ...
    ])
    route = model.route(current_context, current_state)
    predicted_state = route.prediction

Inspect `route.regime_id`, `context_distance`, `confidence` and `used_fallback` before using a prediction. `predict` is a convenience method that returns the prediction only.

## Limits and evaluation

This is not yet a temporal sequence learner, nonlinear dynamics model, attractor detector or causal model. Clustering is deliberately simple and deterministic; it does not discover meaningful context semantics by itself. The model does not update memory, promote beliefs, select tools, load weights, or alter governance.

Evaluate on held-out contexts and transitions. Include at least:
- one global affine expert;
- persistence and zero baselines;
- context-shuffled labels;
- regime-selection accuracy;
- known-context and unknown-context behaviour;
- load-bearing-fact changes versus irrelevant context distractors;
- downstream task accuracy, prediction error, calibration, latency and memory.

Keep the capability opt-in until it improves downstream performance at a matched compute and memory budget. Unknown contexts must retain the safe persistence fallback.
