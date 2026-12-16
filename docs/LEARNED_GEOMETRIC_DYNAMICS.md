# Learned Geometric Dynamics

**Status:** opt-in experimental capability; first learned transition model.

The geometric index in GCS retrieves nearby representations. This module adds
something different: it learns how a representation changes across observed
before/after transitions.

## Model

For a fixed-dimensional state vector, learn an affine map:

    predicted_next = W @ current_state + b

The map is trained from observed transitions using batch gradient descent.
It uses only the Python standard library, has no model download, and does not
call an LLM. It can predict a next state or apply the prediction as a residual
update. The model is explicit and inspectable; its parameters are not treated
as facts or authority.

    from nsa.cognition.geometric_dynamics import LearnedGeometricDynamics

    dynamics = LearnedGeometricDynamics(dimension=768, learning_rate=0.01)
    report = dynamics.fit(observed_transitions, epochs=300)
    predicted = dynamics.predict(current_state)
    updated = dynamics.transform(current_state, residual=True)

All vectors must come from the same representation space and version.
Training examples should be genuine, ordered state transitions, not arbitrary
pairs of semantically similar text. Do not mix embeddings from different
models, dimensions or normalization conventions.

## What this does and does not do

This is a low-compute learned state-transition baseline. It is not yet a
nonlinear manifold, attractor model, proof engine, causal model or general
reasoner. It cannot infer a transition from text on its own: an application
must provide state vectors and observed transitions. It is deliberately
separate from GCS retrieval and from the reference monitor.

## Evaluation requirements

Do not enable it by default until held-out results beat all of these:

1. identity/bypass transition;
2. zeroed dynamics;
3. a simple persistence baseline (next state equals current state);
4. a task- or tag-only baseline where relevant.

Use paired cases: change one load-bearing fact and expect the predicted state
to change; change an irrelevant distractor and expect it to remain stable.
Report held-out prediction error, downstream task accuracy, calibration,
latency and memory at matched budgets. Run latent/state ablations (bypass,
zero, swap and noise) and verify that outputs change for the right reason.
A lower training loss alone is not evidence of reasoning.

## Safety and integration boundary

Dynamics produces a prediction only. It cannot write memories, promote beliefs,
grant permissions, choose tools, load weights or alter policy. Any use of a
predicted state must pass through the existing typed state-transition and
governance paths. Keep the feature opt-in and retain the original state so
applications can compare, reject or ignore the prediction.
