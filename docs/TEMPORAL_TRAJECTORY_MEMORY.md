# Temporal Trajectory Memory

**Status:** opt-in experimental capability.

The affine models learn one-step vector transitions. This increment adds a practical form of sequence learning: remember recurring short histories together with what actually followed them, then retrieve similar histories to predict one or more future steps.

## Behaviour

- Each episode is a chronological sequence of fixed-dimension cognitive-state vectors.
- Sliding windows store a short history and its observed future (up to `max_horizon`).
- At inference, the most similar histories are retrieved and their futures are combined with distance-based weights.
- The prediction exposes alternative retrieved futures, nearest-neighbour distance and a confidence estimate that falls when matches are distant or disagree.
- Unfamiliar histories fall back to persistence; they do not trigger forced extrapolation.
- Memory is bounded by `max_patterns`, retaining the most recently observed patterns.

## Example

```python
from nsa.cognition.temporal_trajectory import TemporalTrajectoryMemory

memory = TemporalTrajectoryMemory(
    state_dimension=768,
    history_window=4,
    max_horizon=3,
    max_patterns=20_000,
)
memory.fit(episodes)
result = memory.predict(recent_states, horizon=2)
```

Use `result.prediction` as a candidate forecast, inspect `result.candidates` for alternative futures, and treat `used_fallback` as an explicit signal that no sufficiently close trajectory was found. `measure_error` compares a forecast with the subsequently observed state.

## What this does not do

This is bounded episodic retrieval, not a recurrent neural network, learned causal model, semantic understanding, or autonomous memory policy. Similarity is computed directly in the supplied state representation, so representation quality and scale matter. Confidence is a retrieval diagnostic, not a calibrated probability.

The module does not write to the cognitive substrate, update beliefs, select tools, load model weights, or alter governance. Keep it opt-in until controlled tests show downstream gains.

## Evaluation required

Compare against persistence, global affine dynamics and contextual affine dynamics on held-out episodes. Include repeated patterns, switching between patterns, noisy histories, distractor dimensions, genuinely novel trajectories, multi-step forecast error, confidence calibration, memory use and inference latency. Split by episode rather than by overlapping windows to prevent train/test leakage.
