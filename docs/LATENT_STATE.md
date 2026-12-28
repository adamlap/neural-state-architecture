# Latent state

**Status:** opt-in and experimental. The path works; it does not beat text memory.

A model can keep vectors between steps. The core runtime owns them and hands them
back; the model only proposes the next set.

```python
from nsa.runtime import LatentTransformersModel, UnifiedCognitiveRuntime

runtime = UnifiedCognitiveRuntime(LatentTransformersModel(), max_observations=6)
await runtime.step(observations=["Anna's pet is a horse."])
step = await runtime.step("What is Anna's pet?")
step.proposal.metadata["answer"]
```

## Contract

- A model reads `context.state.latent` and returns `CognitiveProposal(latent=...)`.
  Returning `None` keeps what is held. Other models are unaffected.
- `LatentState` names the encoder that wrote it. A model must ignore state from
  another encoder.
- Size is bounded by `max_latent_values`; non-finite numbers are refused.
- An answer rejected by the evidence check does not change it.
- Forgetting or revoking anything clears all of it, because a vector cannot be
  searched for what was forgotten. A step already running cannot bring it back.
- It is saved in checkpoints. Checkpoints written before it still load.
- It carries no authority, and it cannot be audited by reading it. In the governed
  runtime it is not a separate record with its own lineage.

## The Qwen adapter

Each observation becomes one slot: an address (mean of the first layer) and a
content vector (the last token, three quarters of the way up). For a question,
the slot with the nearest address is written into a placeholder token inside the
model. Nothing is trained.

## Measured

Eighteen facts arrive in three steps, and the runtime keeps the last six texts.
One question follows about any of the facts. Qwen2.5-0.5B, generated answers, 40
cases for each phrasing, one development seed.

| Given to the model | Value last | Value first | Value in the middle |
|---|---:|---:|---:|
| Latent state | 39 | 4 | 2 |
| Latent state, contents swapped between slots | 2 | 3 | 2 |
| Last 6 texts | 10 | 9 | 10 |
| All 18 texts | 32 | 16 | 34 |
| One text found by word match | 40 | 39 | 40 |
| Nothing | 3 | 3 | 3 |

```bash
uv run --no-sync python -m experiments.latent_state.recall --phrasing value_last
```

- The information is in the vectors: swapping them removes the gain.
- It works only when the sentence ends with the thing to remember. Otherwise the
  last token mostly holds something else, and the result equals having no notes.
- Word-match retrieval of text wins or ties everywhere. The bar in
  [CONSOLIDATION.md](CONSOLIDATION.md) is not met.
- In exploratory runs, writing four facts into the model together recovered
  values but not their owners (at most 12 of 40). That is why slots have addresses.

## Next

1. Several content vectors for each observation, so position stops mattering.
2. A task text handles badly, such as a trend over many observations.
3. A small trained adapter with the model frozen, if 1 and 2 justify the cost.
