# Latent state

**Status:** opt-in and experimental. Recall works; it does not beat text memory.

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

Each observation becomes one slot: an address (mean of the first layer) and one
content vector per token, taken a quarter of the way up. For a question, the slot
with the nearest address is written into placeholder tokens inside the model.
Nothing is trained.

`max_slots`, `max_vectors` (per observation) and `max_values` bound it. This is not
compression: a token's vector is 896 numbers in the 0.5B model, far more than the
text it stands for.

## Recall, measured

Eighteen facts arrive in three steps, and the runtime keeps the last six texts.
One question follows about any of the facts. Qwen2.5-0.5B, generated answers, 40
cases for each phrasing, seed 12 (not used while building).

| Given to the model | Value last | Value first | Value in the middle |
|---|---:|---:|---:|
| Latent state | 35 | 32 | 40 |
| Latent state, contents swapped between slots | 2 | 2 | 2 |
| Last 6 texts | 9 | 9 | 10 |
| All 18 texts | 25 | 14 | 25 |
| One text found by word match | 40 | 40 | 40 |
| Nothing | 4 | 4 | 4 |

```bash
uv run --no-sync python -m experiments.latent_state.recall --phrasing value_last
```

- The first version kept only the last token and scored 39, 4 and 2 (seed 11): it
  worked only when the sentence ended with the answer. Position no longer decides.
- The information is in the vectors: swapping them removes the gain.
- It beats putting all 18 texts in the prompt. Word-match retrieval of one text
  still wins or ties.
- Squeezing a sentence into four vectors failed when the answer sat mid-sentence
  (2 to 5 of 20 in exploratory runs).
- Writing four facts in together recovered values but not their owners (at most 12
  of 40, exploratory). That is why slots have addresses.

## Trends, measured

Forty short comments arrive and their mood drifts: bad to mixed, mixed to good, or
the reverse. The average mood says nothing about the direction, and the ending
settles only half of the cases. The question is whether things got better or worse,
so guessing scores 50%. Seed 21, not used while building.

| Method | Correct |
|---|---:|
| Two running averages of hidden states, compared along a good–bad direction | 288/400 (72%) |
| The same, comments in shuffled order | 207/400 (52%) |
| The same, 200 random directions | 50% on average |
| The two averages written into the model, which judges each | 53/80 (66%) |
| All 40 comments in the prompt | 40/80 (50%) |
| Last 6 comments in the prompt, model's bias removed | 56/80 (70%) |
| **One mood number per comment, two running averages** | **360/400 (90%)** |

```bash
uv run --no-sync python -m experiments.latent_state.trend
```

- A state of fixed size does hold a trend that no single comment holds, and the order
  of the comments matters to it.
- The model given all 40 comments answered no better than guessing.
- It does not clearly beat the last six comments, and it loses to one number per
  comment. That number was the model's own judgement of each comment, so *what* is
  accumulated matters more than how large the state is.
- "Bias removed" compares each case with the middle score of the whole set. That
  helps the text prompts; a single live question could not do it.
- This experiment runs beside the runtime, not through it. The runtime does not yet
  keep running averages.
- One small model, 24 distinct comments, one kind of trend.

## Next

1. Let the core keep running averages of a model's own judgements (mood, surprise,
   confidence), since that was the strongest state measured.
2. Repeat both tests with a larger model ([Windows](WINDOWS.md)).
3. A small trained adapter with the model frozen, if 1 and 2 justify the cost.
