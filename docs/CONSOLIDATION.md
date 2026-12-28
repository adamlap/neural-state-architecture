# Consolidation: what each part contributes

**Direction [decided, founder, 2026-12-28]:** consolidate the runtime and
architecture (state, geometry, holographic field and the rest), then enlarge the
latent cognitive state to improve performance. Governance work stays as it is.
Before removing anything, establish whether its idea belongs in the architecture.

Boundaries, state owners and migration order are in the
[consolidation target](NSA_RUNTIME_CONSOLIDATION_TARGET.md): `nsa.NSA` stays the
public facade, each state domain has one writer, and legacy paths go last (M6).
This page adds what a reading of the smaller runtimes found. An earlier version
listed three of them for removal because little code imports them; that list is
withdrawn. Proposals here are **[proposed]**.

## Ideas to carry into the core

| Where it is now | Idea the core lacks | State today | Proposal |
|---|---|---|---|
| `CognitiveRuntime` (`runtime.engine`) with `NSACognitiveLM` | The model predicts its own state, and the error changes its output | Works inside one forward pass. The state the runtime keeps between steps is never passed back in | Latent state owned by the core, passed into and out of the model each step |
| Same | "Surprise" as a reason to think harder (`metacognitive_pressure`) | Returned as a flag; nothing acts on it | Offer it to the allocator as a signal |
| Same, with `ToolGovernor` | Undo a step, including reversible tools | Memory and provenance are not restored. Undo pops one tool per step even when that step ran none | Undo in the core, tied to the step that ran the tool |
| `NSAPolicyRuntime` | Policy check on what goes into the model and what comes out | Works. The core applies policy to tool calls only | A wrapper around any core model. Only as good as the policy's patterns |
| `cce.substrate`, `CognitiveDynamicsSubstrate` | Predict the result of each candidate action, then choose | Works on tensors; predictor untrained | Candidate step before action selection, once a predictor is trained |
| `NSALocalRuntime` | Text model joined to the neural governor | Passes a random vector in place of the action | Keep the tool sandbox; replace the placeholder |
| `runtime.cce_adapter` | None: an old import path for `cce.substrate` | Shim | Retire with other legacy paths at M6 |

Each old module stays until its idea is in the core with tests, or has been
tried and rejected with a recorded result.

## Latent state: what the evidence says

- **The path is real.** Turning self-state feedback off in an untrained
  `NSACognitiveLM` changes the largest logit difference by 5 to 7, against a
  logit spread of about 6 (three seeds).
- **It does not help yet.** With a trained predictor
  (`experiments.self_state.trained_regulation`, one seed), the model recovered
  less from a disturbance with feedback on, at all seven sizes. In the toy
  classifier (`experiments/self_state/run.py`, seeds 7 to 9), accuracy under
  shift was 94.5, 93.6 and 94.4% with explicit state against 96.0, 92.3 and
  95.1% without.
- **The route to a pretrained model now exists.** The core owns latent state and
  passes it in and out each step ([guide and results](LATENT_STATE.md)). The
  adapter now recalls facts wherever the answer sits, but text retrieval still
  wins or ties. A running average of hidden states detects a trend better than chance;
  one mood number per comment does it better.
- **First state that clears the bar.** With running averages of the model's own
  judgements kept by the core, it answered 75 of 80 trend questions, against 40
  without them and 33 with the order shuffled. One task and one small model.

So the wiring is worth keeping and the current update rule is not proven.

**Test for the next version:** a persistent vector read from a pretrained model
and fed back must beat plain text memory on tasks longer than the context
window, and lose the gain when scrambled.

## Geometry and the holographic field

- Geometry is a second recall path beside `MemoryRetriever`. Feed the one path;
  keep its trajectory, which describes how observations move over time.
- The holographic field did worse than word matching as recall (below). Its fixed
  size makes it a candidate container for latent state. That is untested.

## Recall, measured

Share of 200 development cases (seeds 1–5) where every record needed to settle
the question was in the top five. No model answers anything.

| Recall | All | Two-hop only |
|---|---:|---:|
| Lexical (default) | 155 | 5/50 |
| Lexical, linked | 200 | 50/50 |
| Holographic field, 32×32 | 99 | 3/50 |
| Holographic field, 64×64 | 136 | 2/50 |
| Embeddings (MiniLM) | 157 | 7/50 |

```bash
uv run --no-sync python -m experiments.cognitive_allocation.recall_comparison --embed
```

Limits: linked recall was designed around this task's wording, so this does not
show it generalises. The holographic encoding (rare-word cues) is one choice and
was not tuned. A case has about a dozen records, so nothing here tests large
memory, which is where a fixed-size field would matter.
