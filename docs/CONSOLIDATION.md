# One runtime, one state

**Direction [decided, founder, 2026-12-28]:** consolidate the runtime and
architecture (state, geometry, holographic field and the rest), then enlarge the
latent cognitive state to improve performance. Governance work stays as it is.

The design below is **[proposed]**.

## Target

```text
GovernedCognitiveRuntime          one public runtime (identity set up locally)
  └─ cognitive loop               UnifiedCognitiveRuntime, one transition path
       ├─ CognitiveRuntimeState   one state; gains a slot for latent state
       ├─ recall                  one path: MemoryRetriever (lexical, linked, embeddings)
       └─ ReferenceMonitor        ownership, grants, tools, audit
```

Sensory input, the server assistant and `nsa.NSA` become callers of this, not
owners of their own state.

## What happens to each part

| Part | Today | Proposal |
|---|---|---|
| `GovernedCognitiveRuntime`, `UnifiedCognitiveRuntime` | Loop and kernel | Keep: the core |
| `nsa.cognition.geometry` | Second recall path beside the retriever | Feed the one recall path; keep trajectory |
| Holographic state field | Experiment | Stays an experiment for recall (see below); candidate container for latent state |
| `NSARuntime` / `CanonicalState` | Separate state | Port onto the core, then remove |
| `IntegratedCognitiveRuntime`, sensory assistant | Joins two states | Feed observations to the core |
| `NSAOperatingRuntime`, CCE persistent state, `NSATypedRuntime` | Separate state | Keep scheduling and durability, drop the second state |
| `CognitiveRuntime` (`runtime.engine`), `NSAPolicyRuntime`, `runtime.cce_adapter` | Used only by their own tests (the adapter re-exports `cce.substrate`) | Remove first |
| `NSALocalRuntime` | One experiment uses it | Port the experiment, then remove |

## Order

1. Remove the parts used only by their own tests.
2. One recall path, with geometry inside it.
3. Latent slot in `CognitiveRuntimeState`, saved with checkpoints and owned in the kernel.
4. Port the other state owners one at a time; delete each old one in the same change.

Each step keeps the suite passing and notes public API breaks in the changelog.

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

## Latent state

In the code searched, no vector state changes what a language model computes in
the main runtimes. The test for adding it: a persistent vector read from the
model's hidden states and fed back must beat plain text memory on tasks longer
than the context window, and lose the gain when scrambled.
