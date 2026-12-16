# Geometric Cognitive Substrate (GCS)

**Status:** opt-in implementation, experimental. It is a bounded geometric
index and trajectory tracker, not a learned manifold or a claim of general
reasoning.

## Why this shape

NSA already has relevant foundations: typed canonical state and legal
transition cones, prediction/outcome calibration, task-conditioned attention,
learned semantic conditions, sensory situation projections, and the isolated
Holographic State Field research track. GCS connects to these rather than
duplicating them or creating a second runtime.

The first integration deliberately stays small:

- caller-supplied embeddings define a versioned vector space;
- cosine or Euclidean geometry ranks admitted memories;
- vector-offset analogies can explore a:b :: c:? transformations in the same space;
- bounded trajectories expose displacement, path length and directional
  coherence of successive observations;
- every indexed point retains the ID of its source record;
- the governed adapter writes derived vectors through the reference monitor
  with the source record as parent;
- revoked shared sources are removed from the runtime's geometric cache.

No geometric score grants trust, permission, or action authority. Geometry is
an information/allocation signal only. Model-generated beliefs and predictions
are not silently indexed as verified facts.

## Use

    from nsa.runtime import GeometricCognitiveSubstrate

    space = GeometricCognitiveSubstrate(embed=my_embedder, metric="cosine")
    space.add("memory-1", "The motor drives the pump.")
    matches = space.query("What drives the pump?", top_k=3)
    trajectory = space.trajectory()
    analogy = space.analogy("engine", "electric motor", "combustion engine")

The embedder contract is embed(list[str]) -> list[list[float]]. All vectors
in one substrate must have the same dimension and come from the same
embedding model/version. The runtime does not download a model or require
PyTorch.

## Governed integration

Pass geometry_embedder=my_embedder to GovernedCognitiveRuntime. Only
memories and observations that have first passed through the monitor are
indexed. Geometric records are written as derived records with their source
record as parent. On each step, the governed adapter adds up to five ranked,
consent-checked memory excerpts and the recent trajectory summary under
model context metadata at runtime_context.geometric. This supplements rather
than replaces the existing retriever. Use runtime.geometric_recall(task) to
inspect ranked source IDs and runtime.geometric_trajectory to inspect the
recent embedded observation path.

If a shared memory grant is revoked, the adapter removes its points before
the next cognitive step; recall also checks current monitor readability. The
substrate is a cache, not an alternative store of owned data.

## Boundaries and next experiments

The analogy operation is a linear vector-offset probe; it does not establish
causal or functional equivalence. This first version does not claim Riemannian curvature, hyperbolic hierarchy,
learned attractors, causal inference, or counterfactual reasoning. Those need
explicit representations and falsifiable experiments. In particular:

1. compare geometric recall with keyword and embedding-only retrieval on the
   same held-out paraphrase and distractor tasks;
2. test whether trajectory features improve event/change-point selection
   beyond the current prediction-error and task-prior controls;
3. measure memory, latency and embedding cost at matched budgets;
4. test noisy, shifted and mismatched embedding versions;
5. connect to HSF only if the capacity/interference results justify it.

GCS remains opt-in until it beats a fixed baseline. Its outputs are evidence
for cognition, never governance decisions.


## Task-aware neural residency

The same geometric substrate now has a separate adapter,
nsa.residency.GeometricResidencyPredictor. It embeds each neural region's
stable descriptor (ID, semantic tags, parameter prefixes, dependencies and
layer index) and compares those descriptors with semantic_context, task,
goal and optional state tags.

When a task description is available, semantic similarities are temperature-
scaled into a normalized relevance distribution. If an execution predictor
is supplied, the two distributions are blended; otherwise geometry supplies
the relevance prior. When no semantic task text exists, the adapter falls
back to the execution predictor unchanged.

Use it as the predictor of NeuralResidencyManager. The existing
ResidencyPolicy remains responsible for VRAM/RAM/NVMe budgets, size and
dependency penalties, and the final prefetch/retain decision. Geometry never
loads weights or chooses a memory tier itself.

The region cache is refreshed when a descriptor changes and stale region
entries are removed. The embedder must be stable across task and region text.
This is a relevance prior, not a measured prediction of next execution; it
must be evaluated against transition-only and tag-only baselines on held-out
execution traces before being enabled by default.


### Inference backend opt-in

Both SelectiveStorageTransformersBackend and SubstrateTransformersBackend accept
geometry_embedder and geometry_weight constructor arguments. Supplying an
embedder opts the backend into geometric residency; leaving it unset preserves
the existing heuristic/online predictor. The active generation prompt is
passed as semantic_context (capped at 4,000 characters), not converted into
residency tags. Existing cognitive-state tags and goal text are retained.

The embedder is application-supplied, so this path adds no mandatory model
download or network dependency. It should normally batch/cache region
descriptors and embed only the current task at generation time.


### Semantic region descriptions

NeuralRegion now accepts an optional semantic_description. Applications can
use it to describe a region's learned function in natural language (for
example, "visual scene and image feature processing") rather than relying
only on opaque layer IDs and parameter paths. The geometric predictor embeds
this description alongside structural tags and dependencies. This is
especially important for specialist-level MoE residency: expert indices alone
do not tell the embedding model what an expert has learned.

Descriptions should come from model documentation, validated profiling or
application-owned metadata. Do not infer specialist meaning from expert
numbers. If no description is available, the predictor falls back to the
structural descriptor and should be treated as a weaker relevance signal.
