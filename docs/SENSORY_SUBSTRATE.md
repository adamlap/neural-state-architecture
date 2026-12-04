# Continuous Sensory Substrate — first implementation slice

## Objective

Add a modality-neutral, continuously evolving sensory layer alongside NSA's
existing CCE and cognitive runtime. The language model remains a replaceable
high-level cognitive backend; it is not the universal representation or the
scheduler for sensory processing.

This work extends the existing CCE/organic research rather than creating a
second public runtime. The stable integration boundary remains `nsa.NSA` and
`nsa.cce`.

## Architecture

```text
camera / microphone / spatial sensors / text
                 |
       modality-specific adapters
                 |
       NeuralSignal (numeric values)
                 |
          NeuralEventBus
          /      |      \
      vision   audio   association
       region  region    region
          |      |        |
       local trailing fields + prediction/error
                 |
       salience / attention selection (next slice)
                 |
       governed CCE observation / cognitive proposal
                 |
       optional pretrained language-model backend
```

### Signal contract

`NeuralSignal` carries a source, modality, timestamp, confidence, salience,
sequence number and a tuple of finite floating-point values. It does not require
text, tokens, a specific embedding model, PyTorch or NumPy.

Image/audio encoders will be adapters that emit vectors into this contract.
Raw media capture, encoder selection and learned cross-modal alignment are
intentionally separate concerns.

### Event bus

`NeuralEventBus` fans each signal out to independent bounded subscriber queues.
A slow region cannot block other regions. Each subscriber chooses an explicit
overflow policy: drop oldest or reject new. Drop/reject counts are observable.

### Temporal dynamics

`TrailingField` maintains a leaky trace with a continuous-time exponential
decay parameterised by a time constant. It stores a bounded state vector rather
than an unbounded event history.

`PredictiveRegion` is an intentionally simple constant-velocity baseline. It
predicts the next vector, measures RMS prediction error, and marks errors above
a configured threshold as surprising. It is not yet a learned neural predictor.

## Implemented sensor adapters

- `FrameFeatureEncoder`: fixed-grid RGB pooling and frame-change features from
  packed RGB8 frames. No imaging framework is required.
- `AudioFeatureEncoder`: temporal PCM envelope, RMS, peak and zero-crossing
  features. It does not transcribe speech.
- `TemporalAssociator`: bounded co-occurrence tracking between distinct
  modalities and sources.

These are interpretable baseline adapters, not learned semantic encoders. The
association baseline compares overlapping numeric prefixes and therefore must
not be interpreted as a validated shared cross-modal embedding space.

- `SalienceCompetition`: bounded competitive selection over sensory salience,
  prediction error, goal relevance and novelty. It limits global broadcasts
  without requiring local sensory processing to discard events.
- `SensoryCCEProposalBridge`: accepts only selected attention results and
  creates a deterministic signed-hash projection into a typed CCE feedback
  proposal. It does not mutate CCE state; the caller must pass the proposal
  through the existing `GovernedCognitiveFeedback` budget and validation.
  This projection is a routing baseline, not a learned semantic embedding.

### Runtime orchestration\n\n`SensoryRuntime` consumes the event bus without invoking an LLM. It maintains independent local predictive regions and trailing fields per `(source, modality)`, updates every event, and applies top-k attention only to downstream/global proposals. Optional goal relevance can influence selection. The CCE bridge remains proposal-only; callers retain responsibility for passing proposals through governed feedback. The async runner batches events by count or a short collection window and exits cleanly when its subscription closes.\n\n## Build sequence

1. **Foundation (this PR):** typed continuous signals, bounded asynchronous
   fan-out, persistent trailing field, transparent predictive-error baseline,
   deterministic tests.
2. **Adapters:** fixed-grid RGB and PCM feature baselines implemented; next add
   optional learned image/audio encoders and live device adapters.
3. **Association:** bounded temporal co-occurrence baseline implemented; next
   add learned alignment, event identity and delayed-association tasks.
4. **Attention:** salience competition and adaptive event propagation; preserve
   low-level local processing while limiting global broadcasts.
5. **Runtime:** event-driven local processing, bounded batching and top-k attention orchestration implemented.\n6. **Cognitive bridge:** implemented proposal-only bridge from selected
   attention results into the existing governed CCE feedback path; model
   requests/query interfaces remain asynchronous and optional.
7. **Experiments:** compare continuous frame/feature polling, event thresholds,
   predictive error, trailing-field timescales and text-description baselines.
8. **Spiking research:** only after a strong rate/event baseline, add optional
   LIF populations and temporal/rate coding as an ablation, not a prerequisite.

## Hypotheses and falsifiable measurements

- H1: per-region bounded queues isolate slow consumers. Measure producer
  latency, dropped events and per-subscriber throughput.
- H2: trailing fields improve delayed cross-event binding over no-state and
  fixed-window baselines. Sweep time constants and event spacing.
- H3: predictive-error gating reduces propagated events at matched task accuracy.
  Compare against energy, random and fixed-rate gates.
- H4: direct continuous feature vectors preserve useful information better than
  generated text descriptions under matched encoder/task budgets.
- H5: cross-modal temporal association improves prediction over unimodal
  baselines and shuffled-timestamp controls.

All results must include seeds, task generation details, compute/event budgets,
raw artifacts and negative results. Implementation and unit tests do not count
as empirical validation of these hypotheses.

## Non-goals of this slice

- No claim of biological equivalence, consciousness or subjective experience.
- No claim that 1–1,000 Hz is a universal neural update rate.
- No raw camera/microphone capture or external model downloads yet.
- No changes to existing NSA authority, security or model weights.
- No requirement to use spiking neurons; conventional encoders plus event-driven
  state are the initial control condition.
