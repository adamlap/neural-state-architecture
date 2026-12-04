# NSA Operating Runtime Core

The operating runtime is the first composition boundary for running NSA as a
continuous system rather than as a collection of independently invoked modules.

## What it composes

`NSAOperatingRuntime` deliberately reuses existing components rather than
introducing a competing scheduler or state implementation:

- `NeuralEventBus`: bounded event fan-out and explicit backpressure.
- `SensoryRuntime`: per-source local predictive state, trailing fields and
  top-k attention. Every received event is locally processed before selection.
- `SensoryCCEProposalBridge`: selected observations become typed proposals.
- `GovernedCognitiveFeedback`: validates and clips proposals before changing
  `PersistentCognitiveState`.

The model interface is intentionally absent. Sensory processing and soft-state
maintenance do not require an LLM call. Existing CCE scheduling and authority
transitions remain separate canonical components.

## Execution modes

- **Manual stepping** (`step`): deterministic, synchronous batch execution for
  tests, experiments and replay drivers. The caller supplies elapsed `dt`.
- **Continuous mode** (`start`, `publish`, `stop`): asynchronous bounded event
  consumption. Batches are formed by maximum event count or collection window.
  The runtime measures elapsed time between processed batches for governed
  feedback integration.

An instance has a one-way lifecycle: ready → running → stopped. This avoids
silently carrying queue contents or predictive state across an implicit restart.
The runtime owns its event bus and closes it during shutdown.

## Harness-facing contract

The initial stable surface is:

- `publish(NeuralSignal) -> accepted subscriber count`
- `step(signals, dt=...) -> OperatingRuntimeStep`
- `start() -> asyncio.Task` and `await stop()`
- `snapshot() -> CognitiveStateSnapshot`
- `metrics() -> OperatingRuntimeMetrics`

Metrics include published/accepted/dropped/processed events, batches, selected
events, applied proposals, processing duration and elapsed runtime. The immutable
metrics and step records are intended to become the backend contract for a
later local dashboard and experiment recorder.

## Safety and research boundaries

Sensory proposals only affect soft CCE state through the existing governed
feedback component and its numerical budget. This runtime does not mutate hard
authority state, execute tools, invoke an LLM, capture hardware devices, or
claim biological equivalence. The current encoders and predictors remain
transparent engineering baselines, not validated semantic perception.

## Next stages

1. Add region registration and resource accounting behind a stable region
   protocol, without bypassing the event bus.
2. Add append-only event/step recording and deterministic replay.
3. Expose read-only metrics and controls through a local API.
4. Build the Nuxt dashboard against that API: live streams, region state,
   attention, prediction error, CCE soft state and resource use.
5. Add camera/microphone capture adapters and compare event-triggered,
   periodic and predictive-error-triggered policies.
