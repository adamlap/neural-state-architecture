# Experiment Recording and Replay

NSA's first experiment log format records typed sensory batches at the operating
runtime boundary. Each batch includes the exact numeric signal payload and
caller-supplied elapsed time used by deterministic manual stepping.

## Format and integrity

The JSONL file starts with a schema-versioned experiment header. Each subsequent
line is an envelope containing a payload, previous-record SHA-256 digest and
current digest. The digest covers the previous digest plus canonical JSON of
the payload. This detects accidental edits, truncation/reordering and payload
tampering; it is an integrity chain, not a digital signature or authentication
mechanism.

Metadata must be JSON-compatible. Opaque device handles, image buffers and
non-serializable objects belong in a future external blob store, referenced by
stable content hashes rather than embedded in the event log.

## API

- `ExperimentRecorder(path, experiment_id=...)`: create a new file exclusively.
- `record_batch(signals, dt=...)`: append and flush one input batch.
- `read_experiment(path)`: verify the entire chain before returning batches.
- `replay_experiment(path, ready_runtime)`: replay verified batches through
  `NSAOperatingRuntime.step`.

Replay is deterministic only to the extent that the runtime implementation,
configuration, numeric backend and recorded inputs remain equivalent. The
recording currently does not capture hardware drivers, wall-clock scheduling,
random seeds for external components, model weights, or the full runtime
configuration. Those will be added to the experiment manifest before claiming
cross-machine reproducibility.
