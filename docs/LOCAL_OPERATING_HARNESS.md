# NSA Local Operating Harness

The harness exposes the continuous sensory runtime through a small HTTP API and
browser dashboard. It does not import the legacy model proxy or invoke an LLM.

## Install and run

Install the lightweight optional dependency group:

```bash
pip install -e ".[harness]"
python -m nsa.server.operating_api --dimension 32 --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/`. The standalone process creates an empty
`PersistentCognitiveState` and a fresh `NSAOperatingRuntime`; click **Start
runtime** before publishing events.

To bind to a non-loopback interface, set a strong token (at least 24 characters)
and configure TLS/network access controls at the deployment edge:

```bash
export NSA_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m nsa.server.operating_api --host 0.0.0.0
```

Paste the token into the dashboard's API token field. It is stored in browser
local storage. The dashboard shell itself is public, but all runtime data and
control endpoints require the bearer token when configured. Do not expose this
prototype directly to the public internet.

## API

- `GET /health`: lifecycle health.
- `GET /metrics`: event, batch, attention, proposal and timing counters.
- `GET /state`: detached CCE soft-state snapshot.
- `GET /regions`: immutable per-source/modality region telemetry.
- `POST /runtime/start`, `POST /runtime/stop`: lifecycle control.
- `POST /signals`: enqueue a typed numeric feature vector.

Example signal:

```json
{
  "source": "camera-front",
  "modality": "vision",
  "values": [0.12, 0.7, 0.31, 0.05],
  "timestamp": 1796390100.25,
  "confidence": 0.95,
  "salience": 0.8,
  "sequence": 1,
  "metadata": {"encoder": "rgb-statistics-v1"}
}
```

The vector is a feature representation, not a raw image or semantic
understanding. A camera/microphone capture process and calibrated encoders are
not included yet. Keep device capture in separate adapters that publish
validated `NeuralSignal` values.

## Region telemetry

Each region is keyed by source and modality and reports feature dimension,
update count, last timestamp, leaky-field state, mean prediction error and
estimated feature velocity. These are engineering diagnostics for the current
handcrafted baseline, not evidence of learned semantic perception.

## Experiment recording

Use `ExperimentRecorder` to record exact numeric input batches and caller-
supplied `dt`, then use `replay_experiment` against a fresh runtime. The
SHA-256 chain detects accidental or malicious modification of the file, but
does not authenticate its author. Reproducibility still requires matching
runtime code, configuration and numerical environment.

## Optional physical sensor capture

Install device support separately from the core and API:

```bash
pip install -e ".[capture]"
```

A host process can connect live devices directly to the runtime:

```python
import asyncio
from nsa.runtime.cce_persistent_state import PersistentCognitiveState
from nsa.runtime.operating_runtime import NSAOperatingRuntime
from nsa.sensory.capture import CameraCapture, MicrophoneCapture

async def main():
    runtime = NSAOperatingRuntime(PersistentCognitiveState(32))
    runtime.start()
    camera = CameraCapture(device=0, fps=2.0, width=320, height=240)
    microphone = MicrophoneCapture(sample_rate=16_000, window_seconds=0.25)
    camera_task = asyncio.create_task(camera.run(runtime.publish))
    microphone_task = asyncio.create_task(microphone.run(runtime.publish))
    try:
        await asyncio.sleep(30)
    finally:
        camera.stop()
        microphone.stop()
        await asyncio.gather(camera_task, microphone_task)
        await runtime.stop()

asyncio.run(main())
```

Camera capture requires an accessible OpenCV camera device; microphone capture
requires a working PortAudio input device. Device enumeration and calibration
remain host-specific. Capture runs locally and emits low-level numeric features;
no raw media is sent to the API and no cloud service is contacted.
