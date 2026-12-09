# Using the sensory backend from another project

Everything that senses, remembers and decides now lives on the server. The web page is only one client: it captures camera frames, microphone bands and runs an optional object detector, and posts them. Any program can do the same.

## What runs where

| Piece | Where | Module |
|---|---|---|
| Frame perception (motion, regions, foreground, direction, waving, bouncing, lights, scene change) | server | `nsa/sensory/vision.py` |
| Sound labels from band energies | server | `nsa/sensory/audio.py` |
| Object events (appeared, left, moved) from raw detections | server | `nsa/sensory/objects.py` |
| Debounced presence ("a person has been in view for 3 minutes") | server | `nsa/server/presence.py` |
| Prediction error, attention, thought trigger, habituation, expectations, watches | server | `nsa/runtime/`, `nsa/server/assistant.py` |
| System 1 (instant, model-free answers that learn) | server | `nsa/server/system1.py` |
| Language model (only for what System 1 does not recognise, and questions) | server, via Ollama | `nsa/server/assistant.py` |
| Camera / microphone capture, object detector (coco-ssd) | client | the page, or your own code |

## HTTP surface (JSON, optional bearer token)

| Call | Body | Returns |
|---|---|---|
| `POST /runtime/start`, `/runtime/stop` | | state |
| `POST /frames` | `{source, frame: base64 of 80x60 gray uint8, timestamp, sequence, reset}` | percept: `label, detail, motion, cells, box, fg, v` |
| `POST /detections` | `{source, predictions: [{class, score, bbox: [x,y,w,h]}], width, height, timestamp}` | stable events |
| `POST /audio` | `{source, bands: [32 floats 0..1], level, timestamp, sequence}` | `label, detail` |
| `POST /signals` | any numeric vector with metadata `{label, detail, discrete}` | for sensors that already know what they saw |
| `GET /thoughts?since=<id>` | | thoughts (`system: 1` = instant, no model) |
| `POST /ask`, `/watches`, `/teach` | question / phrase / what is happening now | answer / watch / learned |
| `GET /assistant` | | status: potential, model calls, System 1 stats, presence, load |

Python: `from nsa.client import NSAClient` wraps these (see the docstring). To embed instead of calling over HTTP, build the app yourself with `nsa.server.operating_api.create_app(runtime, assistant=SensoryAssistant(backend, system1=True, settle_seconds=5.0))`. `backend` is anything with `generate(prompt, **kwargs) -> str`.

## Adapting it

- **Another sensor:** make a function that returns a label plus a short detail and post it with `/signals` (`discrete: true` for one-shot events). Perception modules are plain Python with no server dependencies.
- **Another language model:** pass any backend with `generate()`; nothing else in the pipeline depends on a model.
- **Your own detector:** post its detections to `/detections` (any class names; the tracker is generic).
- **Teaching:** `POST /teach` right after something happens names that situation; System 1 recognises it next time with no model call.

## Background and summaries

`VisionPerception(warmup=15, refresh_every=150, still_frames=25)` controls the camera warm-up, the periodic background refresh (frames; 150 is 30 s at 5 fps) and ghost removal. A person sitting very still is absorbed into the background too; use the object detector for presence. `SensoryAssistant(summary_every=120.0)` sets how often a recap of counted facts is written, without the model (0 turns it off).

## Recording and replay

The server writes the session log and, beside it, the raw 80x60 frames (`logs/operating/session-*.frames`, capped at 150 MB, everything stays local). `experiments/arena/replay_frames.py` replays them through perception, the runtime and the language layer, and `experiments/arena/replay.py` replays the label log.

## Limits

Frames are 80x60 gray: fine for motion, direction and presence, not for reading text or faces. One camera per `source` name. The thresholds were tuned on synthetic scenes and one person at a desk.
