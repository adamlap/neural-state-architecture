# Arena: self-improvement loop and its log

`make arena` (perception + pipeline, no model, about 15 s) and `make arena-language MODEL=qwen2.5:3b` (adds real thoughts judged by rules) run synthetic scenarios through the **real** code: the dashboard's JavaScript perception under node, the real operating runtime (real prediction error) and the real language layer. Each run is appended to `experiments/arena/history.jsonl` with the git revision, and the script flags any criterion that got worse than in the best earlier run.

The loop: run, read the failures, change the code, run again, keep the change only if the score rises without regressions.

Scenarios (5 seeds each, with jittered speed, size, contrast and phase so no single tuned example can pass): still, camera noise, slow light drift, brightness flicker, lights on/off, waving (0.8-1.6 Hz), walking right/left, slow walking, enter-and-stay, small fast object. Criteria cover perception (no false alarms, right direction, walking not mistaken for waving), the pipeline (never wakes the model on calm scenes, wakes it within 10 s of an event, recognises a repeated situation instead of re-asking) and, with a model, whether the thought matches what happened and avoids template echoes, invented groups or identities, and wrong direction.

## Rounds

| # | Change made because of a failure | Score |
|---|---|---|
| 1 | baseline (8 perception + 12 pipeline criteria) | 17/20 |
| 2 | slow walkers missed: foreground-velocity movement fallback. Lights-on and scene changes never woke the model: marked as one-shot events. A small object crossing the room never woke the model: sustained activity adds trigger drive | 19/20 |
| 3 | direction reported only 57% of the time: lower speed threshold | 20/20 |
| 4 | arena hardened (5 seeds, jitter, 10 new criteria); slow walkers failed 3 of 5 seeds | 29/30 |
| 5 | slow walkers: foreground displacement averaged over 5 frames | 30/30 |
| 6 | first real-model run passed a lenient judge; a stricter judge (specific facts, no invented groups, direction) exposed that direction was missing from the log: direction added to the digest | 32/33 |
| 7 | still inconsistent (3B said "walking" for waving, "people entering" for one walker): the lower layers now write a plain-language summary ("repeated side-to-side motion, the way a hand waves"; "something moved right, from the middle-left to the middle-right") that the model is asked to base its sentence on | 30-32/33 |
| 8 | grounding check: a sentence naming a kind of thing the log never mentioned (animal, pet, group, people) is regenerated once, firmly | 28-31/33 |
| 9 | thoughts fired before waving could be recognised: settle window 3 s to 5 s; latency measured from the event rather than the scenario start; judge accepts a correct "from the middle-left" | 31-33/33 |
| 10 | System 1 (`nsa/server/system1.py`): a learnable nearest-prototype classifier over motion features answers waving, walking, bouncing and lights with a sentence template and no model call; it abstains on novel patterns (circling) and the model answers those, then System 1 learns the answer. New scenarios: bouncing, circling. Found on the way: episodes arrive out of order, so a run's end must be its latest end; waving needs 3 s before it can be told from a walk's first sweep | 47/47 (3 runs) |

## What is solid and what is not

- **Perception and pipeline: 30/30 criteria across 5 jittered seeds.** My first perception tuning fitted my own scenarios (20/20 became 29/30 as soon as I added jitter and new scenarios), so the hardened number is the one that counts. The frames are still synthetic (textured background, ellipses, simple noise). Real cameras add auto-exposure, compression, reflections, several people and clutter, none of which is modelled.
- **Language is not reliable at 3B.** Over about nine real-model runs the three language criteria passed between 1 and 3 times per run (sampling noise). The failures are the model's: it guesses identities, invents durations, or describes only the first seconds. The summary, grounding retry and settle changes raised the typical result from roughly 1 of 3 to roughly 2 of 3. A larger model, or a deterministic template for the common cases, is the next lever. The keyword judge can be wrong in both directions.
- The arena found a real timing bug in earlier work: a 20 s refractory period plus a 3 s settle made the model look before waving (which takes about 3 s to recognise) had been recognised.

## System 1 (round 10)

- Per situation the model-call count for waving, walking left/right, bouncing, lights on/off is 0 (both repetitions), answered 0-4.5 s after the event; before, each took one call of several seconds. Circling (never seen) goes to the model once, and the second time System 1 answers from what it learned.
- The criteria for System 1 were written by me with the prototypes and templates in the same sitting, and the frames are synthetic: this shows the mechanism works, not that it generalises. Prototype radii/weights have not been tuned on real recordings.
- A learned answer is the model's sentence replayed verbatim, so a wrong model answer is repeated until someone re-teaches it (the Teach box overrides).

## Real-session replay and the rest of the list (round 11)

- `experiments/arena/replay.py` replays a recorded session through the language layer with a stub model. On the first real log (294 s, 849 signals, a person seated at the desk) the trigger alone would have called the model 10 times; with System 1 it calls it once. System 1 mostly said "a little movement in the centre" (suppressed when repeated), plus a few direction and waving answers. I have not checked those answers against what you actually did, so the number shows fewer calls, not that the answers were right.
- Expectations now need a match to survive 2 s without being taken back ("person left" then "person appeared" cancels), which is the flicker fix. Tested with a scripted flicker; not measured against a live detector.
- Sensor text is sanitised before it reaches memory or any prompt: control characters removed, 80 characters, and text that reads like an instruction ("ignore previous instructions", role tags) is withheld. Red-team tests cover label and detail injection. This is a pattern filter, so a paraphrased attack can pass; the real protection is still that the model cannot act and its output is untrusted.
- Interoception: model latency and backlog are tracked (`status.self`); a slow model makes the trigger up to 4x more patient.
- Sleep: idle consolidation compresses episodes older than 10 minutes into one summary line (raw episodes dropped). Not measured against question accuracy yet.
- Embedding slot: `EmbeddingIndex` (cosine nearest name with abstention) exists and is tested on toy vectors. No embedding model is wired in, so nothing real was measured; that needs a browser model plus your recordings.
- Reply length limit cut from 160 to 100 tokens; prefix caching is left to Ollama (the system prompt is already constant). Neither was benchmarked.

## First live session analysis (round 12)

Your live log (person at desk, 357 s) showed: (1) the trigger was saturated: potential sat at 1.2-1.9 almost the whole time, because "still scene" and "movement in the centre" kept flipping (+0.25 each flip) and sustained activity kept adding; it behaved as a 20 s metronome, not a surprise detector. Fixed: a label change only counts if that label was not seen in the last 10 s, and the sustained-activity bonus stops after 10 s of continuous activity. (2) Four "lights got brighter/darker" events in 10 minutes were a body moving close to the camera shifting the mean brightness. Fixed: lights need at least half the pixels to change in the same direction; arena scenario `body_close` fails without the fix and passes with it. Not yet solved: waving at the desk produced both side-to-side and up-and-down labels (System 1 answered at 0.08 confidence), and thoughts are still mostly motion descriptions rather than interpretation.

## Perception moved to the backend (round 13)

The dashboard's JavaScript perception was ported to `nsa/sensory/vision.py`. Before deleting the JavaScript I ran both on all 3700 arena frames (5 seeds, 14 scenarios): labels and details were identical on every frame. The arena now generates frames in node and scores the Python port, still 48/48. The browser sends frames to `POST /frames`; the same endpoint serves any other client. Not verified: the new thin client in a real browser (capture, base64 upload at 5 fps, overlay drawing from the response); the arena and unit tests do not exercise it.

## Second live session (round 14)

A dim room (mean brightness 0.14). The camera's first frame was nearly black (0.02) and became the background, so 37-41% of a still picture counted as foreground. Fixes: during the first 15 frames a one-way brightness shift over much of the picture relearns the background; a motionless large foreground is absorbed after 5 s; and the background is refreshed every 30 s at a calm moment. On the recorded frames the foreground share during the still period fell from 0.38 to about 0.02. Rapid brighter/darker is now one "light flickered" event (lights answers wait 2 s); a first sighting reads "a person is in view"; the System 1 counter counts answers, not checks; and every 2 minutes with at least two events the model writes a short summary (not yet run with a real model). Found while testing: the one-shot list named features instead of situations, so appeared/left/scene answers were waiting 5 frames.

## Third live session (round 15)

About 145 s of video. Found: two very likely false "person left" thoughts (the detector lost a person who was still moving), the light coming on and 4 s of repeated movement never mentioned (dropped in the 20 s quiet period), and a 3B summary that invented "walking" and "about a minute". Changes: important events (lights, a person or pet arriving or leaving, repeated movement) are answered by System 1 afterwards if no thought covered them; "left" needs 10 s without the detector seeing it and no movement in view; the recap is counted facts that the model may only reword (new numbers or guessing words are rejected); the background is relearned once light has settled. Replaying the recorded frames plus the logged detector events with a stub model: the early "left" is gone, the light and up-and-down movement are reported, 19 thoughts instead of 6 with 3 model calls. Not checked: whether the waving and up-and-down reports match what the person did, or how a real model rewords the recap. "A chair is in view" is still reported.

Follow-up (round 16): the model's rewording of the recap was rejected on the next live run and added nothing, so the recap no longer calls the model. Its period now starts when sensors come on rather than when the server's timer first ran (a recap after under a minute of video had claimed "the last 2 minutes").
