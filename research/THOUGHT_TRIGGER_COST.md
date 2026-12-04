# When should the language model think? Trigger cost experiment

`experiments/organic/thought_trigger_cost.py` (results: `experiments/organic/results/thought_trigger_cost.json`).

**Setup.** Five synthetic 10-minute scenes at 5 frames/s: calm, 6 bursts of movement (4 s) and 3 single sudden events ("person appeared") per scene, 45 events in total. Signals go through the real operating runtime (prediction error and novelty come from the core); the language model is a stub that only counts calls, so this measures when the model would be woken, not the quality of what it says. A call catches an event if it starts within 6 s of its onset. The periodic baseline gets the same number of calls as NSA at a random phase (mean over 30 phases).

| Policy | Model calls (5 scenes) | Events caught (of 45) | Calls away from any event |
|---|---|---|---|
| Call on every frame | 15,000 | 45 | 14,900+ |
| Periodic, same budget as NSA | 45 | 2.8 | ~24 |
| Surprise trigger (leaky integrate-and-fire, refractory 20 s) | 45 | 38 | 7 |

At 5 s per call (measured 3.8-7.5 s for qwen2.5:3b on this CPU, not re-timed here) that is about 0.8 model-minutes per scene against 250.

**What this does and does not show.**
- It supports H1/H3 from the design notes for *when to call the model*: the same call budget catches ~13x more events than a timer, and ~330x fewer calls than per-frame calling still catches 84%.
- Sudden single-frame events were missed completely (0/15) until discrete perception events got their own drive (+1.0, except typed text). That tuning was made after seeing this scene, so the 84% is optimistic; a fresh scene generator is needed before trusting the exact figure.
- Bursts are caught 21-24 of 30 depending on the run. Results vary a little between runs because the runtime batches asynchronously.
- The scenes are synthetic, with one sensor and a 20 s refractory period; real webcam noise could be harder. Not tested: audio, several sensors competing, long calm drift.
