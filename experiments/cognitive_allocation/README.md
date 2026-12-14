# Cognitive allocation on live models

`run_ollama.py` compares fixed-fast, fixed-deep and adaptive allocation, and
probes whether real models fill information needs well enough to be acted on.

```bash
python -m experiments.cognitive_allocation.run_ollama --deep-reason --out results/out.json
```

## Results

qwen2.5:0.5b (fast) and qwen2.5:3b (deep), CPU, `num_ctx` 2048, 40 generated
tasks (20 easy, 20 hard), one seed, one run of each configuration.

| Arm | Accuracy | Hard tasks | Call time | of which model loading |
|---|---|---|---|---|
| fixed fast | 60% | 25% | 13 s | 1 s |
| fixed deep, answer only | 58% | 15% | 61 s | 4 s |
| fixed deep, reasoning first | 90% | 80% | 201 s | 3 s |
| adaptive, deep answer only | 63% | 25% | 34 s | 15 s |
| adaptive, deep reasoning first | 63% | 25% | 56 s | 17 s |

Raw data: `results/cognitive_allocation_ollama.json` (answer only) and
`results/cognitive_allocation_ollama_reasoning.json` (reasoning first).

**The adaptive policy did not work.** The fast model reported confidence 1.0 on
all 40 tasks while being right on 60%, so after the first step the policy always
saw zero uncertainty. It chose fast for every hard task. Deep had only five
resolved predictions by the last task, so the error comparison never applied.

A bigger model that had to answer immediately was not better than the small one.
The gain came from letting it reason.

With one model loaded at a time, switching depth costs a reload.

### Agreement check

The fast model answers twice (greedy, then temperature 0.8); differing answers go
to the deep model. Deep reasons first. Seed 3 is the task set above; seed 4 was
not used while designing the check.

| Seed | Arm | Accuracy | Deep share | Call time | of which model loading |
|---|---|---|---|---|---|
| 3 | fixed fast | 60% | 0% | 13 s | 1 s |
| 3 | fixed deep | 90% | 100% | 213 s | 3 s |
| 3 | adaptive, self-reported confidence | 63% | 13% | 57 s | 18 s |
| 3 | adaptive, agreement | 90% | 55% | 246 s | 80 s |
| 4 | fixed fast | 55% | 0% | 13 s | 1 s |
| 4 | fixed deep | 90% | 100% | 198 s | 3 s |
| 4 | adaptive, self-reported confidence | 60% | 13% | 48 s | 15 s |
| 4 | adaptive, agreement | 85% | 43% | 184 s | 56 s |

Raw data: `results/cognitive_allocation_ollama_agreement_seed{3,4}.json`.

The check flagged 16 of the fast model's 16 wrong answers on seed 3 and 17 of 18
on seed 4, so it finds the hard tasks that self-reported confidence missed.

It does not yet save much time. Excluding model loading it used about 20% (seed 3)
and 35% (seed 4) less than always-deep, but reloading on every switch, forced by
keeping one model resident, erased that on seed 3 and left about 7% on seed 4.

### Both models loaded

Same tasks with `OLLAMA_MAX_LOADED_MODELS=2`. Available memory stayed above
5.2 GiB.

| Seed | Arm | Accuracy | Call time |
|---|---|---|---|
| 3 | fixed deep | 90% | 205 s |
| 3 | adaptive, agreement | 87.5% | 133 s (35% less) |
| 4 | fixed deep | 90% | 196 s |
| 4 | adaptive, agreement | 82.5% | 112 s (43% less) |

Raw data: `results/cognitive_allocation_ollama_both_loaded_seed{3,4}.json`.

Agreement accuracy was one task in forty lower than in the one-model runs on
each seed, although the settings and fixed arms were unchanged, so treat
differences of that size as noise. The saving costs 2.5 to 7.5 points of
accuracy against always-deep.

## Information seeking

| Model | Needs sought | Answered correctly after seeking |
|---|---|---|
| qwen2.5:0.5b | 3 / 8 | 2 |
| qwen2.5:3b | 6 / 8 | 6 |

Inspected misses scored their own need's information gain between 0 and 0.25,
below the seeker's threshold, or named no capability. The 0.5b model also
invented port numbers instead of asking.

## Not tested

Goal focus and memory retrieval have no live-model measurement.
