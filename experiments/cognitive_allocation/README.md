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

## Memory retrieval and goal focus

`run_memory_goals.py`, `num_ctx` 4096, one model loaded at a time, one run.
Raw data: `results/cognitive_allocation_memory_goals.json`.

Retrieval: 65 records (60 verified facts, 5 newer wrong provisional ones), 20
questions worded like the records and 10 paraphrased.

| Model | Memory shown | Same wording | Paraphrased |
|---|---|---|---|
| 0.5b | all | 15/20 | 0/10 |
| 0.5b | retrieved | 20/20 | 0/10 |
| 3b | all | 18/20 | 6/10 |
| 3b | retrieved | 20/20 | 0/10 |

Retrieval fixed the errors on matching wording and cut the prompt from about
4000 to 340 characters, but lost every paraphrased question that the 3b model
could answer from the full list. It did not save time here: an unchanging
memory block is cached by the server (3b: 54 s for all, 60 s retrieved).

With embeddings (`--embed --retrieval-only`, all-MiniLM-L6-v2, default
`min_similarity` 0.3, not tuned). "Found" means the record holding the answer
was among those shown. Seeds 3 and 4 change the facts, not the question wording.

| Memory shown | Paraphrases found | 0.5b correct (seed 3, 4) | 3b correct (seed 3, 4) |
|---|---|---|---|
| all | 10/10 | 0, 1 | 6, 5 |
| word match | 0/10 | 0, 0 | 0, 0 |
| word match + embeddings | 6/10 | 4, 3 | 5, 4 |

All three found every same-worded record, and both retrieval arms answered those
20/20. Embeddings recover most paraphrases but still miss four in ten, so with a
memory this small, showing all of it keeps more answers reachable.

Raw data: `results/cognitive_allocation_retrieval_embed_seed{3,4}.json`.

Goal selection: name the highest-priority goal, 20 trials.

| Model | 30 goals shown | 3 goals shown |
|---|---|---|
| 0.5b | 0/20 | 18/20 |
| 3b | 5/20 | 7/20 |

Focus helps the choice, but the 3b model was still usually wrong among three.
The runtime already ranks by priority, so take the top goal from the runtime
rather than asking a model to compare numbers.

Goal restatement: over eight cycles of one incident, repeats merged (1-2 goals
retained from 8-14 emitted). The goals themselves were poor, often vague or a
copy of the event, and supplied ids were placeholders such as `none`, which the
runtime now ignores.

## End to end: incident diagnosis

`run_incident.py`. A service is failing; memory holds 48 dependency records; one
of its three dependencies is unhealthy and only a lookup says which. 16
scenarios, at most 5 steps, one seed, one run, both models loaded. Raw data:
`results/cognitive_allocation_incident.json`.

| Arm | Correct | Wrong answer | No answer | Lookups | Time |
|---|---|---|---|---|---|
| plain, 0.5b | 0 | 14 | 2 | 22 | 50 s |
| plain, 3b | 7 | 6 | 3 | 21 | 419 s |
| everything on | 9 | 5 | 2 | 15 | 349 s |
| everything on, no retrieval | 2 | 7 | 7 | 9 | 312 s |

- Everything on against plain 3b is two scenarios in sixteen. That is within
  what one run of this size can produce by chance.
- Retrieval mattered most. With it off, the other features did **worse** than
  the plain runtime. Which of them gets in the way was not isolated; the seeker's
  gain threshold and retry delay are candidates, given the fall in lookups.
- Wrong answers stayed common in every arm: models named a component no lookup
  had reported unhealthy, and one "correct" answer with everything on used no
  lookup at all. Nothing in the runtime checks an answer against evidence.
- The fast model contributed little here: 96 fast calls alongside 40 deep ones.
- Whether outcome history ever changed a depth choice was not recorded.

## Goal wording

Same eight-cycle incident, with a prompt that asks for an action starting with a
verb. The 3b model copied the event as its goal 14 times in 14 with the
text-matching prompt and 0 in 15 with the new one, keeping goals such as
`restart checkout service` and `check logs for error details`. Raw data:
`results/cognitive_allocation_goal_prompt.json`.

### With the evidence check

Arms ending `_checked` reject an answer unless a lookup reported that component
unhealthy. Two seeds, 16 scenarios each, both models loaded. Raw data:
`results/cognitive_allocation_incident_checked_seed{3,4}.json`.

| Arm | Correct (seed 3, 4) | Wrong answer | No answer | Lookups |
|---|---|---|---|---|
| plain 3b | 7, 7 | 6, 5 | 3, 4 | 21, 20 |
| plain 3b, checked | 9, 8 | 0, 0 | 7, 8 | 42, 33 |
| everything on | 9, 8 | 5, 5 | 2, 3 | 15, 11 |
| everything on, checked | 9, 7 | 0, 0 | 7, 9 | 16, 15 |

- The check turned wrong answers into "no answer". Zero wrong is expected, since
  the check is exact and the tool is truthful.
- The plain runtime looked up more after a rejection; with everything on it did
  not. The seeker's retry delay is a likely reason, not tested.
- Pooled, everything on against plain 3b is 17 against 14 of 32 unchecked and 16
  against 17 checked. No benefit of the whole is established.
- With everything on, the outcome-based rule did fire: 13 depth choices across
  the two unchecked runs were made because agreed answers had been wrong.

## Held-out evaluation (seeds 101-103)

`run_evaluation.py`, frozen at `f837f92` before these seeds were run. Four task
shapes, 120 cases per arm, qwen2.5 0.5b and 3b. Raw data:
`results/cognitive_allocation_evaluation.json`.

| Arm | Correct of 120 | 95% interval | Wrong answer | No answer | Difference from plain 3b (95%) | p (Holm) |
|---|---|---|---|---|---|---|
| plain 3b | 40 (33%) | 26-42% | 50 | 30 | | |
| plain 3b, evidence check | 34 (28%) | 21-37% | 3 | 83 | -5 (-13, +3) | 0.87 |
| **3b with retrieval only** | **88 (73%)** | 65-80% | 15 | 17 | **+40 (+30, +50)** | 1e-10 |
| reason-and-act | 35 (29%) | 22-38% | 50 | 35 | -4 (-15, +7) | 0.87 |
| everything on | 54 (45%) | 36-54% | 47 | 19 | +12 (-1, +24) | 0.46 |
| everything on, evidence check | 32 (27%) | 20-35% | 1 | 87 | -7 (-18, +4) | 0.87 |
| random routing | 53 (44%) | 36-53% | 40 | 27 | +11 (-1, +23) | 0.46 |
| without retrieval | 27 (23%) | 16-31% | 65 | 28 | -11 (-20, -2) | 0.21 |
| without seeker | 68 (57%) | 48-65% | 38 | 14 | +23 (+12, +35) | 0.003 |
| without agreement check | 59 (49%) | 40-58% | 37 | 24 | +16 (+3, +28) | 0.15 |
| without goal focus | 53 (44%) | 36-53% | 44 | 23 | +11 (0, +22) | 0.43 |

- **Retrieval alone beats everything on by 28 points** (95% 18-38). Most of the
  runtime's added machinery costs accuracy on this task.
- The agreement allocator did no better than random routing with the same share
  of deep calls (45% against 44%).
- Removing retrieval from the full runtime loses 22 points. It is the one part
  shown to help.
- Removing the seeker gained 12 points over everything on (95% 2-22), not
  significant after correction (p 0.19).
- The evidence check cut wrong answers (47 to 1) and also correct ones (54 to
  32). The earlier result, where correct answers held, did not carry over. Its
  "no fault" rule needs three healthy reports.
- A common failure is answering "no fault" without any lookup (27 of 120 with
  everything on). Two agreeing fast samples do not catch it.
- Two-hop tasks fail in every arm (at most 30%).
- Intervals on differences are about 10-12 points either side, so differences of
  10 points are not reliably separable.
- Comparisons other than against plain 3b were chosen after seeing the data.

### The same evaluation through the governance kernel

`--governed`, at `941b529`, same 120 cases. Raw data:
`results/cognitive_allocation_evaluation_governed.json`.

| Arm | Correct, direct | Correct, kernel | Cases with the same answer |
|---|---|---|---|
| retrieval only | 88 | 88 | 120 |
| everything on | 54 | 60 | 102 |

With a stand-in model whose reply depends only on its prompt, both paths sent
identical prompts and produced identical rows in all ten arms tried (random
routing excluded). The difference in the full arm therefore starts in the model
server's replies, not in the kernel. It also shows that rerunning the full arm
on the same cases can move by about 6 of 120, so smaller gaps between its
variants mean little.

## Offline persistent comparison

The [development report](../../results/cognitive_allocation_persistent_offline_dev_1_2_3.json)
uses prompt rules and lexical retrieval, not an LLM or embeddings. Its
`commit` field names the base revision before the local offline changes.
Reproduce the comparison with a new output path:

```sh
python -m experiments.cognitive_allocation.run_evaluation --offline --governed \
  --seeds 1 2 3 --per-shape 10 --max-steps 5 \
  --arms plain_deep retrieval_deep react persistent_retrieval persistent_adaptive \
  --out results/offline-reproduction.json
```

Plain and ReAct each solved 120/120. Retrieval and both persistent variants
each solved 93/120 and abstained on 27 two-hop cases. No arm gave an incorrect
answer. This checks the execution paths, not model performance. It doesn't
test the separate `learn_from_evidence` option or external agent frameworks.

## Linked retrieval (development seeds 20–22)

The [report](../../results/cognitive_allocation_linked_retrieval_qwen_dev20_22.json)
compares plain retrieval with `linked=True` on 120 cases at `c43c491`, using
Qwen 2.5 3B. `--reuse-replies` gives identical requests identical answers, so
don't compare the recorded times.

| Arm | Correct | Two-hop | Wrong | No answer | Model calls |
|---|---|---|---|---|---|
| `retrieval_deep` | 85 | 6/30 | 18 | 17 | 334 |
| `linked_retrieval_deep` | 97 | 20/30 | 16 | 7 | 320 |

The paired difference is 10 points (95% interval 2.5 to 18.3, p = 0.029). On the
other 90 cases, linked retrieval solved two fewer. The linking rule was designed
on this task's record wording (seeds 5–14), so these results don't show that it
helps on other data. They're development results, not held-out confirmation.

`persistent_retrieval` sends the same prompts as `retrieval_deep`. Differences
between them in the earlier live reports come from the model server, not from
persistence: on seeds 104–106 their answers differ in 34 of 120 cases. Read
other gaps from those runs with that variation in mind.

## Seeker diagnosis (development seed 1)

On December 21, 2026, we compared 40 generated incidents per condition
with a five-step limit. In the first four rows, fast samples can agree on
lookups but cannot supply final answers. Gain is the minimum expected
information gain, and retry is the number of cycles before a repeat lookup.

| Routing | Gain | Retry | Correct | Wrong | Lookups | Fast calls | Deep calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fast lookups | 0.5 | 8 | 18 | 5 | 47 | 298 | 148 |
| Fast lookups | 0.5 | 1 | 18 | 5 | 47 | 298 | 148 |
| Fast lookups | 0 | 8 | 28 | 4 | 77 | 232 | 111 |
| Fast lookups | 0 | 1 | 28 | 4 | 84 | 232 | 111 |
| Always deep with seeker | 0.5 | 8 | 18 | 5 | 47 | 0 | 149 |
| Always deep with seeker | 0 | 1 | 28 | 4 | 84 | 0 | 116 |
| Retrieval only | n/a | n/a | 30 | 4 | 73 | 0 | 107 |

All three 28-correct conditions returned the same answers, including abstentions.
Lowering the gain threshold alone reproduced the improvement. Shortening the
retry delay alone did not. With both changes, removing fast sampling saved 232
fast calls but added five deep calls. Call counts are not token or time costs.

The next candidate was always-deep routing with gain 0 and retry 8, the
`deep_low_gain` arm. The section below reports it. Keep retrieval only as the
reference and leave runtime defaults unchanged.

Raw development runs: [baselines](../../results/cognitive_allocation_diagnosis.json),
[routing variants](../../results/cognitive_allocation_diagnosis_variants.json),
and [seeker variants](../../results/cognitive_allocation_seeker_ablation.json).

## Low-gain candidate (development seeds 2–4)

`deep_low_gain` against `retrieval_deep` on the same 40 cases per seed, through
the governance kernel. Seed 2 was run on December 21, 2026 and seeds 3 and 4 on
December 28, 2026.

| Seed | Retrieval only | `deep_low_gain` |
|---|---|---|
| 2 | 36 | 30 |
| 3 | 29 | 25 |
| 4 | 28 | 27 |
| Total of 120 | 93 | 82 |

Raising the seeker's appetite for lookups improved the full runtime on seed 1 but
did not bring it level with retrieval alone: it was behind on each of these three
seeds. A difference of this size is close to the run-to-run variation seen
elsewhere in this experiment, so read it as "no gain", not as a measured loss. No
held-out seeds were spent on this candidate.

Raw runs: [seed 2](../../results/cognitive_allocation_low_gain_dev2.json) and
[seeds 3 and 4](../../results/cognitive_allocation_low_gain_dev3_4.json).
