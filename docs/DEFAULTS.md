# What is on by default

The aim is not to switch everything on. Each part should act only where it helps, so
that a new install gets the best setup known. A part is on by default when a recorded
run shows it helps and its known costs are dealt with. Pass `None` to turn one off.

## On

| Part | Why |
|---|---|
| Memory retrieval (`retriever`) | Qwen 3B on 120 held-out incident cases: 88 correct with it, 40 without |
| Goal and need focus (`focus`) | Naming the top goal among 30: 18 of 20 with it, 0 of 20 without (0.5B); 7 and 5 (3B). No effect in the incident cases (54 and 53 of 120) |
| Averages of the model's judgements (`appraiser`) | Trend questions: 75 of 80 with them, 40 without, 33 with the order shuffled (Qwen 0.5B, seed 41) |

What had to be fixed first:

- **Retrieval hid what it could not find.** Asked in other words, it showed nothing or
  the wrong part. It now narrows memory only when a distinctive word or a close
  embedding matched, and otherwise shows all of it.

  | Memory shown (65 records, seed 5) | Same wording, 0.5B / 3B | Other wording, 0.5B / 3B |
  |---|---:|---:|
  | All of it | 13 / 19 of 20 | 3 / 5 of 10 |
  | Word match only | 20 / 20 | 0 / 0 |
  | **Default** | **20 / 20** | **3 / 5** |

  Questions in other words are therefore no worse than before, and no better.
- **Retrieval missed facts one step away.** When one memory only points to the one that
  matters, the second was not found. It now follows one link. In four worlds worded
  differently from the task the rule was built on, both records were found in 200 of
  200 two-step questions, against 5 before, with no one-step question lost
  (`experiments/cognitive_allocation/linked_wording.py`; no model answers there).
- **The averages distracted from factual questions.** They are now mentioned only when
  the question asks how things are going. Fact recall with and without them is now
  the same: 33, 31 and 40 of 40 by phrasing (seed 13). On questions written before the
  check was run on them, it was right for 20 of 20 trend questions and 20 of 20 others.

Side effects to know about: an information need that is not raised again expires after
eight cycles, repeated goals merge, and judging costs one short model call for each
observation. Only models with a `judge` method are used as judges; today that is
`LatentTransformersModel`. Text backends such as Ollama are not asked to judge.

## Off, and why

| Part | Evidence | What would change it |
|---|---|---|
| Information seeker | Removing it raised the full setup from 54 to 68 of 120 | A version that beats retrieval alone |
| Fast and deep allocator | No better than random routing (54 and 53 of 120) | A better signal; confidence and surprise are untested |
| Agreement check | Removing it: 59 against 54, within noise | A clear gain |
| Evidence check | Wrong answers fell from 47 to 1, correct ones from 54 to 32 | Needs a check written for the application; worth it where a wrong answer is costly |
| Anticipation | 91 against 89 of 120 for retrieval | A gain larger than noise |
| Geometry, holographic field | Holographic recall found 136 of 200, word matching 155 | A use where they win |

Numbers come from the [evaluation report](../experiments/cognitive_allocation/README.md),
[consolidation notes](CONSOLIDATION.md) and [latent state](LATENT_STATE.md).

## Next: use each part only where it helps

Ideas, not results. Each must beat retrieval alone on fresh cases.

1. Evidence check: look the fact up and try again, instead of giving no answer.
2. Seeker: only when memory has no clear match for the question.
3. Deeper thinking: when confidence falls or surprise rises.
4. Vector memory: only when the original text is gone.
