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
| Copying the log line first, in the sensory assistant (`quote_first`) | 103 of 120 log questions right with it, 91 without (3B, p = 0.008). Only for models of 3B and up |

What had to be fixed first:

- **Retrieval hid what it could not find.** Asked in other words, it showed nothing or
  the wrong part. It now narrows memory only when a distinctive word or a close
  embedding matched. On a weak match, it now shows the last `max_records`
  eligible entries (five by default). This limits records, not tokens. The
  table below predates that limit and used all eligible entries on a miss.

  | Memory shown (65 records, seed 5) | Same wording, 0.5B / 3B | Other wording, 0.5B / 3B |
  |---|---:|---:|
  | All of it | 13 / 19 of 20 | 3 / 5 of 10 |
  | Word match only | 20 / 20 | 0 / 0 |
  | **Default** | **20 / 20** | **3 / 5** |

  The bounded fallback can omit an older fact. In other wording, the expected value
  was among the five shown for 39 of 200 questions (seeds 1 to 20, no model), partly
  by coincidence. Searching by meaning helps, see below.
- **The averages distracted from factual questions.** They are now mentioned only when
  the question asks how things are going. Fact recall with and without them is now
  the same: 33, 31 and 40 of 40 by phrasing (seed 13). On questions written before the
  check was run on them, it was right for 20 of 20 trend questions and 20 of 20 others.
- **Copying a line first was not enough.** The 3B model often copied the right event with
  the time of its neighbour, and answered lists from an incomplete copy. NSA now compares
  the copy with the log. One line: if it is not there word for word, the question is asked
  again with the real line. Several lines: it is asked again with the plain prompt. None:
  "I did not observe it" stands.

  | Unseen questions (3B, seeds 104 to 107) | Plain prompt | Line first, checked |
  |---|---:|---:|
  | One fact | 29 of 40 | 36 of 40 |
  | A list | 23 of 40 | 27 of 40 |
  | Never happened | 39 of 40 | 40 of 40 |

  Lists get the same prompt either way, so that difference is chance. An earlier version
  that used copied lists scored 72 against 70 of 90 and was rejected. On 36 development
  cases, copying (that version) made 1.5B worse (18 against 23) and 0.5B too (8 against
  11): they copy some line even for things that never happened. Models above 3B are
  untested. A corrected line or a list costs a second model call.
  (`experiments/cognitive_allocation/assistant_quote.py`)

  The current assistant also returns `evidence_status`. In quote mode, a
  missing source for a specific answer or a conflicting `HH:MM:SS` time on
  a single line suppresses the answer (`unsupported`). A verbatim answer
  can be `supported`. Other free text is `unverified`, and an explicit
  denial without digits, such as "None of the log lines mention applause", is
  `abstained` and kept. Replayed on the 120 answers above, the checks held back 4 wrong
  and 4 right ones. Matching text does not establish
  that the line answers the question. The historical scores above predate
  these checks.

Side effects to know about: an information need that is not raised again expires after
eight cycles, repeated goals merge, and judging costs one short model call for each
observation. Only models with a `judge` method are used as judges; today that is
`LatentTransformersModel`. Text backends such as Ollama are not asked to judge.

## Bounding recalled memory

Fresh observation strings and the `text` field of mappings help select memory
for the next step. A failed proposal leaves previously admitted cues available
for retry. A successful step consumes those cues, not the observations. Local
governed checkpoints preserve pending cues while the observations remain stored.

To limit memory content, pass a counter for your model to the retriever:

```python
retriever = MemoryRetriever(
    max_records=5, fallback=True, max_content_tokens=512, count_tokens=count_tokens,
)
```

The optional ceiling sums the token count of each selected record's content.
It excludes framing, tools, observations and the rest of the request. Oversized
records are skipped whole so smaller ones can fit. Storage does not change.

With an embedder and long or many records, such as past conversations, add
`by_meaning=True`: shared everyday words then no longer outrank a closer meaning.

## Showing state to a text model

A text model needs NSA's state as a prompt. `render_context` writes it: the memories
the runtime picked, observations, the current goal, a rejected answer or a changed
pattern, then the task and your reply instructions. Empty parts are left out.

```python
from nsa import COPIED_ANSWER, render_context

async def propose(self, context):
    prompt = render_context(context, COPIED_ANSWER, max_tokens=2000, count_tokens=count_tokens)
```

- The limit covers the whole prompt. Entries that do not fit are left out whole; if the
  task and instructions alone do not fit, it raises `ValueError`.
- Notes are marked verified or unverified only when both kinds are shown.
- Beliefs, information needs and the averages are not shown, because their effect has not
  been measured. `LatentTransformersModel` keeps its own way of showing the averages.
- Everything the runtime shows may be in the prompt. Mind which service receives it.

`COPIED_ANSWER` has the model copy the matching note and judge it before answering. Use
it when answers are copied from notes. Qwen 3B, held-out cases, rules set beforehand
(`experiments/cognitive_allocation/shared_context.py`), correct answers:

| | Hand-written prompt | `render_context` | with `COPIED_ANSWER` |
|---|---:|---:|---:|
| Service facts (90) | 60 | 61 | 60 |
| Boat notes in other words, answer there (60) | 15 | 21 | **40** |
| Boat notes, answer not there (30) | 30 | 30 | 30 |
| Fault finding with lookups (80) | 56 | 59 | not tried |

- `render_context` does at least as well as the hand-written prompts (171 against 161 of
  260). The lead may be chance (p = 0.17 on the first 180, 0.66 on fault finding).
- `COPIED_ANSWER` beats it on notes in other words (p < 0.001), not on service facts, and
  takes about 1.8 times as long.
- On development cases it still made up an answer for 2 of 24 questions without one.
  Copying without judging the note did so for 6. Saying "the notes may use other words"
  helped on one set and hurt on the next.

## Remembering a long run

Observations beyond `max_observations` (128) are kept as past events: their exact text,
identical ones once with a count, up to `max_past_events` (2048; 0 turns it off). Each step
shows the model at most 8 that share words with the task, goals or new observations. They
are saved in checkpoints, and forgetting an observation removes them. No model writes them.

300 events, then questions worded differently from the log. Qwen 3B with `COPIED_LINE`, 88
held-out questions, rules set beforehand (`experiments/cognitive_allocation/long_memory.py`):

| | Last 128 only (before) | 128 and past events (default) | 20 and past events | All 300 in the prompt |
|---|---:|---:|---:|---:|
| Happened once, long ago (20) | 0 | 17 | 18 | 13 |
| Latest value of a setting (24) | 17 | 14 | 14 | 16 |
| How often, same words (12) | 2 | 11 | 11 | 12 |
| How often, other details each time (12) | 1 | 1 | 1 | 1 |
| Never happened (20) | 20 | 19 | 20 | 18 |
| **All (88)** | 40 | **62** | **64** | 60 |
| Seconds per question | 5.3 | 14.7 | 7.7 | 6.0 |

- Keeping past events helps (62 against 40, p < 0.001).
- It is not shown to beat putting everything in the prompt while that still fits (p = 0.83
  and 0.54). It keeps working when it does not.
- **For question answering, `max_observations=20` is recommended:** as accurate and twice as
  fast. It is not the default, because the evidence check accepts only observations still in
  the window.
- The latest value is not better, perhaps worse (p = 0.55). The right line was shown each
  time; the model copied another one about the same device. `ask_from_line` (next section)
  was built for this.
- Events worded differently each time are not counted together.
- Showing repeats with a count did not hurt fault finding: 61 of 80, against 59 before, on the
  same cases.
- `COPIED_LINE` is for prompts that list events. "The note" in `COPIED_ANSWER` was read as the
  whole list. On notes alone keep `COPIED_ANSWER`: 47 of 60 held-out notes questions right,
  against 40 with `COPIED_LINE` (p = 0.016).

## Recommended: answer from the closest line

For answers copied from what was observed or noted, ask the model with `ask_from_line`:

```python
from nsa import COPIED_ANSWER, ask_from_line

async def propose(self, context):
    result = await ask_from_line(context, self.generate)  # generate: prompt -> JSON text
    # notes only, no events: ask_from_line(context, self.generate, COPIED_ANSWER)
    answer = result.reply.get("answer")
```

It repeats the lines that share the most words with the question just before it. If the
answer stands in none of them, it asks once more with only those lines and the one the
model picked. Words are compared; no model judges. It takes `max_tokens` and
`count_tokens` like `render_context`.

`render_context` now also marks the newest of several readings as the latest, and
`COPIED_LINE` says that what was seen last still holds. Shown only "was set to 61", the
model often would not take 61 as the value now.

Qwen 3B, new settings and wording, 300 events with the last 20 and past events shown, rules
set beforehand (`experiments/cognitive_allocation/long_memory.py`), correct answers:

| | One call | Closest lines repeated, one call | `ask_from_line` |
|---|---:|---:|---:|
| Happened once, long ago (20) | 13 | 20 | 20 |
| Latest value of a setting (24) | 21 | 22 | 23 |
| How often, same words (12) | 9 | 12 | 12 |
| How often, other details each time (12) | 4 | 6 | 6 |
| Never happened (20) | 20 | 20 | 20 |
| **All (88)** | 67 | **80** | **81** |

- `ask_from_line` beats one call (p < 0.001).
- **The second call is not shown to be worth it** (81 against 80), and was made for 36 of 88
  questions. It gained more on practice cases (78 against 69). `again=False` turns it off.
- On 60 notes questions in other words with `COPIED_ANSWER`: 53 right against 45 (p = 0.008),
  none made up. Which of the two steps helped there was not recorded.
- Not for answers that are worked out: they stand in no line, so the model is asked again
  for nothing. Events worded differently each time are still not counted together.

## Off, and why

| Part | Evidence | What would change it |
|---|---|---|
| Information seeker | Removing it raised the full setup from 54 to 68 of 120 | A version that beats retrieval alone |
| Fast and deep allocator (`AdaptiveDepthAllocator`) | No better than random routing (54 and 53 of 120) | Replaced by the next row |
| A smaller model first, 3B when its answer is in no closest line or is improbable | Practice questions only, replayed: 72 to 77 of 88 against 78 for always 3B. The rules that lost at most 2 saved 13% of the time or less | A signal that finds more of the small model's right answers: choosing perfectly would take about half the time |
| Thinking again when the fast answer was improbable (`ConfidenceAllocator`) | Beats random routing, but always using the deeper model is still more accurate (193 against 145 of 256) | Nothing: it saves time, see below |
| Agreement check | Removing it: 59 against 54, within noise | A clear gain |
| Linked retrieval | Finds both memories in 200 of 200 two-step questions worded unlike its design task, against 5. But the 3B model answered only 84 of 120 correctly with it, 81 without (p = 0.70) | More correct answers from a model |
| Searching memory by meaning (`MemoryRetriever(embed=...)`) | Finds far more, but answers rose only from 73 to 82 of 144 (p = 0.14), see below | More correct answers from a model |
| Anticipation | 91 against 89 of 120 for retrieval | A gain larger than noise |
| Geometry, holographic field | Holographic recall found 136 of 200, word matching 155 | A use where they win |

Numbers come from the [evaluation report](../experiments/cognitive_allocation/README.md),
[consolidation notes](CONSOLIDATION.md) and [latent state](LATENT_STATE.md).

## Recommended: an evidence check

### Ready-made, for answers copied from tool results

```python
runtime = UnifiedCognitiveRuntime(model, evidence=AnswerInResults())
```

An answer must appear in a tool result, on a line or in a record that also mentions the
names in the question. "It is not there" is accepted only after a look, and not when a
line closely matches the question. On questions about a searchable handbook, with the
subject and wording changed after the check was built (84 lookups for each model, seeds
104 to 106, `experiments/cognitive_allocation/handbook.py --quote`):

| | Qwen 3B: correct / wrong / none | Qwen 0.5B: correct / wrong / none |
|---|---:|---:|
| No check | 63 / 21 / 0 | 44 / 40 / 0 |
| Answer appears, names ignored | 63 / 21 / 0 | 44 / 39 / 1 |
| **Ready-made check** | **67 / 9 / 8** | **57 / 11 / 16** |
| Control: always look twice | 66 / 18 / 0 | 44 / 40 / 0 |

- Wrong answers fall for both models (p < 0.001) and no correct lookup was lost. Against
  the control, 3B has as many correct answers and fewer wrong ones (p = 0.05).
- Finding the answer somewhere in the results is not enough; the names do the work.
- **Do not use it where answers are worked out.** They appear in no result. All 12
  correct differences computed by 3B were rejected.
- **The prompt mattered more.** With a prompt that offered "not stated" too readily, 3B
  got 2 of 42 stated answers right without a check, and 28 of 42 when asked to copy the
  supporting line first (different cases). There the check gave 57 correct and 12 wrong
  of 84, the control 59 and 25 (seeds 101 to 103).
- It matches words. A reworded answer, or a name written differently, is rejected.
  Names are capitalised words and words with digits, so names in lower case are ignored.

### Your own

Pass any function that says whether the observations support an answer. It cannot be a
default, because what counts as support depends on the application. On 120
held-out incident cases with the 3B model (seeds 107 to 109):

| Setup | Correct | Wrong | No answer | Seconds per case |
|---|---:|---:|---:|---:|
| Retrieval | 81 | 25 | 14 | 19.6 |
| Linked retrieval | 84 | 26 | 10 | 19.3 |
| Linked retrieval and evidence check | 87 | 1 | 32 | 23.1 |

A rejected answer is tried again. Of 26 wrong answers, 8 became correct, 17 became no
answer and 1 stayed wrong; 5 correct ones were lost. The differences in correct answers
are within noise; the fall in wrong ones is not. In the earlier everything-on setup the
same check cost many correct answers (54 to 32). Most of its unanswered cases made at
most one lookup, so a retry had little new to go on. The check here is exact and its lookup tool never errs; a looser one will do less. It was not run
with unlinked retrieval.

### When a search can miss: look twice before "not stated"

`AnswerInResults(lookups=2)` accepts "not stated" only after two lookups. The second must
be able to return something new, such as the next page or other words.

144 unseen questions in other words than the notes (3B, seeds 101 to 103; three lines a
search; replayed on recorded answers, not run live). The rule was fixed on 96 development
questions, where it scored 70 against 53 for one lookup:

| Looks again | Right | Random choice, same share | Looked again |
|---|---:|---:|---:|
| Never | 64 | | 0% |
| Answer improbable (below 0.8) | 65 | 67 | 9% |
| **Answer is "not stated"** | **97** | 92 (p = 0.007) | 88% |
| Always | 96 | | 100% |

- Probability fails here. When the search misses, the model says "not stated" and is
  sure of it, rightly: the line is not in what it saw. Only the search is at fault.
- A first search with twice as many lines is the same as always looking twice, and costs
  one call less. Prefer that when everything fits; use this rule when it does not.
- It has a cost: of 48 questions the notes do not answer, 48 were right with one lookup
  and 46 with the rule (32 development ones: 30 and 26).
- The second page held 45 more entries and the model used 31. With the entry already on
  the first page, it answered only 16 of 37: it often misses a line in other words.

(`experiments/cognitive_allocation/look_again.py`)

## Searching memory by meaning

```python
runtime = UnifiedCognitiveRuntime(model, retriever=MemoryRetriever(embed=TransformersEmbedder(), fallback=True))
```

Worth turning on when questions use other words than the memory and the model reads well.
Three of about 56 notes shown, unseen questions in other words (3B, seeds 105 to 107):

| | Right note shown | Answered from it | "Not in the notes" right | All right |
|---|---:|---:|---:|---:|
| Words | 43 of 96 | 26 of 96 | 47 of 48 | 73 of 144 |
| Meaning | 96 of 96 | 34 of 96 | 48 of 48 | 82 of 144 (p = 0.14) |

- The model is now the limit: with the right note shown, it said "not stated" 62 times.
- On service questions in other words it found the value for 64 of 100, against 18.
  With the same wording both always found it.
- It loads a 90 MB model that takes about 700 MB of memory with PyTorch. The first search
  embeds every note (1.3 s for 512); later ones take a few milliseconds.

(`experiments/cognitive_allocation/search_by_meaning.py`)

## When speed matters: think again only when unsure

```python
runtime = UnifiedCognitiveRuntime(fast_model, deep_model=deep_model, allocator=ConfidenceAllocator())
```

The fast model answers first. The deeper one is asked only when that answer had a
probability below 0.25, taken from its word probabilities (`answer_probability`) and not
from what the model says about itself. The model must put it in `CognitiveProposal.confidence`.

The limit was chosen on 128 development questions and frozen. On 256 unseen ones
(Qwen 0.5B, then 3B; seeds 101 to 104; replayed on recorded answers, not run live):

| | Right | Random choice, same share | Deep share | Seconds a question |
|---|---:|---:|---:|---:|
| Fast only | 73 | | 0% | 0.7 |
| **Probability below 0.25** | **145** | 119 (p < 0.001) | 39% | 2.1 |
| Two fast samples disagree | 142 | 122 (p < 0.001) | 41% | about 2.4 |
| Recent confidence, averaged | 140 | 123, but no gain in mixed order | 42% | |
| Surprise, averaged | 167 | 157, but no gain in mixed order | 70% | |
| Confidence the model states | 76 | 79 | 5% | |
| Deep only | 193 | | 100% | 3.5 |

- The averages helped only because questions of one kind came in blocks of eight. In
  shuffled order they gained nothing, and on development questions nothing clear either.
- Most of the gain is telling kinds of question apart. Within one kind it is small, and
  on "which is larger" the fast model was often wrong and sure of it.
- One pair of models and generated questions. The limit depends on the model.
- Basing surprise on similar past questions was tried on development data and was no
  better than the plain rule.

(`experiments/cognitive_allocation/effort_signals.py` and `effort_replay.py`)

## Next: use each part only where it helps

Ideas, not results. Each must beat retrieval alone on fresh cases.

1. Questions whose answer needs every dependency checked: 17 of 30 correct at best.
2. Seeker: only when the answer is "not stated". Answer probability was tested as its trigger and failed.
3. Vector memory: only when the original text is gone.
