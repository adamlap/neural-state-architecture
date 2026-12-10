# Learned semantic conditions

`python experiments/semantic_conditions/study.py` (numpy + fastembed, `paraphrase-multilingual-MiniLM-L12-v2`).
Synthetic sentences in English, Spanish, German and French (`data.py`); the true labels stand in for the teacher.
Train and test sentences were written separately and share no frame or slot value.

## Accuracy on separately written test sentences, mean of 10 samples

| Examples learned | "reports a change" | "asks for an action" |
|---|---|---|
| 8 | 66% | 72% |
| 16 | 70% | 85% |
| 32 | 65% | 89% |
| 64 | 64% | 92% |
| 160 | 66% | 91% |

Asking for an action is learned well. Reporting a change is not: more examples of one style do not help with another.
For that condition a language model remains the better judge.

## Stream: 8 seeds, then ask the teacher until trusted (default policy, 5 orders)

| Condition | Sentence shape | Answered alone (share of all) | Wrong among those |
|---|---|---|---|
| reports a change | seen before | 36% | 1.6% |
| reports a change | new | 4% | 6.1% |
| asks for an action | seen before | 45% | 0.3% |
| asks for an action | new | 9% | 6.2% |

So what it saves is mostly repeated shapes of sentence, where it is reliable. On new shapes it rarely answers alone, and
is wrong about 6 times in 100 when it does.

## What was tried and did not help

* Matching the nearest example instead of fitting a head: 77% against 94% at best on "asks for an action".
* Setting the margin while also holding out near-copies of each example: no change; the gap is between styles.
* Treating sentences unlike every example as unknown: only weakly related to errors (one condition, not the other).

## Limits

Small, template-built, written by one author, with a teacher that is never wrong. Not evidence about real conversations.
