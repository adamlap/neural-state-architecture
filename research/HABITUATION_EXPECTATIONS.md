# Habituation, expectations and timescales: measured behaviour

`experiments/organic/habituation_and_expectations.py` (results: `experiments/organic/results/habituation_and_expectations.json`; mean of 5 seeds; **stub model, no language-model runs**). Surprise values are synthetic (high during a scene, low when calm); the mechanisms under test are the percept library and the expectation book. The stub "slow model" names a situation from the digest it is shown, so it makes realistic partial-information mistakes.

## A. Habituation (percept library)

60 occurrences of a recurring environment, each a 10 s scene followed by 40 s calm.

| Policy | Model calls | Accuracy (all thoughts) | Accuracy of recognised ones | Calls, 1st half -> 2nd half |
|---|---|---|---|---|
| **4 distinct situations** | | | | |
| always call, no settle | 60 | 0.80 | - | 30 -> 30 |
| always call, settle 3 s | 60 | 0.99 | - | 30 -> 30 |
| habituation 0.8, no settle | 26 | 0.80 | 0.86 | 18 -> 8 |
| habituation 0.8, settle 3 s | **10.4** | **1.00** | 1.00 | 7 -> 3.4 |
| habituation 0.9, settle 3 s | 14.8 | 1.00 | 1.00 | 9 -> 5.8 |
| **with a 5th situation confusable with the first** | | | | |
| always call, settle 3 s | 60 | 0.96 | - | 30 -> 30 |
| habituation 0.8, settle 3 s | 11.4 | 0.83 | 0.80 | 7.2 -> 4.2 |
| habituation 0.9, settle 3 s | 15 | 0.93 | 0.92 | 9.2 -> 5.8 |

What it shows:
- Model calls fall from 60 to about 10 (83% fewer) when situations are distinct, and calls in the second half are roughly half those of the first: the cost of understanding does decay with experience.
- **Waiting a few seconds before thinking mattered more than the library.** Firing on the first frame gave the slow model a partial view (accuracy 0.80) and made the library learn 26 near-duplicate percepts for 4 situations. A 3 s settle gives 0.99 and 5 percepts. The server default is now 3 s.
- **Habituation costs accuracy when situations are similar.** With a confusable pair, a looser threshold (0.8) reuses the wrong name (accuracy 0.83 vs 0.96 for always calling); a stricter one (0.9) recovers most of it (0.93) for 75% fewer calls. The threshold is a speed/accuracy dial, and a real deployment needs the periodic re-verification (every 6th recognition re-asks the model) that is already in place.
- Not tested: real label streams, long drift, many more situations, and whether a real model's wording of a stored thought stays right when reused.

## B. Expectations

40 expectations over 20 minutes (half "X within 30 s", half "no X for 30 s"), half truly violated. A violation wakes the model once; a met or held expectation costs no call.

| Detector flicker (spurious events per minute) | Model calls | Truly violated | Wrong outcomes (of 40) | Mean delay to notice |
|---|---|---|---|---|
| 0 | 19.4 | 19.4 | 0 | 0.05 s |
| 2 | 18.6 | 19.4 | 8 | 0.05 s |
| 6 | 20.8 | 19.4 | 15.8 | 0.04 s |

Baselines at the same budget: checking every K seconds with the same number of calls notices a violation after about 32 s on average; calling on every frame costs about 6,150 calls.

What it shows and the limit: with a clean detector, expectations notice violations immediately at about one call per violation. **The scoring is only as good as the event stream:** a spurious "person left" satisfies a positive expectation (a missed violation) and a spurious "dog appeared" breaks a negative one. At 6 spurious events a minute, 40% of outcomes were wrong. The object detector already requires 3 frames before reporting a departure, but the effect of that on real flicker is unmeasured, and the right fix (require agreement of several frames or sources before resolving an expectation) is not built.

## C. Timescale context

`TimescaleContext` reports the fraction of seconds with non-baseline activity over 10 s / 1 min / 10 min and how often discrete events recurred (10 min, 1 h), and the thought and answer prompts include it. Unit-tested for correctness only. **Whether it improves what the model says (H2) is not measured**; that needs model runs.
