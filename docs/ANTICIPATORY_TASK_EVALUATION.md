# Task-Level Evaluation for Anticipatory Control

This harness is the next validation layer after the anticipatory controller was
connected to the unified runtime. It is designed to evaluate real held-out task
episodes using the application's actual model adapter and an independent
evaluator. It does not ship fabricated model results or treat the synthetic
trajectory sanity benchmark as task-level evidence.

## Conditions

Each task episode is run under three conditions:

- **fast:** anticipatory controller disabled; every step uses the fast adapter.
- **anticipatory:** forecast/divergence/novelty feedback selects fast or deep
  reasoning and may raise a typed information need.
- **deep:** always use the deep adapter as a quality/cost reference.

Every condition receives the same per-episode token and deep-call limits. The
token ceiling is a stop-after-call limit: because actual prompt/input token
usage is only known after the adapter returns, a final call can overshoot it;
that overrun is counted and no subsequent calls are made. A deep-call budget
denial stops the episode; it does not silently substitute another model.
Adapters are recreated per condition to reduce cross-condition state leakage.

## Task data

Supply a frozen JSONL file, one task episode per line:

```json
{
  "task_id": "incident-017",
  "task_key": "incident-diagnosis",
  "steps": [
    {
      "prompt": "Inspect the initial evidence...",
      "state": [0.2, 0.7, 0.1],
      "expected_anomaly": false,
      "metadata": {"case_group": "held-out-a"}
    },
    {
      "prompt": "New contradictory evidence arrived...",
      "state": [0.9, 0.1, 0.8],
      "expected_anomaly": true,
      "metadata": {"case_group": "held-out-a"}
    }
  ]
}
```

The state vector must have a stable dimension and finite values across the
entire suite. Keep task keys stable across related episodes when cross-episode
trajectory reuse is intended. Freeze the suite before tuning thresholds.

## Adapter and evaluator contract

Provide two Python plugins:

- An adapter factory returning an object with async
  `generate(step, depth="fast"|"deep", information_need=None)` that returns
  `ModelResponse(text, confidence, input_tokens, output_tokens, cost_usd)`.
- An evaluator factory returning a callable `(step, response)` that returns
  `StepEvaluation(success, error_recovered=False, evidence_useful=None)`.

The evaluator must be independent of model self-report. For example, use exact
tests, hidden expected outputs, validated evidence criteria, or application
owned acceptance checks. Mark `error_recovered` only when a previously wrong
or degraded state was demonstrably corrected. Set `evidence_useful` only when
the request's resulting evidence was judged useful by the evaluator.

## Run

```bash
python -m experiments.anticipatory_task_evaluation \
  --tasks held_out_tasks.jsonl \
  --adapter my_eval.adapter:create_adapter \
  --evaluator my_eval.scoring:create_evaluator \
  --max-tokens 32000 \
  --max-deep-calls 32 \
  --output results/anticipatory-task-evaluation.json
```

The report includes task success, error recovery, evidence-request usefulness,
fast/deep call counts, tokens, estimated cost, latency percentiles, Brier score,
anomaly precision/recall, false-positive anomalies, skipped steps, encoder
dimension/range checks and peak Python memory. Latency and memory are measured
by the harness; GPU/accelerator peak memory and energy require adapter-side
instrumentation and should be added to adapter metadata before making claims.

## Experimental controls and interpretation

- Use identical prompts, task order, model revisions, decoding settings and
  retrieval corpora across conditions.
- Use fresh adapter instances for each condition and record exact model
  identifiers/revisions in the adapter's run metadata.
- Keep threshold selection on a validation split; report the frozen test split
  once. Split by task family/episode to prevent leakage.
- Include task families where anticipation should help and where it should not.
- Report paired per-task deltas and uncertainty intervals outside the aggregate
  summary; do not infer significance from one aggregate score.
- A low Brier score measures confidence calibration only against the supplied
  binary evaluator outcome; it is not a guarantee of calibrated probabilities.
- The harness can only score evidence usefulness when the evaluator supplies
  that label. A missing label is reported as unavailable, not as failure.
- The deep condition is a quality/cost reference, not a fair quality-only
  baseline when it exhausts its budget earlier.

CI uses deterministic fake adapters to validate the harness contract, budget
enforcement and metric calculations. Those tests are not evidence of real
task-level gains. Do not enable anticipation by default until the frozen
held-out task suite demonstrates a repeatable quality/cost improvement without
unacceptable false-positive escalation.
