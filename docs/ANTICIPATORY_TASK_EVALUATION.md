# Running Task-Level Anticipation Evaluation with Ollama

The task-level harness includes an optional Ollama adapter and a strict
independent evaluator. This makes the experiment runnable against local models
without adding an Ollama SDK dependency.

## Configure two models

Set two different model IDs and ensure both are available to Ollama:

```bash
export NSA_OLLAMA_HOST=http://localhost:11434
export NSA_OLLAMA_FAST_MODEL=qwen2.5:3b
export NSA_OLLAMA_DEEP_MODEL=<your-larger-model-id>
```

The two model IDs must differ; otherwise the fast-vs-deep comparison would be
misleading. The adapter uses Ollama's `prompt_eval_count` and `eval_count`
for actual token accounting. Local inference cost is reported as $0.00 because
there is no cloud API charge; electricity, hardware depreciation and energy
use are not measured.

Ollama's generation endpoint does not return calibrated answer confidence.
The adapter therefore reports a neutral 0.5 confidence rather than inventing
one. Brier scores from this adapter are consequently a neutral baseline, not
a learned confidence-calibration result.

## Freeze task labels

Each step's metadata must include one independent acceptance label:

- `expected_text`: normalized exact-match output;
- `accepted_outputs`: list of accepted normalized exact outputs; or
- `expected_contains`: one string or a list of required phrases.

Example JSONL episode:

```json
{
  "task_id": "heldout-incident-01",
  "task_key": "incident-diagnosis",
  "steps": [
    {
      "prompt": "Identify the confirmed service status.",
      "state": [0.2, 0.7, 0.1],
      "metadata": {"expected_contains": ["service is healthy"]}
    }
  ]
}
```

These are illustrative labels, not a supplied benchmark dataset. Use
application-owned expected outputs, tests or acceptance criteria. Do not score
the model using its own self-reported correctness. The evaluator reports error
recovery only when a previously failed step in the same task episode is
followed by a successful one.

The Ollama adapter passes an anticipatory information need into the prompt, but
does not retrieve external evidence or execute tools. Accordingly,
`evidence_useful` remains unavailable for this adapter; connect a governed
retriever and an independent evidence scorer before claiming evidence-request
utility.

## Run

```bash
python -m experiments.anticipatory_task_evaluation \
  --tasks held_out_tasks.jsonl \
  --adapter experiments.anticipatory_ollama_plugins:create_adapter \
  --evaluator experiments.anticipatory_ollama_plugins:create_evaluator \
  --max-tokens 32000 \
  --max-deep-calls 32 \
  --output results/anticipatory-ollama.json
```

Run on a frozen held-out suite and retain the JSON report with model IDs,
Ollama version, hardware, task-suite hash and adapter settings. The current
adapter reports model names through environment configuration; record those
environment values alongside the report for reproducibility.

The controller is instantiated separately for each task episode. This avoids
cross-episode leakage; `task_key` is a cohort label for later grouped analysis,
not a shared-memory key. Anticipation learns trajectories within each episode.
