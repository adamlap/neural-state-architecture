from __future__ import annotations

import asyncio
import json

import pytest

from experiments.anticipatory_task_evaluation import (
    ModelResponse,
    RunBudget,
    StepEvaluation,
    TaskCase,
    TaskStep,
    evaluate_condition,
    evaluate_suite,
    load_tasks,
    validate_task_suite,
)


class RecordingAdapter:
    def __init__(self):
        self.calls = []

    async def generate(self, step, *, depth, information_need):
        self.calls.append((step.task_id, depth, information_need))
        return ModelResponse(
            text="answer",
            confidence=0.8,
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.001 if depth == "deep" else 0.0001,
        )


def evaluator(step, response):
    return StepEvaluation(
        success=True,
        error_recovered=bool(step.metadata.get("recovered")),
        evidence_useful=True if step.metadata.get("evidence_useful") else None,
    )


def suite():
    return (
        TaskCase("periodic", "periodic", tuple(
            TaskStep("periodic", "periodic", f"step {index}", (float(index % 4) / 4.0, 0.0),
                     expected_anomaly=(index == 8),
                     metadata={"evidence_useful": index == 8})
            for index in range(12)
        )),
    )


def test_suite_validation_rejects_unstable_or_non_finite_encoders():
    tasks = suite()
    report = validate_task_suite(tasks)
    assert report["dimension"] == 2
    assert report["steps"] == 12

    with pytest.raises(ValueError, match="dimension"):
        validate_task_suite((
            TaskCase("bad", "bad", (
                TaskStep("bad", "bad", "a", (0.0,)),
                TaskStep("bad", "bad", "b", (0.0, 1.0)),
            )),
        ))
    with pytest.raises(ValueError, match="finite"):
        validate_task_suite((
            TaskCase("bad", "bad", (TaskStep("bad", "bad", "a", (float("nan"),)),)),
        ))


def test_task_jsonl_loader_reads_frozen_episode_schema(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({
        "task_id": "case-1",
        "task_key": "diagnosis",
        "steps": [{"prompt": "inspect", "state": [0.1, 0.2], "expected_anomaly": True}],
    }) + "\n", encoding="utf-8")
    tasks = load_tasks(path)
    assert tasks[0].task_id == "case-1"
    assert tasks[0].steps[0].expected_anomaly


def test_fast_condition_has_no_anticipation_or_deep_calls():
    adapter = RecordingAdapter()
    metrics = asyncio.run(evaluate_condition(
        suite(), adapter, evaluator, condition="fast", budget=RunBudget(),
    ))
    assert metrics["steps_scored"] == 12
    assert metrics["fast_model_calls"] == 12
    assert metrics["deep_model_calls"] == 0
    assert metrics["evidence_requests"] == 0


def test_anticipatory_condition_uses_bounded_deep_calls_and_reports_metrics():
    adapter = RecordingAdapter()
    metrics = asyncio.run(evaluate_condition(
        suite(), adapter, evaluator, condition="anticipatory", budget=RunBudget(),
        controller_factory=lambda: __import__(
            "nsa.runtime.anticipation", fromlist=["AnticipatoryController"]
        ).AnticipatoryController(
            state_encoder=lambda state: state.vector,
            history_window=2,
            max_horizon=1,
            max_history=32,
            minimum_patterns=2,
            max_distance=0.2,
            divergence_threshold=0.1,
        ),
    ))
    assert metrics["steps_scored"] == 12
    assert metrics["deep_model_calls"] <= 32
    assert metrics["encoder_dimensions"] == [2]
    assert metrics["total_tokens"] == 180
    assert "brier_score" in metrics
    assert "anomaly_precision" in metrics


def test_token_budget_stops_episode_without_hiding_over_budget_call():
    adapter = RecordingAdapter()
    metrics = asyncio.run(evaluate_condition(
        suite(), adapter, evaluator, condition="fast", budget=RunBudget(max_tokens=20),
    ))
    assert metrics["steps_scored"] == 2
    assert metrics["steps_skipped_by_budget"] == 10
    assert metrics["total_tokens"] == 30
    assert metrics["budget_exhaustions"] == 1


def test_deep_call_budget_is_enforced_without_silent_fast_fallback():
    adapter = RecordingAdapter()
    metrics = asyncio.run(evaluate_condition(
        suite(), adapter, evaluator, condition="deep", budget=RunBudget(max_deep_calls=1),
    ))
    assert metrics["deep_model_calls"] == 1
    assert metrics["steps_skipped_by_budget"] == 11
    assert metrics["budget_exhaustions"] == 1


def test_full_suite_runs_three_matched_conditions():
    report = asyncio.run(evaluate_suite(suite(), RecordingAdapter, lambda: evaluator))
    assert set(report["conditions"]) == {"fast", "anticipatory", "deep"}
    assert report["synthetic_results"] is False
    assert report["peak_python_memory_bytes"] > 0
    assert report["conditions"]["fast"]["total_tokens"] == 180
