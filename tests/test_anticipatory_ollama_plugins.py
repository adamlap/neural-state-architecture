from __future__ import annotations

import asyncio
import json

import pytest

from experiments.anticipatory_ollama_plugins import (
    OllamaEvaluationAdapter,
    create_evaluator,
)
from experiments.anticipatory_task_evaluation import ModelResponse, TaskStep


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.payload


def test_ollama_adapter_selects_depth_model_and_reports_actual_token_counts(monkeypatch):
    captured = {}

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(req.data)
        return FakeHTTPResponse({
            "response": "A verified answer",
            "prompt_eval_count": 21,
            "eval_count": 7,
        })

    monkeypatch.setattr("experiments.anticipatory_ollama_plugins.request.urlopen", fake_urlopen)
    adapter = OllamaEvaluationAdapter(
        fast_model="qwen-fast", deep_model="qwen-deep", host="http://localhost:11434",
    )
    step = TaskStep("case", "group", "What changed?", (0.1, 0.9))
    result = asyncio.run(adapter.generate(
        step, depth="deep", information_need="Check the unexpected transition",
    ))

    assert captured["payload"]["model"] == "qwen-deep"
    assert "Check the unexpected transition" in captured["payload"]["prompt"]
    assert result.text == "A verified answer"
    assert result.input_tokens == 21
    assert result.output_tokens == 7
    assert result.confidence == 0.5
    assert result.cost_usd == 0.0


def test_ollama_adapter_rejects_same_model_for_both_depths():
    with pytest.raises(ValueError, match="different"):
        OllamaEvaluationAdapter(fast_model="same", deep_model="same")


def test_independent_evaluator_supports_exact_contains_and_recovery():
    evaluate = create_evaluator()
    failed = TaskStep(
        "case", "group", "step one", (0.0,),
        metadata={"expected_text": "correct answer"},
    )
    recovered = TaskStep(
        "case", "group", "step two", (0.1,),
        metadata={"expected_contains": ["resolved", "safely"]},
    )

    first = evaluate(failed, ModelResponse("wrong", 0.5))
    second = evaluate(recovered, ModelResponse("Resolved safely.", 0.5))

    assert first.success is False
    assert second.success is True
    assert second.error_recovered is True
    assert second.evidence_useful is None


def test_independent_evaluator_fails_closed_without_expected_label():
    evaluate = create_evaluator()
    step = TaskStep("case", "group", "unlabelled", (0.0,))
    with pytest.raises(ValueError, match="no independent"):
        evaluate(step, ModelResponse("anything", 0.5))
