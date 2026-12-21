"""Optional Ollama plugins for real-model task-level anticipation evaluation.

Configure two distinct model IDs with NSA_OLLAMA_FAST_MODEL and
NSA_OLLAMA_DEEP_MODEL. Confidence is deliberately neutral (0.5): Ollama's
generation response does not provide calibrated answer confidence.
"""
from __future__ import annotations

import json
import os
from typing import Any
from urllib import request

from experiments.anticipatory_task_evaluation import (
    ModelResponse,
    StepEvaluation,
    TaskStep,
)


class OllamaEvaluationAdapter:
    """Small async wrapper around Ollama's local /api/generate endpoint."""

    def __init__(
        self,
        *,
        fast_model: str,
        deep_model: str,
        host: str = "http://localhost:11434",
        timeout: float = 180.0,
    ) -> None:
        if not fast_model.strip() or not deep_model.strip():
            raise ValueError("fast_model and deep_model must be configured")
        if fast_model == deep_model:
            raise ValueError("fast_model and deep_model must be different for a depth comparison")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.fast_model = fast_model
        self.deep_model = deep_model
        self.host = host.rstrip("/")
        self.timeout = timeout

    async def generate(
        self,
        step: TaskStep,
        *,
        depth: str,
        information_need: str | None,
    ) -> ModelResponse:
        import asyncio

        if depth not in {"fast", "deep"}:
            raise ValueError("depth must be fast or deep")
        model = self.deep_model if depth == "deep" else self.fast_model
        prompt = (
            "You are completing a held-out evaluation task. Answer the task directly.\n"
            f"Task: {step.prompt}\n"
            f"Compact observed state: {json.dumps(step.state)}\n"
        )
        if information_need:
            prompt += (
                "The cognitive controller identified this information need. "
                "State what additional information would resolve it; do not claim "
                "to have retrieved information that was not provided.\n"
                f"Information need: {information_need}\n"
            )
        payload = json.dumps({
            "model": model,
            "prompt": prompt,
            "stream": False,
        }).encode("utf-8")
        req = request.Request(
            f"{self.host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        data = await asyncio.to_thread(self._post, req)
        try:
            text = str(data["response"])
            input_tokens = int(data["prompt_eval_count"])
            output_tokens = int(data["eval_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "Ollama response must include response, prompt_eval_count and eval_count"
            ) from exc
        return ModelResponse(
            text=text,
            confidence=0.5,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=0.0,
        )

    def _post(self, req: request.Request) -> dict[str, Any]:
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Ollama evaluation request failed: {exc}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Ollama response must be a JSON object")
        return payload


def create_adapter() -> OllamaEvaluationAdapter:
    """CLI plugin factory; no credentials or provider settings are hard-coded."""
    fast_model = os.environ.get("NSA_OLLAMA_FAST_MODEL", "").strip()
    deep_model = os.environ.get("NSA_OLLAMA_DEEP_MODEL", "").strip()
    if not fast_model or not deep_model:
        raise RuntimeError(
            "Set NSA_OLLAMA_FAST_MODEL and NSA_OLLAMA_DEEP_MODEL to distinct Ollama model IDs"
        )
    return OllamaEvaluationAdapter(
        fast_model=fast_model,
        deep_model=deep_model,
        host=os.environ.get("NSA_OLLAMA_HOST", "http://localhost:11434"),
        timeout=float(os.environ.get("NSA_OLLAMA_TIMEOUT", "180")),
    )


def create_evaluator():
    """Create an independent exact/contains evaluator from frozen task labels.

    Each task step must include metadata.expected_text, metadata.expected_contains,
    or metadata.accepted_outputs. Missing labels fail closed instead of treating
    an unscored response as a success.
    """
    prior_success: dict[str, bool] = {}

    def evaluate(step: TaskStep, response: ModelResponse) -> StepEvaluation:
        metadata = step.metadata
        expected = metadata.get("expected_text")
        accepted = metadata.get("accepted_outputs")
        required = metadata.get("expected_contains")
        if expected is None and accepted is None and required is None:
            raise ValueError(
                f"task {step.task_id!r} step has no independent expected-output label"
            )

        normalized = " ".join(response.text.casefold().split())
        if expected is not None:
            success = normalized == " ".join(str(expected).casefold().split())
        elif accepted is not None:
            if not isinstance(accepted, list) or not accepted:
                raise ValueError("accepted_outputs must be a non-empty list")
            success = normalized in {
                " ".join(str(item).casefold().split()) for item in accepted
            }
        else:
            if isinstance(required, str):
                required = [required]
            if not isinstance(required, (list, tuple)) or not required:
                raise ValueError("expected_contains must be a non-empty string or list")
            success = all(
                " ".join(str(item).casefold().split()) in normalized
                for item in required
            )

        recovered = prior_success.get(step.task_id) is False and success
        prior_success[step.task_id] = success
        # The adapter does not fetch external evidence. Do not invent a usefulness label.
        return StepEvaluation(success=success, error_recovered=recovered, evidence_useful=None)

    return evaluate


__all__ = ["OllamaEvaluationAdapter", "create_adapter", "create_evaluator"]
