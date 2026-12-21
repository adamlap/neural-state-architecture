"""Matched-budget task evaluation for anticipatory cognitive control.

The harness is provider-neutral. Supply a model adapter and an independent
task evaluator to run frozen held-out tasks against fast, anticipatory and
always-deep conditions. No model or benchmark result is fabricated here.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import statistics
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from nsa.runtime.anticipation import AnticipationState, AnticipatoryController


@dataclass(frozen=True, slots=True)
class TaskStep:
    task_id: str
    task_key: str
    prompt: str
    state: tuple[float, ...]
    expected_anomaly: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TaskCase:
    task_id: str
    task_key: str
    steps: tuple[TaskStep, ...]


@dataclass(frozen=True, slots=True)
class ModelResponse:
    text: str
    confidence: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class StepEvaluation:
    success: bool
    error_recovered: bool = False
    evidence_useful: bool | None = None


@dataclass(frozen=True, slots=True)
class RunBudget:
    max_tokens: int = 32_000
    max_deep_calls: int = 32

    def __post_init__(self) -> None:
        if self.max_tokens < 1 or self.max_deep_calls < 0:
            raise ValueError("budget limits must be positive (deep calls may be zero)")


class ModelAdapter(Protocol):
    async def generate(
        self, step: TaskStep, *, depth: str, information_need: str | None,
    ) -> ModelResponse: ...


Evaluator = Callable[[TaskStep, ModelResponse], StepEvaluation]


@dataclass(slots=True)
class _ObservedState:
    active_task: str
    vector: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _StepRecord:
    success: bool
    confidence: float
    depth: str
    tokens: int
    cost_usd: float
    latency_seconds: float
    error_recovered: bool
    evidence_requested: bool
    evidence_useful: bool | None
    anomaly: bool
    expected_anomaly: bool


def load_tasks(path: str | Path) -> tuple[TaskCase, ...]:
    """Load JSONL task episodes; each step carries its compact state vector."""
    tasks: list[TaskCase] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                raw = json.loads(line)
                task_id = str(raw["task_id"])
                task_key = str(raw.get("task_key") or task_id)
                steps = tuple(
                    TaskStep(
                        task_id=task_id,
                        task_key=task_key,
                        prompt=str(item["prompt"]),
                        state=tuple(float(value) for value in item["state"]),
                        expected_anomaly=bool(item.get("expected_anomaly", False)),
                        metadata=dict(item.get("metadata") or {}),
                    )
                    for item in raw["steps"]
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid task JSONL at line {line_number}: {exc}") from exc
            if not task_id or not steps:
                raise ValueError(f"task JSONL line {line_number} needs task_id and steps")
            tasks.append(TaskCase(task_id, task_key, steps))
    if not tasks:
        raise ValueError("task file contains no episodes")
    return tuple(tasks)


def validate_task_suite(tasks: Sequence[TaskCase]) -> dict[str, Any]:
    """Fail closed on unstable dimensions and non-finite state features."""
    dimensions = {len(step.state) for task in tasks for step in task.steps}
    if not dimensions or 0 in dimensions:
        raise ValueError("every state vector must be non-empty")
    if len(dimensions) != 1:
        raise ValueError(f"state encoder dimension changed across suite: {sorted(dimensions)}")
    values = [value for task in tasks for step in task.steps for value in step.state]
    if any(not _finite(value) for value in values):
        raise ValueError("state vectors must contain only finite values")
    return {
        "dimension": next(iter(dimensions)),
        "steps": sum(len(task.steps) for task in tasks),
        "episodes": len(tasks),
        "out_of_unit_range_rate": sum(not 0.0 <= value <= 1.0 for value in values) / len(values),
    }


def _finite(value: float) -> bool:
    return value == value and abs(value) != float("inf")


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * percentile)))
    return ordered[index]


async def _call_adapter(
    adapter: ModelAdapter, step: TaskStep, depth: str, information_need: str | None,
) -> ModelResponse:
    result = adapter.generate(step, depth=depth, information_need=information_need)
    if hasattr(result, "__await__"):
        result = await result
    if not isinstance(result, ModelResponse):
        raise TypeError("adapter.generate must return ModelResponse")
    if result.input_tokens < 0 or result.output_tokens < 0 or result.cost_usd < 0:
        raise ValueError("adapter token counts and cost must be non-negative")
    if not 0.0 <= result.confidence <= 1.0:
        raise ValueError("adapter confidence must be in [0, 1]")
    return result


async def evaluate_condition(
    tasks: Sequence[TaskCase],
    adapter: ModelAdapter,
    evaluator: Evaluator,
    *,
    condition: str,
    budget: RunBudget,
    controller_factory: Callable[[], AnticipatoryController] | None = None,
) -> dict[str, Any]:
    """Run one condition with per-episode matched token and deep-call budgets."""
    if condition not in {"fast", "anticipatory", "deep"}:
        raise ValueError("condition must be fast, anticipatory or deep")
    if condition == "anticipatory" and controller_factory is None:
        raise ValueError("anticipatory condition requires a controller_factory")

    records: list[_StepRecord] = []
    skipped_steps = 0
    anomaly_tp = anomaly_fp = anomaly_fn = 0
    encoder_dimensions: set[int] = set()
    budget_exhaustions = 0

    for task in tasks:
        controller = controller_factory() if condition == "anticipatory" else None
        anticipation_state = AnticipationState()
        episode_tokens = episode_deep_calls = 0
        stopped = False

        for step_index, step in enumerate(task.steps):
            if stopped:
                skipped_steps += 1
                continue
            if controller is not None:
                observed = _ObservedState(task.task_key, step.state)
                anticipation_state, assessment = controller.assess(observed, anticipation_state)
                anomaly = assessment.anomalous
                information_need = (
                    assessment.information_need.question
                    if assessment.information_need is not None else None
                )
                encoder_dimensions.add(len(step.state))
            else:
                anomaly = False
                information_need = None

            depth = "deep" if condition == "deep" or (condition == "anticipatory" and anomaly) else "fast"
            if depth == "deep" and episode_deep_calls >= budget.max_deep_calls:
                # A budget denial is not an implicit fast-model fallback.
                stopped = True
                budget_exhaustions += 1
                skipped_steps += len(task.steps) - step_index
                break

            started = time.perf_counter()
            response = await _call_adapter(adapter, step, depth, information_need)
            latency = time.perf_counter() - started
            result = evaluator(step, response)
            if not isinstance(result, StepEvaluation):
                raise TypeError("evaluator must return StepEvaluation")

            tokens = response.input_tokens + response.output_tokens
            episode_tokens += tokens
            if episode_tokens > budget.max_tokens:
                # The over-budget call is counted honestly; no later calls are made.
                stopped = True
                budget_exhaustions += 1
            if depth == "deep":
                episode_deep_calls += 1
            if anomaly and step.expected_anomaly:
                anomaly_tp += 1
            elif anomaly:
                anomaly_fp += 1
            elif step.expected_anomaly:
                anomaly_fn += 1

            records.append(_StepRecord(
                success=result.success,
                confidence=response.confidence,
                depth=depth,
                tokens=tokens,
                cost_usd=response.cost_usd,
                latency_seconds=latency,
                error_recovered=result.error_recovered,
                evidence_requested=information_need is not None,
                evidence_useful=result.evidence_useful,
                anomaly=anomaly,
                expected_anomaly=step.expected_anomaly,
            ))

    scored = len(records)
    successes = sum(record.success for record in records)
    calibrated = [
        (record.confidence - float(record.success)) ** 2 for record in records
    ]
    evidence_records = [record for record in records if record.evidence_useful is not None]
    requested_records = [record for record in evidence_records if record.evidence_requested]
    latencies = [record.latency_seconds for record in records]
    return {
        "condition": condition,
        "episodes": len(tasks),
        "steps_scored": scored,
        "steps_skipped_by_budget": skipped_steps,
        "budget_exhaustions": budget_exhaustions,
        "task_success_rate": successes / scored if scored else 0.0,
        "error_recoveries": sum(record.error_recovered for record in records),
        "evidence_requests": sum(record.evidence_requested for record in records),
        "evidence_usefulness_rate": (
            sum(bool(record.evidence_useful) for record in requested_records) / len(requested_records)
            if requested_records else None
        ),
        "deep_model_calls": sum(record.depth == "deep" for record in records),
        "fast_model_calls": sum(record.depth == "fast" for record in records),
        "total_tokens": sum(record.tokens for record in records),
        "estimated_cost_usd": sum(record.cost_usd for record in records),
        "latency_seconds": {
            "mean": statistics.fmean(latencies) if latencies else 0.0,
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
        },
        "brier_score": statistics.fmean(calibrated) if calibrated else None,
        "anomaly_precision": anomaly_tp / (anomaly_tp + anomaly_fp) if anomaly_tp + anomaly_fp else 0.0,
        "anomaly_recall": anomaly_tp / (anomaly_tp + anomaly_fn) if anomaly_tp + anomaly_fn else 0.0,
        "false_positive_anomalies": anomaly_fp,
        "encoder_dimensions": sorted(encoder_dimensions),
        "records": [
            {
                "success": item.success,
                "confidence": item.confidence,
                "depth": item.depth,
                "tokens": item.tokens,
                "cost_usd": item.cost_usd,
                "latency_seconds": item.latency_seconds,
                "error_recovered": item.error_recovered,
                "evidence_requested": item.evidence_requested,
                "evidence_useful": item.evidence_useful,
                "anomaly": item.anomaly,
                "expected_anomaly": item.expected_anomaly,
            }
            for item in records
        ],
    }


async def evaluate_suite(
    tasks: Sequence[TaskCase],
    adapter_factory: Callable[[], ModelAdapter],
    evaluator_factory: Callable[[], Evaluator],
    *,
    budget: RunBudget = RunBudget(),
) -> dict[str, Any]:
    """Evaluate all conditions with fresh adapters/evaluators and identical budgets."""
    encoder_report = validate_task_suite(tasks)
    tracemalloc.start()
    conditions = {}
    try:
        for condition in ("fast", "anticipatory", "deep"):
            conditions[condition] = await evaluate_condition(
                tasks,
                adapter_factory(),
                evaluator_factory(),
                condition=condition,
                budget=budget,
                controller_factory=(
                    lambda: AnticipatoryController(
                        state_encoder=lambda state: state.vector,
                        history_window=2,
                        max_horizon=1,
                        max_history=64,
                        minimum_patterns=3,
                    )
                ) if condition == "anticipatory" else None,
            )
        _, peak_memory = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "schema_version": 1,
        "evaluation": "anticipatory_task_level",
        "synthetic_results": False,
        "budget_per_episode": {
            "max_tokens": budget.max_tokens,
            "max_deep_calls": budget.max_deep_calls,
        },
        "encoder_validation": encoder_report,
        "peak_python_memory_bytes": peak_memory,
        "conditions": conditions,
        "interpretation": (
            "Compare quality and resource use at the same per-episode limits. "
            "Evidence usefulness and task success are supplied by the independent evaluator. "
            "Do not treat this report as evidence beyond the tasks and adapter used."
        ),
    }


def _load_symbol(spec: str) -> Any:
    module_name, separator, symbol_name = spec.partition(":")
    if not separator:
        raise ValueError("plugin must use module:callable syntax")
    return getattr(importlib.import_module(module_name), symbol_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="Held-out task episodes in JSONL format")
    parser.add_argument("--adapter", required=True, help="Adapter factory as module:callable")
    parser.add_argument("--evaluator", required=True, help="Evaluator factory as module:callable")
    parser.add_argument("--output", default="-", help="JSON output path or '-' for stdout")
    parser.add_argument("--max-tokens", type=int, default=32_000)
    parser.add_argument("--max-deep-calls", type=int, default=32)
    args = parser.parse_args()

    adapter_factory = _load_symbol(args.adapter)
    evaluator_factory = _load_symbol(args.evaluator)
    tasks = load_tasks(args.tasks)
    report = asyncio.run(evaluate_suite(
        tasks,
        adapter_factory,
        evaluator_factory,
        budget=RunBudget(args.max_tokens, args.max_deep_calls),
    ))
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output == "-":
        print(rendered)
    else:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
