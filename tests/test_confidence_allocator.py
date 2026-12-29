"""Thinking again when the fast answer was improbable."""
import asyncio
from math import log

import pytest

from nsa.cognition.interfaces import Prediction
from nsa.cognition.model import CognitiveProposal
from nsa.runtime.allocation import ConfidenceAllocator, answer_probability
from nsa.runtime.unified_runtime import UnifiedCognitiveRuntime


class Model:
    def __init__(self, answer, confidence):
        self.answer, self.confidence, self.depths = answer, confidence, []

    def propose(self, context):
        self.depths.append(context.metadata.get("depth"))
        return CognitiveProposal(predictions=(Prediction(self.answer),), confidence=self.confidence)


@pytest.mark.parametrize("confidence, answer, deep_calls", [(0.9, "fast", 0), (0.1, "deep", 1), (0.0, "deep", 1)])
def test_an_improbable_fast_answer_gets_the_deep_model(confidence, answer, deep_calls):
    fast, deep = Model("fast", confidence), Model("deep", 0.9)
    runtime = UnifiedCognitiveRuntime(fast, deep_model=deep, allocator=ConfidenceAllocator())
    step = asyncio.run(runtime.step("q"))
    assert step.proposal.predictions[0].value == answer
    assert fast.depths == ["fast"] and len(deep.depths) == deep_calls


def test_an_unsupported_answer_gets_the_deep_model_next():
    fast, deep = Model("fast", 0.9), Model("deep", 0.9)
    runtime = UnifiedCognitiveRuntime(
        fast, deep_model=deep, allocator=ConfidenceAllocator(),
        evidence=lambda proposal, _: proposal.predictions[0].value == "deep",
    )
    assert asyncio.run(runtime.step("q")).supported is False
    assert asyncio.run(runtime.step("q")).supported is True


def test_probability_covers_only_the_answer():
    tokens = [('{"a": "', log(0.5)), ("4", log(0.8)), ("2", log(0.5)), ('"}', log(0.1))]
    assert answer_probability(tokens, 7, 9) == pytest.approx(0.4)
    assert answer_probability(tokens, 90, 91) == 0.0


@pytest.mark.parametrize("limit", [0.0, 1.5, float("nan")])
def test_limit_is_checked(limit):
    with pytest.raises(ValueError):
        ConfidenceAllocator(limit)
