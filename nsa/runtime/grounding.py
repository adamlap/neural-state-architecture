"""A ready-made evidence check: the answer must appear in what a tool returned.

    UnifiedCognitiveRuntime(model, evidence=AnswerInResults())

It suits answers copied from results, such as a name, number or status. It does not
suit answers that are worked out, such as a sum, a yes or no, or a summary: they do
not appear in any result and would be rejected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

from nsa.cognition.model import CognitiveProposal
from nsa.runtime.retrieval import observation_text, terms

_ARTICLES = frozenset(("a", "an", "the"))
_TOKEN = re.compile(r"\d+(?:[.,:]\d+)*|[^\W\d_]+|\d+")


def _tokens(text: str) -> list[str]:
    """Words and whole numbers, so that 12 matches neither 120 nor 12.5."""
    found = (re.sub(r",(?=\d{3}\b)", "", token) for token in _TOKEN.findall(text.casefold()))
    return [token for token in found if token not in _ARTICLES]


def _contains(passage: Sequence[str], phrase: Sequence[str]) -> bool:
    size = len(phrase)
    return any(list(passage[i:i + size]) == list(phrase) for i in range(len(passage) - size + 1))


def _passages(result: Any) -> Iterator[str]:
    """Lines of text, and records as a whole: the parts that say one thing together."""
    if isinstance(result, str):
        yield from filter(str.strip, result.splitlines())
    elif isinstance(result, Mapping):
        if any(isinstance(value, (Mapping, list, tuple)) for value in result.values()):
            for value in result.values():
                yield from _passages(value)
        else:
            yield " ; ".join(f"{key} : {value}" for key, value in result.items())
    elif isinstance(result, (list, tuple, set, frozenset)):
        for item in result:
            yield from _passages(item)
    elif result is not None:
        yield str(result)


def _names(task: str) -> list[list[str]]:
    """What the task names: capitalised words inside a sentence, and words with digits."""
    names = []
    for sentence in re.split(r"(?<=[.!?:])\s+|\n", task):
        for i, word in enumerate(re.findall(r"[\w-]+", sentence)):
            if (i and word[0].isupper() and word != "I") or any(c.isdigit() for c in word):
                names.append(_tokens(word))
    return [name for name in names if name]


def first_prediction(proposal: CognitiveProposal) -> str:
    return str(proposal.predictions[0].value) if proposal.predictions else ""


@dataclass(frozen=True, slots=True)
class AnswerInResults:
    """Support an answer only if a tool result contains it, word for word.

    Results are observations with a ``result``, which is how the runtime records what
    a seeker finds; record the results of other actions the same way, with
    ``add_observation({"result": ...})``. ``observed`` also accepts text observations.

    With ``named``, the line or record holding the answer must also mention every name
    in the task, so that a figure for Bergen does not support an answer about Oslo.

    Answers in ``nothing_found`` say that the answer is not there. They need at least
    ``lookups`` results, because not having looked is no evidence. Use 2 when a search can
    miss: a model is just as sure that something is not there when the search failed to
    return it. The second search must be able to return something new, such as other
    words or the next page. These answers are also rejected when a line
    mentions every name in the task and at least the share ``overlooked`` of its other
    words, because the answer was then probably missed; None turns this off. Whether the
    search itself was good enough is not checked.

    An empty answer claims nothing. ``answer`` extracts the answer from a proposal; the
    default is its first prediction.
    """

    named: bool = True
    observed: bool = False
    nothing_found: frozenset[str] = frozenset(("unknown", "not found", "not stated"))
    overlooked: float | None = 0.5
    answer: Callable[[CognitiveProposal], str] = first_prediction
    lookups: int = 1

    def __post_init__(self) -> None:
        if self.lookups < 1:
            raise ValueError("lookups must be >= 1")

    def __call__(
        self, proposal: CognitiveProposal, observations: Sequence[Any], task: str = "",
    ) -> bool | None:
        answer = self.answer(proposal).strip().rstrip(".")
        if not answer:
            return None
        results = list(self._results(observations))
        names = _names(task) if self.named else []
        about = [
            passage for result in results for passage in map(_tokens, _passages(result))
            if all(_contains(passage, name) for name in names)
        ]
        if answer.casefold() in self.nothing_found:
            words = terms(task) - {word for name in names for word in name}
            missed = self.overlooked is not None and words and any(
                len(words & set(passage)) >= self.overlooked * len(words) for passage in about
            )
            return len(results) >= self.lookups and not missed
        phrase = _tokens(answer)
        return bool(phrase) and any(_contains(passage, phrase) for passage in about)

    def _results(self, observations: Sequence[Any]) -> Iterator[Any]:
        for observation in observations:
            if isinstance(observation, Mapping) and "result" in observation:
                yield observation["result"]
            elif self.observed and not (
                isinstance(observation, Mapping) and observation.get("kind") == "rejected_answer"
            ):
                text = observation_text(observation)
                if text:
                    yield text

    def for_task(self, task: str) -> Callable[[CognitiveProposal, Sequence[Any]], bool | None]:
        return lambda proposal, observations: self(proposal, observations, task)


__all__ = ["AnswerInResults", "first_prediction"]
