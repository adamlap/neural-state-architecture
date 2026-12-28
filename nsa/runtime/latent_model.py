"""A local Transformers model that remembers observations as vectors.

Each new text observation becomes one slot: an address (mean of an early layer)
and one content vector for each token. To answer, the slot whose address is
nearest the question is written into placeholder tokens inside the model. The
text itself is not in the prompt.

Needs the ``ml`` extra and no training. See ``docs/LATENT_STATE.md``.
"""
from __future__ import annotations

import asyncio
import hashlib
import threading
from math import sqrt
from typing import Any, Mapping, Sequence

from nsa.cognition.latent_state import LatentSlot, LatentState
from nsa.cognition.model import CognitiveContext, CognitiveProposal
from nsa.runtime.retrieval import observation_text
from nsa.runtime.trend_questions import ABOUT_FACTS, ABOUT_TRENDS

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_IDLE_TASK = "cognition"  # the runtime's default: nothing was asked
_PLACEHOLDER = " ?"
# signal name -> (question about one text, word for +1, word for -1)
MOOD = {"mood": ("Is this comment good or bad?", "good", "bad")}


def describe_trends(trends: Mapping[str, Mapping[str, float]]) -> str:
    """One sentence per signal. The numbers are left out: a 0.5B model misreads them."""
    lines = []
    for name, trend in trends.items():
        change = trend["recent"] - trend["overall"]
        direction = "rising" if change > 0 else "falling" if change < 0 else "steady"
        lines.append(f"Your {name} is {direction}.")
    return "\n".join(lines)


def nearest(slots: Sequence[LatentSlot], query: Sequence[float]) -> LatentSlot | None:
    """The slot addressed most like ``query``, ignoring what all addresses share."""
    if len(slots) < 2:
        return slots[0] if slots else None
    mean = [sum(column) / len(slots) for column in zip(*(slot.address for slot in slots))]

    def similarity(address: Sequence[float]) -> float:
        a = [x - m for x, m in zip(address, mean)]
        b = [x - m for x, m in zip(query, mean)]
        norms = sqrt(sum(x * x for x in a)) * sqrt(sum(x * x for x in b))
        return sum(x * y for x, y in zip(a, b)) / norms if norms else -1.0

    return max(slots, key=lambda slot: similarity(slot.address))


class LatentTransformersModel:
    """``CognitiveModel`` whose memory of observations is ``LatentState``.

    ``max_slots`` and ``max_values`` (numbers held) bound the memory; the oldest
    slot goes first. An observation longer than ``max_vectors`` tokens keeps that
    many, evenly spaced, so detail in long texts is lost. A step whose task
    is the runtime's idle default only takes observations in. ``device`` defaults to
    a GPU when PyTorch sees one (half precision), otherwise the CPU.

    The runtime has this model ``judge`` each observation. The running averages are
    put in the prompt only when the question is about how things are going.
    """

    def __init__(
        self, model_name: str = DEFAULT_MODEL, *, max_slots: int = 64, max_vectors: int = 32,
        max_values: int = 1_000_000, max_new_tokens: int = 8,
        read_layer: int | None = None, device: str | None = None, local_files_only: bool = True,
        signals: Mapping[str, tuple[str, str, str]] = MOOD,
    ) -> None:
        if min(max_slots, max_vectors, max_values, max_new_tokens) < 1:
            raise ValueError("latent model limits must be >= 1")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("install 'neural-state-architecture[ml]' to run a latent model") from exc
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        options = {"local_files_only": local_files_only}
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
        self._tokenizer.padding_side = "left"
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32 if self.device == "cpu" else torch.float16, **options,
        ).eval().to(self.device)
        layers = self._model.config.num_hidden_layers
        self._read = layers // 4 if read_layer is None else read_layer
        if not 0 <= self._read < layers:
            raise ValueError("read_layer is outside the model")
        placeholder = self._tokenizer.encode(_PLACEHOLDER, add_special_tokens=False)
        if len(placeholder) != 1:
            raise ValueError("this tokenizer has no single-token placeholder")
        self._placeholder = placeholder[0]
        self.encoder = f"{model_name}#address1-tokens{self._read}"
        self.max_slots, self.max_vectors, self.max_values = max_slots, max_vectors, max_values
        self.max_new_tokens = max_new_tokens
        self.signals = dict(signals)
        self._gate: Any = None  # fitted when first needed
        self._lock = threading.Lock()  # hooks are per model, so one call at a time

    def judge(self, observations: Sequence[Any]) -> list[dict[str, float]]:
        """Score each observation from -1 to 1 on every signal; empty texts get none."""
        texts = [observation_text(item).strip() for item in observations]
        judged: list[dict[str, float]] = [{} for _ in texts]
        asked = [i for i, text in enumerate(texts) if text]
        with self._lock, self._torch.no_grad():
            for name, (question, high, low) in self.signals.items():
                words = [self._tokenizer.encode(word, add_special_tokens=False)[0] for word in (high, low)]
                for start in range(0, len(asked), 16):
                    part = asked[start:start + 16]
                    prompts = [self._tokenizer.apply_chat_template([{
                        "role": "user",
                        "content": f"Comment: {texts[i]}\n{question} Answer with one word: {high} or {low}.",
                    }], tokenize=False, add_generation_prompt=True) for i in part]
                    batch = self._tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
                    logits = self._model(**batch, logits_to_keep=1).logits[:, -1, words].float()
                    scores = self._torch.tanh((logits[:, 0] - logits[:, 1]) / 2)
                    for i, score in zip(part, scores.tolist()):
                        judged[i][name] = score
        return judged

    async def propose(self, context: CognitiveContext) -> CognitiveProposal:
        return await asyncio.to_thread(self._propose, context)

    def _propose(self, context: CognitiveContext) -> CognitiveProposal:
        held = getattr(context.state, "latent", None)
        slots = held.slots if held is not None and held.encoder == self.encoder else ()
        with self._lock, self._torch.no_grad():
            slots = self._remember(slots, context.observations)
            latent = LatentState(self.encoder, slots) if slots else None
            if context.task == _IDLE_TASK:
                return CognitiveProposal(latent=latent)
            trends = context.metadata.get("trends") or {}
            address = self._encode([context.task])[0][0] if slots or trends else None
            used = nearest(slots, address) if slots else None
            trends = describe_trends({
                name: trend for name, trend in trends.items()
                if (name in self.signals and self._about_trends(address)) or name in context.task.casefold()
            })
            answer, confidence = self._answer(context.task, used, trends)
        return CognitiveProposal(
            belief_updates=({"question": context.task, "answer": answer},) if answer else (),
            confidence=confidence, latent=latent,
            metadata={"answer": answer, "latent_source": used.source if used else None},
        )

    def _remember(self, slots: tuple[LatentSlot, ...], observations: Sequence[Any]) -> tuple[LatentSlot, ...]:
        known = {slot.source for slot in slots}
        new: dict[str, str] = {}
        for item in observations:
            text = observation_text(item).strip().rstrip(".!")
            if not text or (not isinstance(item, str) and item.get("kind") == "rejected_answer"):
                continue
            source = hashlib.sha256(text.encode()).hexdigest()
            if source not in known:
                new[source] = text
        if new:
            slots += tuple(
                LatentSlot(source, address, contents)
                for source, (address, contents) in zip(new, self._encode(list(new.values())))
            )
        slots = slots[-self.max_slots:]
        while len(slots) > 1 and sum(slot.size for slot in slots) > self.max_values:
            slots = slots[1:]
        return slots

    def _about_trends(self, address: Sequence[float]) -> bool:
        """Whether a question asks how things are going, by a linear rule fitted to examples."""
        torch = self._torch
        if self._gate is None:
            questions = [*ABOUT_TRENDS, *ABOUT_FACTS]
            examples = torch.tensor([
                a for start in range(0, len(questions), 32) for a, _ in self._encode(questions[start:start + 32])
            ])
            middle = examples.mean(0)
            examples = torch.nn.functional.normalize(examples - middle, dim=1)
            labels = torch.tensor([1.0] * len(ABOUT_TRENDS) + [-1.0] * len(ABOUT_FACTS))
            # Ridge regression; 0.1 was as good as its neighbours, leaving one example out at a time.
            weights = torch.linalg.solve(examples @ examples.T + 0.1 * torch.eye(len(labels)), labels)
            self._gate = middle, examples.T @ weights
        middle, axis = self._gate
        return float((torch.tensor(address) - middle) @ axis) > 0.0

    def _encode(self, texts: list[str]) -> list[tuple[list[float], list[list[float]]]]:
        batch = self._tokenizer(texts, return_tensors="pt", padding=True).to(self.device)
        # The base model skips the vocabulary projection, which is not needed here.
        states = self._model.model(**batch, output_hidden_states=True).hidden_states
        mask = batch["attention_mask"].unsqueeze(-1)
        address = (states[1] * mask).sum(1) / mask.sum(1)
        contents = []
        for hidden, keep in zip(states[self._read + 1], batch["attention_mask"].bool()):
            tokens = hidden[keep]
            if len(tokens) > self.max_vectors:
                tokens = tokens[self._torch.linspace(0, len(tokens) - 1, self.max_vectors).long()]
            contents.append(tokens.tolist())
        return list(zip(address.tolist(), contents))

    def _answer(self, question: str, slot: LatentSlot | None, trends: str = "") -> tuple[str, float]:
        notes = f"{_PLACEHOLDER * len(slot.contents)} end." if slot else " none."
        prompt = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Notes:{notes}\n{trends + chr(10) if trends else ''}{question} Answer with one word."}],
            tokenize=False, add_generation_prompt=True,
        )
        batch = self._tokenizer([prompt], return_tensors="pt").to(self.device)
        hook = None
        if slot is not None:
            # The notes come before the question, so the first placeholders are ours.
            positions = (batch["input_ids"][0] == self._placeholder).nonzero().flatten()[:len(slot.contents)]
            contents = self._torch.tensor(slot.contents, dtype=self._model.dtype, device=self.device)
            length = batch["input_ids"].shape[1]

            def write(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.shape[1] != length:
                    return output  # later tokens reuse the cache, which already holds the slot
                hidden = hidden.clone()
                hidden[:, positions] = contents
                return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

            hook = self._model.model.layers[0].register_forward_hook(write)
        try:
            out = self._model.generate(
                **batch, max_new_tokens=self.max_new_tokens, do_sample=False,
                output_scores=True, return_dict_in_generate=True,
            )
        finally:
            if hook is not None:
                hook.remove()
        tokens = out.sequences[0, batch["input_ids"].shape[1]:]
        confidence = float(out.scores[0][0].softmax(-1).max())
        return self._tokenizer.decode(tokens, skip_special_tokens=True).strip(), min(1.0, confidence)


__all__ = ["DEFAULT_MODEL", "MOOD", "LatentTransformersModel", "describe_trends", "nearest"]
