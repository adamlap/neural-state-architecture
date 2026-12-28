"""A local Transformers model that remembers observations as vectors.

Each new text observation becomes one slot: an address (mean of an early layer)
and a content vector (its last token at a late layer). To answer, the slot whose
address is nearest the question is written into a placeholder token inside the
model. The text itself is not in the prompt.

Needs the ``ml`` extra. Works without training, and only for observations whose
last word is the thing to remember; see ``docs/LATENT_STATE.md``.
"""
from __future__ import annotations

import asyncio
import hashlib
import threading
from math import sqrt
from typing import Any, Sequence

from nsa.cognition.latent_state import LatentSlot, LatentState
from nsa.cognition.model import CognitiveContext, CognitiveProposal
from nsa.runtime.retrieval import observation_text

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_IDLE_TASK = "cognition"  # the runtime's default: nothing was asked
_PLACEHOLDER = " ?"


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

    ``max_slots`` bounds the memory; the oldest slot goes first. A step whose task
    is the runtime's idle default only takes observations in.
    """

    def __init__(
        self, model_name: str = DEFAULT_MODEL, *, max_slots: int = 64, max_new_tokens: int = 8,
        read_layer: int | None = None, local_files_only: bool = True,
    ) -> None:
        if max_slots < 1 or max_new_tokens < 1:
            raise ValueError("max_slots and max_new_tokens must be >= 1")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("install 'neural-state-architecture[ml]' to run a latent model") from exc
        self._torch = torch
        options = {"local_files_only": local_files_only}
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
        self._tokenizer.padding_side = "left"
        self._model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, **options).eval()
        layers = self._model.config.num_hidden_layers
        self._read = layers * 3 // 4 if read_layer is None else read_layer
        if not 0 <= self._read < layers:
            raise ValueError("read_layer is outside the model")
        placeholder = self._tokenizer.encode(_PLACEHOLDER, add_special_tokens=False)
        if len(placeholder) != 1:
            raise ValueError("this tokenizer has no single-token placeholder")
        self._placeholder = placeholder[0]
        self.encoder = f"{model_name}#address1-read{self._read}"
        self.max_slots, self.max_new_tokens = max_slots, max_new_tokens
        self._lock = threading.Lock()  # hooks are per model, so one call at a time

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
            used = nearest(slots, self._encode([context.task])[0][0]) if slots else None
            answer, confidence = self._answer(context.task, used)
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
                LatentSlot(source, address, content)
                for source, (address, content) in zip(new, self._encode(list(new.values())))
            )
        return slots[-self.max_slots:]

    def _encode(self, texts: list[str]) -> list[tuple[list[float], list[float]]]:
        batch = self._tokenizer(texts, return_tensors="pt", padding=True)
        # The base model skips the vocabulary projection, which is not needed here.
        states = self._model.model(**batch, output_hidden_states=True).hidden_states
        mask = batch["attention_mask"].unsqueeze(-1)
        address = (states[1] * mask).sum(1) / mask.sum(1)
        return list(zip(address.tolist(), states[self._read + 1][:, -1].tolist()))

    def _answer(self, question: str, slot: LatentSlot | None) -> tuple[str, float]:
        notes = f"{_PLACEHOLDER} end." if slot else " none."
        prompt = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Notes:{notes}\n{question} Answer with one word."}],
            tokenize=False, add_generation_prompt=True,
        )
        batch = self._tokenizer([prompt], return_tensors="pt")
        hook = None
        if slot is not None:
            position = int((batch["input_ids"][0] == self._placeholder).nonzero()[0])
            content = self._torch.tensor(slot.content)
            length = batch["input_ids"].shape[1]

            def write(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.shape[1] != length:
                    return output  # later tokens reuse the cache, which already holds the slot
                hidden = hidden.clone()
                hidden[:, position] = content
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


__all__ = ["DEFAULT_MODEL", "LatentTransformersModel", "nearest"]
