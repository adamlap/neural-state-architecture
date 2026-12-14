"""Optional local embedding function for ``MemoryRetriever``.

Requires the ``ml`` extra (torch and transformers) and no model server. Any
other ``embed(list_of_texts) -> list_of_vectors`` function works in its place.
"""
from __future__ import annotations

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class TransformersEmbedder:
    """Mean-pooled sentence embeddings on CPU. Downloads the model on first use."""

    def __init__(self, model_name: str = DEFAULT_MODEL, *, batch_size: int = 32) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("install 'neural-state-architecture[ml]' to embed locally") from exc
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name).eval()
        self.batch_size = batch_size

    def __call__(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = self._tokenizer(
                texts[start:start + self.batch_size], padding=True, truncation=True, return_tensors="pt",
            )
            with self._torch.no_grad():
                hidden = self._model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            vectors += ((hidden * mask).sum(1) / mask.sum(1)).tolist()
        return vectors


__all__ = ["DEFAULT_MODEL", "TransformersEmbedder"]
