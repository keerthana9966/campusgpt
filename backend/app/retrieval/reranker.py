"""Cross-encoder reranker with bounded passage length for low-latency scoring."""

import math
from typing import Any, Protocol

from app.schemas.retrieval import RetrievedChunk


class Reranker(Protocol):
    """Protocol for second-stage passage rerankers."""

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int = 5
    ) -> list[RetrievedChunk]:
        """Score query-passage pairs and return the top_k ordered by relevance."""
        ...


def _sigmoid(logit: float) -> float:
    """Map unbounded cross-encoder logit into (0, 1) probability range."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_x = math.exp(logit)
    return exp_x / (1.0 + exp_x)


class CrossEncoderReranker:
    """Lazy-loading CrossEncoder reranker normalizing logits to [0, 1]."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        max_chars: int = 800,
    ) -> None:
        self.model_name = model_name
        self.max_chars = max_chars
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int = 5
    ) -> list[RetrievedChunk]:
        """Rerank candidates against query and return top_k sorted descending."""
        if not candidates or top_k <= 0:
            return []

        model = self._get_model()
        pairs = [
            (query, chunk.text[: self.max_chars] if self.max_chars > 0 else chunk.text)
            for chunk in candidates
        ]
        raw_scores = model.predict(pairs, show_progress_bar=False)

        activation = getattr(model, "activation_fn", None)
        already_sigmoid = activation is not None and "sigmoid" in type(activation).__name__.lower()

        reranked: list[RetrievedChunk] = []
        for chunk, raw in zip(candidates, raw_scores, strict=True):
            val = float(raw)
            norm_score = round(
                max(0.0, min(1.0, val)) if already_sigmoid else _sigmoid(val),
                6,
            )
            updated = chunk.model_copy()
            updated.rerank_score = norm_score
            updated.score = norm_score
            reranked.append(updated)

        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked[:top_k]
