"""Pydantic schemas for hybrid retrieval and cross-encoder reranking."""

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class RetrievalFilter(BaseModel):
    """Optional metadata filters applied during dense and sparse retrieval."""

    file: str | None = None
    section_title: str | None = None
    page: int | None = Field(default=None, ge=1)


class RetrievedChunk(BaseModel):
    """A retrieved chunk with stage-by-stage relevance scores."""

    chunk_id: str
    file: str
    page: int = Field(ge=1)
    section_title: str = "General"
    text: str
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    score: float = 0.0


class RetrievalResult(BaseModel):
    """Full retrieval output including latency metrics and top reranker score."""

    chunks: list[RetrievedChunk] = Field(default_factory=list)
    top_rerank_score: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    mode: RetrievalMode = "hybrid_rerank"
