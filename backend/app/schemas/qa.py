"""Pydantic schemas for grounded Q&A, citations, conversation turns, and latency."""

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.retrieval import RetrievalFilter, RetrievalMode


class ChatTurn(BaseModel):
    """A single prior conversation message for multi-turn follow-up resolution."""

    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    """Request payload for POST /ask and POST /ask/stream."""

    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: RetrievalFilter | None = None
    history: list[ChatTurn] = Field(default_factory=list)
    session_id: str | None = None
    mode: RetrievalMode = "hybrid_rerank"


class Citation(BaseModel):
    """Grounded source citation pointing to a real retrieved chunk."""

    index: int = Field(ge=1)
    chunk_id: str
    file: str
    page: int = Field(ge=1)
    section_title: str = "General"
    snippet: str
    score: float


class StageLatency(BaseModel):
    """Per-stage latency breakdown in milliseconds."""

    rewrite_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    generate_ms: float = 0.0
    total_ms: float = 0.0


class AskResponse(BaseModel):
    """Structured answer payload returned by POST /ask."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool = False
    rewritten_query: str | None = None
    provider: str | None = None
    model: str | None = None
    latency_ms: float = Field(ge=0.0)
    stage_latencies: StageLatency = Field(default_factory=StageLatency)
