"""Grounded RAG orchestration: retrieval, abstention gate, prompt formatting, and streaming."""

import json
import time
from collections.abc import AsyncIterator
from pathlib import Path

from app.core.config import Settings
from app.core.logging import get_logger
from app.generation.citation import build_citations
from app.llm.base import BaseLLM
from app.retrieval.hybrid import HybridRetriever
from app.schemas.qa import AskRequest, AskResponse, Citation, StageLatency
from app.schemas.retrieval import RetrievedChunk

logger = get_logger("app.generation.rag")

ABSTAIN_MESSAGE = "I couldn't find this in the provided documents."
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "core" / "prompts"


def load_prompt(filename: str) -> str:
    """Read a versioned prompt template from core/prompts/."""
    return (_PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


def format_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with numbered [1]..[n] markers inside explicit data boundaries."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{idx}] Source: {chunk.file} | Page: {chunk.page} | Section: {chunk.section_title}\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Wrap untrusted context and question inside delimited XML-style data tags."""
    context_str = format_context_block(chunks)
    return (
        f"<context>\n{context_str}\n</context>\n\n"
        f"<question>\n{question}\n</question>\n\n"
        "Answer the question strictly using <context> and include inline citations like [1]."
    )


def _is_abstention_text(answer: str) -> bool:
    """Detect when the LLM explicitly abstained due to insufficient context."""
    lowered = answer.lower()
    return "couldn't find this in the provided documents" in lowered or (
        "could not find this in the provided documents" in lowered
    )


class RAGService:
    """Orchestrates retrieval, abstention gating, grounded generation, and citation validation."""

    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        llm: BaseLLM,
        system_prompt: str | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.system_prompt = system_prompt or load_prompt("system_v1.txt")

    def should_abstain(
        self, chunks: list[RetrievedChunk], top_rerank_score: float, mode: str
    ) -> bool:
        """Abstain without calling the LLM if retrieval is empty or reranker confidence is low."""
        if not chunks:
            return True
        if mode == "hybrid_rerank":
            return top_rerank_score < self.settings.rerank_abstain_threshold
        return False

    async def ask(self, request: AskRequest, rewritten_query: str | None = None) -> AskResponse:
        """Execute synchronous grounded Q&A with abstention and citation checks."""
        t_start = time.perf_counter()
        query_for_retrieval = rewritten_query or request.question

        retrieval = self.retriever.retrieve(
            query=query_for_retrieval,
            top_k=request.top_k or self.settings.top_k,
            filters=request.filters,
            mode=request.mode,
        )

        if self.should_abstain(retrieval.chunks, retrieval.top_rerank_score, request.mode):
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            logger.info(
                "rag_abstained_pre_llm",
                extra={
                    "extra_fields": {
                        "top_score": retrieval.top_rerank_score,
                        "threshold": self.settings.rerank_abstain_threshold,
                        "total_ms": total_ms,
                    }
                },
            )
            return AskResponse(
                answer=ABSTAIN_MESSAGE,
                citations=[],
                confidence=round(retrieval.top_rerank_score, 4),
                abstained=True,
                rewritten_query=rewritten_query,
                latency_ms=total_ms,
                stage_latencies=StageLatency(
                    retrieve_ms=retrieval.retrieve_ms,
                    rerank_ms=retrieval.rerank_ms,
                    generate_ms=0.0,
                    total_ms=total_ms,
                ),
            )

        t_gen = time.perf_counter()
        user_prompt = build_user_prompt(request.question, retrieval.chunks)
        raw_answer = await self.llm.generate(self.system_prompt, user_prompt)
        generate_ms = round((time.perf_counter() - t_gen) * 1000, 2)

        abstained = _is_abstention_text(raw_answer)
        if abstained:
            cleaned_answer = ABSTAIN_MESSAGE
            citations: list[Citation] = []
        else:
            cleaned_answer, citations, invalid = build_citations(
                raw_answer,
                retrieval.chunks,
                validate_existence=self.settings.guardrails_enabled,
            )
            if invalid:
                logger.warning(
                    "invalid_citations_stripped",
                    extra={"extra_fields": {"invalid_indices": invalid}},
                )

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return AskResponse(
            answer=cleaned_answer,
            citations=citations,
            confidence=round(retrieval.top_rerank_score, 4),
            abstained=abstained,
            rewritten_query=rewritten_query,
            latency_ms=total_ms,
            stage_latencies=StageLatency(
                retrieve_ms=retrieval.retrieve_ms,
                rerank_ms=retrieval.rerank_ms,
                generate_ms=generate_ms,
                total_ms=total_ms,
            ),
        )

    async def stream_ask(
        self, request: AskRequest, rewritten_query: str | None = None
    ) -> AsyncIterator[str]:
        """Yield Server-Sent Events (meta, token, done) for streaming UI answers."""
        t_start = time.perf_counter()
        query_for_retrieval = rewritten_query or request.question
        retrieval = self.retriever.retrieve(
            query=query_for_retrieval,
            top_k=request.top_k or self.settings.top_k,
            filters=request.filters,
            mode=request.mode,
        )

        candidate_citations = [
            Citation(
                index=idx,
                chunk_id=c.chunk_id,
                file=c.file,
                page=c.page,
                section_title=c.section_title,
                snippet=" ".join(c.text.split())[:320],
                score=c.score,
            )
            for idx, c in enumerate(retrieval.chunks, start=1)
        ]

        if self.should_abstain(retrieval.chunks, retrieval.top_rerank_score, request.mode):
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            yield _sse_event("token", {"text": ABSTAIN_MESSAGE})
            yield _sse_event(
                "done",
                AskResponse(
                    answer=ABSTAIN_MESSAGE,
                    citations=[],
                    confidence=round(retrieval.top_rerank_score, 4),
                    abstained=True,
                    rewritten_query=rewritten_query,
                    latency_ms=total_ms,
                    stage_latencies=StageLatency(
                        retrieve_ms=retrieval.retrieve_ms,
                        rerank_ms=retrieval.rerank_ms,
                        generate_ms=0.0,
                        total_ms=total_ms,
                    ),
                ).model_dump(),
            )
            return

        yield _sse_event(
            "meta",
            {
                "rewritten_query": rewritten_query,
                "candidates": [c.model_dump() for c in candidate_citations],
                "confidence": round(retrieval.top_rerank_score, 4),
            },
        )

        t_gen = time.perf_counter()
        user_prompt = build_user_prompt(request.question, retrieval.chunks)
        collected: list[str] = []
        async for chunk_text in self.llm.stream(self.system_prompt, user_prompt):
            collected.append(chunk_text)
            yield _sse_event("token", {"text": chunk_text})
        generate_ms = round((time.perf_counter() - t_gen) * 1000, 2)

        raw_answer = "".join(collected).strip()
        abstained = _is_abstention_text(raw_answer)
        if abstained:
            cleaned_answer = ABSTAIN_MESSAGE
            citations: list[Citation] = []
        else:
            cleaned_answer, citations, _ = build_citations(
                raw_answer,
                retrieval.chunks,
                validate_existence=self.settings.guardrails_enabled,
            )

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        yield _sse_event(
            "done",
            AskResponse(
                answer=cleaned_answer,
                citations=citations,
                confidence=round(retrieval.top_rerank_score, 4),
                abstained=abstained,
                rewritten_query=rewritten_query,
                latency_ms=total_ms,
                stage_latencies=StageLatency(
                    retrieve_ms=retrieval.retrieve_ms,
                    rerank_ms=retrieval.rerank_ms,
                    generate_ms=generate_ms,
                    total_ms=total_ms,
                ),
            ).model_dump(),
        )


def _sse_event(event_name: str, data: object) -> str:
    """Format an SSE event frame."""
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"
