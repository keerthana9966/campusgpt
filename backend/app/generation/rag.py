"""Grounded RAG orchestration: retrieval, abstention gate, prompt formatting, and streaming."""

import json
import time
from collections.abc import AsyncIterator
from pathlib import Path

from app.core.config import Settings
from app.core.logging import get_logger
from app.core.security import sanitize_untrusted_text, validate_user_query
from app.generation.citation import build_citations
from app.generation.rewriter import ConversationMemory, QueryRewriter
from app.llm.base import BaseLLM
from app.llm.resilient import ResilientLLM
from app.llm.retry import redact_secrets
from app.retrieval.hybrid import HybridRetriever
from app.schemas.qa import AskRequest, AskResponse, ChatTurn, Citation, StageLatency
from app.schemas.retrieval import RetrievalResult, RetrievedChunk

logger = get_logger("app.generation.rag")

ABSTAIN_MESSAGE = "I couldn't find this in the provided documents."
FRIENDLY_LLM_ERROR = "The AI service is busy. Please try again in a moment."
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "core" / "prompts"


def load_prompt(filename: str) -> str:
    """Read a versioned prompt template from core/prompts/."""
    return (_PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


def format_context_block(chunks: list[RetrievedChunk], guardrails_enabled: bool = True) -> str:
    """Format retrieved chunks with numbered [1]..[n] markers inside explicit data boundaries."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        safe_text = sanitize_untrusted_text(chunk.text, enabled=guardrails_enabled)
        blocks.append(
            f"[{idx}] Source: {chunk.file} | Page: {chunk.page} | Section: {chunk.section_title}\n"
            f"{safe_text}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(
    question: str, chunks: list[RetrievedChunk], guardrails_enabled: bool = True
) -> str:
    """Wrap untrusted context and question inside delimited XML-style data tags."""
    context_str = format_context_block(chunks, guardrails_enabled=guardrails_enabled)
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
        memory: ConversationMemory | None = None,
        rewriter: QueryRewriter | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.system_prompt = system_prompt or load_prompt("system_v1.txt")
        self.memory = memory or ConversationMemory(max_turns=settings.max_history_turns)
        self.rewriter = rewriter or QueryRewriter(llm=llm, max_turns=settings.max_history_turns)

    def should_abstain(
        self, chunks: list[RetrievedChunk], top_rerank_score: float, mode: str
    ) -> bool:
        """Abstain without calling the LLM if retrieval is empty or reranker confidence is low."""
        if not chunks:
            return True
        if mode == "hybrid_rerank":
            return top_rerank_score < self.settings.rerank_abstain_threshold
        return False

    def validate_request(self, request: AskRequest) -> str:
        """Validate and sanitize the incoming question under current guardrail settings."""
        sanitized_q, injection_hits = validate_user_query(
            request.question,
            max_length=self.settings.max_query_length,
            guardrails_enabled=self.settings.guardrails_enabled,
        )
        if injection_hits:
            logger.warning(
                "guardrail_injection_detected",
                extra={"extra_fields": {"patterns": injection_hits}},
            )
        return sanitized_q

    async def _resolve_history_and_rewrite(
        self, request: AskRequest, sanitized_q: str, explicit_rewrite: str | None
    ) -> tuple[str, str | None, float]:
        """Resolve history from request or session memory and rewrite follow-up queries."""
        if explicit_rewrite:
            return explicit_rewrite, explicit_rewrite, 0.0

        history: list[ChatTurn] = list(request.history)
        if not history and request.session_id:
            history = self.memory.get_history(request.session_id)
        if self.settings.max_history_turns > 0:
            history = history[-(self.settings.max_history_turns * 2) :]
        else:
            history = []

        if not history:
            return sanitized_q, None, 0.0

        t_rw = time.perf_counter()
        rewritten = await self.rewriter.rewrite(sanitized_q, history)
        rewrite_ms = round((time.perf_counter() - t_rw) * 1000, 2)
        return rewritten, (rewritten if rewritten != sanitized_q else rewritten), rewrite_ms

    def _finalize_response(
        self,
        raw_answer: str,
        chunks: list[RetrievedChunk],
        top_score: float,
        rewritten_query: str | None,
        rewrite_ms: float,
        retrieve_ms: float,
        rerank_ms: float,
        generate_ms: float,
        total_ms: float,
        provider: str | None = None,
        model: str | None = None,
    ) -> AskResponse:
        """Validate citations, detect abstention, and build AskResponse."""
        abstained = _is_abstention_text(raw_answer)
        if abstained:
            cleaned_answer = ABSTAIN_MESSAGE
            citations: list[Citation] = []
        else:
            cleaned_answer, citations, invalid = build_citations(
                raw_answer,
                chunks,
                validate_existence=self.settings.guardrails_enabled,
            )
            if invalid:
                logger.warning(
                    "invalid_citations_stripped",
                    extra={"extra_fields": {"invalid_indices": invalid}},
                )

        logger.info(
            "rag_completed",
            extra={
                "extra_fields": {
                    "abstained": abstained,
                    "citations": len(citations),
                    "confidence": round(top_score, 4),
                    "provider": provider,
                    "model": model,
                    "rewrite_ms": rewrite_ms,
                    "retrieve_ms": retrieve_ms,
                    "rerank_ms": rerank_ms,
                    "generate_ms": generate_ms,
                    "total_ms": total_ms,
                }
            },
        )
        return AskResponse(
            answer=cleaned_answer,
            citations=citations,
            confidence=round(min(1.0, max(0.0, top_score)), 4),
            abstained=abstained,
            rewritten_query=rewritten_query,
            provider=provider,
            model=model,
            latency_ms=total_ms,
            stage_latencies=StageLatency(
                rewrite_ms=rewrite_ms,
                retrieve_ms=retrieve_ms,
                rerank_ms=rerank_ms,
                generate_ms=generate_ms,
                total_ms=total_ms,
            ),
        )

    async def ask(self, request: AskRequest, rewritten_query: str | None = None) -> AskResponse:
        """Execute synchronous grounded Q&A with guardrails, rewriting, and abstention."""
        response, _retrieval = await self.ask_with_context(request, rewritten_query=rewritten_query)
        return response

    async def ask_with_context(
        self, request: AskRequest, rewritten_query: str | None = None
    ) -> tuple[AskResponse, RetrievalResult]:
        """Execute synchronous grounded Q&A and return both AskResponse and RetrievalResult."""
        t_start = time.perf_counter()
        sanitized_q = self.validate_request(request)
        query_for_retrieval, resolved_rewrite, rewrite_ms = await self._resolve_history_and_rewrite(
            request, sanitized_q, rewritten_query
        )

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
                        "rewrite_ms": rewrite_ms,
                        "retrieve_ms": retrieval.retrieve_ms,
                        "rerank_ms": retrieval.rerank_ms,
                        "total_ms": total_ms,
                    }
                },
            )
            response = AskResponse(
                answer=ABSTAIN_MESSAGE,
                citations=[],
                confidence=round(min(1.0, max(0.0, retrieval.top_rerank_score)), 4),
                abstained=True,
                rewritten_query=resolved_rewrite,
                latency_ms=total_ms,
                stage_latencies=StageLatency(
                    rewrite_ms=rewrite_ms,
                    retrieve_ms=retrieval.retrieve_ms,
                    rerank_ms=retrieval.rerank_ms,
                    generate_ms=0.0,
                    total_ms=total_ms,
                ),
            )
        else:
            t_gen = time.perf_counter()
            user_prompt = build_user_prompt(
                sanitized_q,
                retrieval.chunks,
                guardrails_enabled=self.settings.guardrails_enabled,
            )
            used_provider: str | None = None
            used_model: str | None = None
            if isinstance(self.llm, ResilientLLM):
                raw_answer, used_provider, used_model = await self.llm.generate_with_meta(
                    self.system_prompt, user_prompt
                )
            else:
                raw_answer = await self.llm.generate(self.system_prompt, user_prompt)
                used_provider = getattr(self.llm, "provider_name", None)
                used_model = getattr(self.llm, "model", None)
            generate_ms = round((time.perf_counter() - t_gen) * 1000, 2)
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            response = self._finalize_response(
                raw_answer=raw_answer,
                chunks=retrieval.chunks,
                top_score=retrieval.top_rerank_score,
                rewritten_query=resolved_rewrite,
                rewrite_ms=rewrite_ms,
                retrieve_ms=retrieval.retrieve_ms,
                rerank_ms=retrieval.rerank_ms,
                generate_ms=generate_ms,
                total_ms=total_ms,
                provider=used_provider,
                model=used_model,
            )

        if request.session_id:
            self.memory.append_turn(request.session_id, sanitized_q, response.answer)
        return response, retrieval

    async def stream_ask(
        self, request: AskRequest, rewritten_query: str | None = None
    ) -> AsyncIterator[str]:
        """Yield Server-Sent Events (meta, token, done) for streaming UI answers."""
        t_start = time.perf_counter()
        collected: list[str] = []
        stream_state: dict[str, str] = {}
        try:
            sanitized_q = self.validate_request(request)
            (
                query_for_retrieval,
                resolved_rewrite,
                rewrite_ms,
            ) = await self._resolve_history_and_rewrite(request, sanitized_q, rewritten_query)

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
                done_resp = AskResponse(
                    answer=ABSTAIN_MESSAGE,
                    citations=[],
                    confidence=round(min(1.0, max(0.0, retrieval.top_rerank_score)), 4),
                    abstained=True,
                    rewritten_query=resolved_rewrite,
                    latency_ms=total_ms,
                    stage_latencies=StageLatency(
                        rewrite_ms=rewrite_ms,
                        retrieve_ms=retrieval.retrieve_ms,
                        rerank_ms=retrieval.rerank_ms,
                        generate_ms=0.0,
                        total_ms=total_ms,
                    ),
                )
                if request.session_id:
                    self.memory.append_turn(request.session_id, sanitized_q, done_resp.answer)
                yield _sse_event("done", done_resp.model_dump())
                return

            yield _sse_event(
                "meta",
                {
                    "rewritten_query": resolved_rewrite,
                    "candidates": [c.model_dump() for c in candidate_citations],
                    "confidence": round(min(1.0, max(0.0, retrieval.top_rerank_score)), 4),
                },
            )

            t_gen = time.perf_counter()
            user_prompt = build_user_prompt(
                sanitized_q,
                retrieval.chunks,
                guardrails_enabled=self.settings.guardrails_enabled,
            )
            stream_iter = (
                self.llm.stream_with_meta(self.system_prompt, user_prompt, stream_state)
                if isinstance(self.llm, ResilientLLM)
                else self.llm.stream(self.system_prompt, user_prompt)
            )
            async for chunk_text in stream_iter:
                collected.append(chunk_text)
                yield _sse_event("token", {"text": chunk_text})

            generate_ms = round((time.perf_counter() - t_gen) * 1000, 2)
            total_ms = round((time.perf_counter() - t_start) * 1000, 2)

            final_resp = self._finalize_response(
                raw_answer="".join(collected).strip(),
                chunks=retrieval.chunks,
                top_score=retrieval.top_rerank_score,
                rewritten_query=resolved_rewrite,
                rewrite_ms=rewrite_ms,
                retrieve_ms=retrieval.retrieve_ms,
                rerank_ms=retrieval.rerank_ms,
                generate_ms=generate_ms,
                total_ms=total_ms,
                provider=stream_state.get("provider") or getattr(self.llm, "provider_name", None),
                model=stream_state.get("model") or getattr(self.llm, "model", None),
            )
            if request.session_id:
                self.memory.append_turn(request.session_id, sanitized_q, final_resp.answer)
            yield _sse_event("done", final_resp.model_dump())
        except Exception as exc:
            logger.error(
                "rag_stream_failed",
                extra={
                    "extra_fields": {
                        "error": redact_secrets(str(exc)),
                        "mid_stream": len(collected) > 0,
                        "provider": stream_state.get("provider")
                        or getattr(self.llm, "provider_name", None),
                    }
                },
            )
            yield _sse_event(
                "error",
                {"detail": FRIENDLY_LLM_ERROR, "mid_stream": len(collected) > 0},
            )


def _sse_event(event_name: str, data: object) -> str:
    """Format an SSE event frame."""
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"
