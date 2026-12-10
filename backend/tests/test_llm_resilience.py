"""Tests for LLM retry/backoff, fallback, mid-stream failure, redaction, and startup."""

import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from app.core.config import Settings
from app.core.deps import get_rag_service
from app.generation.rag import FRIENDLY_LLM_ERROR, RAGService
from app.generation.rewriter import QueryRewriter
from app.llm.base import LLMError
from app.llm.factory import create_llm
from app.llm.gemini import GeminiLLM
from app.llm.groq import GroqLLM
from app.llm.mock import MockLLM
from app.llm.ollama import OllamaLLM
from app.llm.resilient import ResilientLLM
from app.llm.retry import redact_secrets
from app.main import create_app, validate_startup_config
from app.retrieval.dense import ChromaDenseStore
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse import BM25Retriever
from app.schemas.ingestion import ChunkRecord
from app.schemas.qa import AskRequest, ChatTurn
from tests.test_retrieval import DeterministicEmbedder, KeywordOverlapReranker


async def test_gemini_retries_503_with_backoff_and_retry_after_then_succeeds() -> None:
    """503 (with Retry-After) followed by 200 succeeds on retry without hitting fallback."""
    attempts = 0
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                503,
                headers={"Retry-After": "2"},
                json={"error": {"message": "high demand"}},
            )
        if attempts == 2:
            return httpx.Response(429, json={"error": {"message": "rate limit"}})
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Recovered answer [1]"}]}}]},
        )

    gemini = GeminiLLM(
        api_key="super-secret-gemini-key",
        transport=httpx.MockTransport(handler),
        max_attempts=3,
        sleep_fn=fake_sleep,
        jitter_fn=lambda _a, _b: 0.0,
    )
    resilient = ResilientLLM(primary=gemini, fallback=MockLLM(canned_response="fallback [1]"))
    text, provider, model = await resilient.generate_with_meta("sys", "user")
    assert text == "Recovered answer [1]"
    assert provider == "gemini"
    assert model == "gemini-2.5-flash"
    assert attempts == 3
    assert delays == [2.0, 2.0]


async def test_groq_and_ollama_retry_502_504_then_succeed() -> None:
    """Groq and Ollama adapters also retry transient 5xx responses."""
    groq_calls = 0
    ollama_calls = 0

    async def no_sleep(_d: float) -> None:
        return None

    def groq_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        if groq_calls == 1:
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, json={"choices": [{"message": {"content": "Groq ok"}}]})

    def ollama_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal ollama_calls
        ollama_calls += 1
        if ollama_calls == 1:
            return httpx.Response(504, text="gateway timeout")
        return httpx.Response(200, json={"message": {"content": "Ollama ok"}})

    groq = GroqLLM(
        api_key="groq-secret",
        transport=httpx.MockTransport(groq_handler),
        sleep_fn=no_sleep,
    )
    ollama = OllamaLLM(
        transport=httpx.MockTransport(ollama_handler),
        sleep_fn=no_sleep,
    )
    assert await groq.generate("s", "u") == "Groq ok"
    assert groq_calls == 2
    assert await ollama.generate("s", "u") == "Ollama ok"
    assert ollama_calls == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404])
async def test_non_retryable_400_401_403_404_fails_without_retry(code: int) -> None:
    """400/401/403/404 status codes fail immediately on attempt 1 without retrying."""
    calls = 0
    slept: list[float] = []

    async def fake_sleep(d: float) -> None:
        slept.append(d)

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(code, text=f"client error {code}")

    gemini = GeminiLLM(
        api_key="my-secret-api-key",
        transport=httpx.MockTransport(handler),
        sleep_fn=fake_sleep,
    )
    with pytest.raises(LLMError):
        await gemini.generate("sys", "user")
    assert calls == 1
    assert slept == []


async def test_repeated_503_triggers_single_fallback_and_returns_provider_model(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Repeated 503 on Gemini triggers Groq fallback once and includes provider/model in /ask."""
    gemini_calls = 0
    groq_calls = 0

    async def no_sleep(_d: float) -> None:
        return None

    def gemini_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal gemini_calls
        gemini_calls += 1
        return httpx.Response(503, text="model experiencing high demand ?key=secret-key-999")

    def groq_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Attendance minimum is 75% [1]."}}]},
        )

    gemini = GeminiLLM(
        api_key="secret-key-999",
        model="gemini-2.5-flash",
        transport=httpx.MockTransport(gemini_handler),
        max_attempts=3,
        sleep_fn=no_sleep,
    )
    groq = GroqLLM(
        api_key="groq-secret-777",
        model="llama-3.1-8b-instant",
        transport=httpx.MockTransport(groq_handler),
        max_attempts=1,
        sleep_fn=no_sleep,
    )
    llm = ResilientLLM(primary=gemini, fallback=groq)

    settings = Settings(
        _env_file=None,
        app_env="test",
        llm_provider="gemini",
        gemini_api_key="secret-key-999",
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
        rerank_abstain_threshold=0.1,
    )
    dense = ChromaDenseStore(
        persist_dir=tmp_path / "chroma",
        collection_name="fallback_test",
        embedder=DeterministicEmbedder(),
    )
    sparse = BM25Retriever(index_path=tmp_path / "bm25.json")
    retriever = HybridRetriever(
        settings=settings,
        dense_store=dense,
        sparse_store=sparse,
        reranker=KeywordOverlapReranker(),
    )
    retriever.sync_corpus(
        [
            ChunkRecord(
                chunk_id="c1",
                file="rules.txt",
                page=1,
                section_title="Attendance",
                chunk_index=0,
                text="Attendance minimum is 75% in all courses.",
                token_count=8,
                content_hash="h1",
                file_hash="fh1",
            )
        ]
    )
    rag = RAGService(settings=settings, retriever=retriever, llm=llm)

    with caplog.at_level(logging.INFO):
        resp = await rag.ask(AskRequest(question="What is attendance minimum?"))

    assert gemini_calls == 3
    assert groq_calls == 1
    assert resp.provider == "groq"
    assert resp.model == "llama-3.1-8b-instant"
    assert "75%" in resp.answer
    assert "secret-key-999" not in caplog.text
    assert "groq-secret-777" not in caplog.text


async def test_stream_fallback_before_tokens_vs_mid_stream_error(tmp_path: Path) -> None:
    """Streaming falls back only if zero tokens sent; mid-stream failure emits SSE error."""
    settings = Settings(
        _env_file=None,
        app_env="test",
        llm_provider="mock",
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
        rerank_abstain_threshold=0.1,
    )
    dense = ChromaDenseStore(
        persist_dir=tmp_path / "chroma",
        collection_name="stream_resilience",
        embedder=DeterministicEmbedder(),
    )
    sparse = BM25Retriever(index_path=tmp_path / "bm25.json")
    retriever = HybridRetriever(
        settings=settings,
        dense_store=dense,
        sparse_store=sparse,
        reranker=KeywordOverlapReranker(),
    )
    retriever.sync_corpus(
        [
            ChunkRecord(
                chunk_id="c1",
                file="rules.txt",
                page=1,
                section_title="Attendance",
                chunk_index=0,
                text="Attendance minimum is 75% in all courses.",
                token_count=8,
                content_hash="h1",
                file_hash="fh1",
            )
        ]
    )

    class PreTokenFailLLM:
        provider_name = "gemini"
        model = "gemini-2.5-flash"

        async def generate(self, system_prompt: str, user_prompt: str) -> str:
            raise LLMError("503 unavailable")

        async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
            raise LLMError("503 unavailable")
            yield ""  # pragma: no cover

    # Case 1: 0 tokens emitted -> fallback streams and reports fallback provider/model
    fb_mock = MockLLM(
        canned_response="Fallback streamed 75% [1]", model="llama-3.1-8b", provider_name="groq"
    )
    rag_pre_fail = RAGService(
        settings=settings,
        retriever=retriever,
        llm=ResilientLLM(primary=PreTokenFailLLM(), fallback=fb_mock),
    )
    events = [
        ev
        async for ev in rag_pre_fail.stream_ask(AskRequest(question="What is attendance minimum?"))
    ]
    joined = "".join(events)
    assert "Fallback streamed 75%" in joined
    assert '"provider": "groq"' in joined
    assert '"model": "llama-3.1-8b"' in joined

    # Case 2: mid-stream failure after token emitted -> NO fallback, emits friendly SSE error
    class MidStreamFailLLM:
        provider_name = "gemini"
        model = "gemini-2.5-flash"

        async def generate(self, system_prompt: str, user_prompt: str) -> str:
            return "ok"

        async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
            yield "Attendance is "
            raise LLMError("503 mid-stream drop ?key=leak-check")

    fb_never = MockLLM(canned_response="should not appear", model="llama", provider_name="groq")
    rag_mid_fail = RAGService(
        settings=settings,
        retriever=retriever,
        llm=ResilientLLM(primary=MidStreamFailLLM(), fallback=fb_never),
    )
    mid_events = [
        ev
        async for ev in rag_mid_fail.stream_ask(AskRequest(question="What is attendance minimum?"))
    ]
    mid_joined = "".join(mid_events)
    assert "Attendance is " in mid_joined
    assert "should not appear" not in mid_joined
    assert "event: error" in mid_joined
    assert FRIENDLY_LLM_ERROR in mid_joined
    assert "leak-check" not in mid_joined
    assert fb_never.calls == []


async def test_ask_endpoint_hides_raw_provider_error_and_redacts_secrets(tmp_path: Path) -> None:
    """POST /ask returns HTTP 503 with friendly message when primary + fallback fail."""

    class AlwaysFailLLM:
        provider_name = "gemini"
        model = "gemini-2.5-flash"

        async def generate(self, system_prompt: str, user_prompt: str) -> str:
            raise LLMError("503 high demand ?key=top-secret-key")

        async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
            raise LLMError("503 high demand")
            yield ""  # pragma: no cover

    settings = Settings(
        _env_file=None,
        app_env="test",
        llm_provider="gemini",
        gemini_api_key="top-secret-key",
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
        rerank_abstain_threshold=0.1,
    )
    dense = ChromaDenseStore(
        persist_dir=tmp_path / "chroma",
        collection_name="err_endpoint",
        embedder=DeterministicEmbedder(),
    )
    sparse = BM25Retriever(index_path=tmp_path / "bm25.json")
    retriever = HybridRetriever(
        settings=settings,
        dense_store=dense,
        sparse_store=sparse,
        reranker=KeywordOverlapReranker(),
    )
    retriever.sync_corpus(
        [
            ChunkRecord(
                chunk_id="c1",
                file="rules.txt",
                page=1,
                section_title="Attendance",
                chunk_index=0,
                text="Attendance minimum is 75%.",
                token_count=6,
                content_hash="h1",
                file_hash="fh1",
            )
        ]
    )
    rag = RAGService(
        settings=settings,
        retriever=retriever,
        llm=ResilientLLM(primary=AlwaysFailLLM(), fallback=None),
    )
    app = create_app(settings)
    app.dependency_overrides[get_rag_service] = lambda: rag

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        resp = await client.post("/ask", json={"question": "What is attendance minimum?"})
        assert resp.status_code == 503
        assert resp.json()["detail"] == FRIENDLY_LLM_ERROR
        assert "top-secret-key" not in resp.text


def test_startup_warnings_and_secret_redaction(caplog: pytest.LogCaptureFixture) -> None:
    """Startup check warns on empty GEMINI_API_KEY and invalid GEMINI_MODEL substrings."""
    assert redact_secrets("POST https://x?key=abc123&alt=sse Bearer tok_xyz") == (
        "POST https://x?key=***&alt=sse Bearer ***"
    )

    test_logger = logging.getLogger("test.startup")
    for bad_model in ("gemini-2.5-flash-tts", "gemini-2.5-flash-image", "GEMINI_MODEL=gemini"):
        caplog.clear()
        s = Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key="",
            gemini_model=bad_model,
        )
        with caplog.at_level(logging.WARNING):
            validate_startup_config(s, test_logger)
        assert "GEMINI_API_KEY is empty" in caplog.text
        assert "appears invalid for text generation" in caplog.text

    # Factory wires fallback provider/model when both keys are provided
    res = create_llm(
        Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key="g-key",
            llm_fallback_provider="groq",
            llm_fallback_model="llama-3.3-70b-versatile",
            groq_api_key="q-key",
        )
    )
    assert isinstance(res, ResilientLLM)
    assert res.fallback is not None
    assert res.fallback.provider_name == "groq"
    assert res.fallback.model == "llama-3.3-70b-versatile"
    assert json.dumps({"ok": True})


async def test_query_rewriter_falls_back_to_original_on_llm_error() -> None:
    """If query rewriting hits a transient LLMError, original question is preserved."""

    class FailingRewriterLLM:
        provider_name = "gemini"
        model = "gemini-3.8-flash"

        async def generate(self, system_prompt: str, user_prompt: str) -> str:
            raise LLMError("503 unavailable")

        async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
            raise LLMError("503 unavailable")
            yield ""  # pragma: no cover

    rewriter = QueryRewriter(llm=FailingRewriterLLM(), max_turns=3)
    out = await rewriter.rewrite(
        "What is the fee?",
        [ChatTurn(role="user", content="Explain condonation")],
    )
    assert out == "What is the fee?"

    same_provider_fb = create_llm(
        Settings(
            _env_file=None,
            llm_provider="gemini",
            gemini_api_key="g-key",
            gemini_model="gemini-3.8-flash",
            llm_fallback_provider="gemini",
            llm_fallback_model="gemini-3-flash-preview",
        )
    )
    assert isinstance(same_provider_fb, ResilientLLM)
    assert same_provider_fb.fallback is not None
    assert same_provider_fb.fallback.model == "gemini-3-flash-preview"
