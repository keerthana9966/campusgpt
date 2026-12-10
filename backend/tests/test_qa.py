"""Unit and integration tests for M4: LLM adapters, citations, abstention, and /ask endpoints."""

import json
from pathlib import Path

import httpx
import pytest
from app.core.config import Settings
from app.core.deps import get_ingestion_pipeline, get_rag_service, get_retriever
from app.generation.citation import build_citations, extract_citation_indices
from app.generation.rag import ABSTAIN_MESSAGE, RAGService
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.store import SQLiteChunkStore
from app.llm.base import LLMError
from app.llm.factory import create_llm
from app.llm.gemini import GeminiLLM
from app.llm.groq import GroqLLM
from app.llm.mock import MockLLM
from app.llm.ollama import OllamaLLM
from app.llm.resilient import ResilientLLM
from app.main import create_app
from app.retrieval.dense import ChromaDenseStore
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse import BM25Retriever
from app.schemas.qa import AskRequest
from app.schemas.retrieval import RetrievedChunk
from tests.test_retrieval import DeterministicEmbedder, KeywordOverlapReranker


def test_citation_extraction_and_validation() -> None:
    """Citation validator preserves valid [1] markers and strips fabricated [99]."""
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            file="reg.pdf",
            page=1,
            section_title="Attendance",
            text="Minimum attendance is 75 percent.",
            score=0.91,
        )
    ]
    assert extract_citation_indices("Rule [1] and [1, 99]") == [1, 99]
    cleaned, citations, invalid = build_citations(
        "Minimum attendance is 75% [1]. Fake note [99].",
        chunks,
        validate_existence=True,
    )
    assert invalid == [99]
    assert "[99]" not in cleaned
    assert "[1]" in cleaned
    assert len(citations) == 1
    assert citations[0].file == "reg.pdf"
    assert citations[0].page == 1


async def test_abstention_skips_llm_when_rerank_score_below_threshold(tmp_path: Path) -> None:
    """Low reranker score triggers immediate abstention with zero LLM calls."""
    settings = Settings(
        _env_file=None,
        rerank_abstain_threshold=0.8,
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
    )
    dense = ChromaDenseStore(
        persist_dir=tmp_path / "chroma",
        collection_name="abstain_test",
        embedder=DeterministicEmbedder(),
    )
    sparse = BM25Retriever(index_path=tmp_path / "bm25.json")
    retriever = HybridRetriever(
        settings=settings,
        dense_store=dense,
        sparse_store=sparse,
        reranker=KeywordOverlapReranker(),
    )
    llm = MockLLM()
    service = RAGService(settings=settings, retriever=retriever, llm=llm)

    response = await service.ask(AskRequest(question="What is the quantum shuttle fee?"))
    assert response.abstained is True
    assert response.answer == ABSTAIN_MESSAGE
    assert response.citations == []
    assert llm.calls == []


async def test_llm_adapters_via_mock_transport() -> None:
    """Gemini, Groq, and Ollama adapters parse responses and raise on missing keys."""
    with pytest.raises(LLMError):
        GeminiLLM(api_key="")
    with pytest.raises(LLMError):
        GroqLLM(api_key="")

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        if "streamGenerateContent" in str(request.url):
            sse = (
                'data: {"candidates":[{"content":{"parts":[{"text":"Hello "}]}}]}\n\n'
                'data: {"candidates":[{"content":{"parts":[{"text":"world [1]"}]}}]}\n\n'
            )
            return httpx.Response(200, content=sse.encode("utf-8"))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Gemini answer [1]"}]}}]},
        )

    gemini = GeminiLLM(api_key="test-key", transport=httpx.MockTransport(gemini_handler))
    assert await gemini.generate("sys", "user") == "Gemini answer [1]"
    streamed = "".join([tok async for tok in gemini.stream("sys", "user")])
    assert streamed == "Hello world [1]"

    def groq_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if payload.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Groq "}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"stream"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode("utf-8"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "Groq answer"}}]})

    groq = GroqLLM(api_key="test-key", transport=httpx.MockTransport(groq_handler))
    assert await groq.generate("sys", "user") == "Groq answer"
    assert "".join([tok async for tok in groq.stream("sys", "user")]) == "Groq stream"

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if payload.get("stream"):
            ndjson = (
                '{"message":{"content":"Qwen "},"done":false}\n'
                '{"message":{"content":"local"},"done":true}\n'
            )
            return httpx.Response(200, content=ndjson.encode("utf-8"))
        return httpx.Response(200, json={"message": {"content": "Ollama answer"}})

    ollama = OllamaLLM(transport=httpx.MockTransport(ollama_handler))
    assert await ollama.generate("sys", "user") == "Ollama answer"
    assert "".join([tok async for tok in ollama.stream("sys", "user")]) == "Qwen local"

    created = create_llm(Settings(_env_file=None, llm_provider="mock"))
    assert isinstance(created, ResilientLLM)
    assert isinstance(created.primary, MockLLM)


async def test_ingest_then_ask_and_stream_integration(tmp_path: Path) -> None:
    """Full integration: /ingest fixture document then /ask and /ask/stream with MockLLM."""
    settings = Settings(
        _env_file=None,
        app_env="test",
        llm_provider="mock",
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
        rerank_abstain_threshold=0.2,
    )
    dense = ChromaDenseStore(
        persist_dir=tmp_path / "chroma",
        collection_name="integration_chunks",
        embedder=DeterministicEmbedder(),
    )
    sparse = BM25Retriever(index_path=tmp_path / "bm25.json")
    retriever = HybridRetriever(
        settings=settings,
        dense_store=dense,
        sparse_store=sparse,
        reranker=KeywordOverlapReranker(),
    )
    store = SQLiteChunkStore(tmp_path / "chunks.db")
    pipeline = IngestionPipeline(
        settings=settings, store=store, on_chunks_updated=retriever.sync_corpus
    )
    rag_service = RAGService(settings=settings, retriever=retriever, llm=MockLLM())

    app = create_app(settings)
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_ingestion_pipeline] = lambda: pipeline
    app.dependency_overrides[get_rag_service] = lambda: rag_service

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        ingest_resp = await client.post(
            "/ingest",
            files=[
                (
                    "files",
                    (
                        "placement.txt",
                        (
                            b"# Placement Eligibility\n"
                            b"Students need a minimum CGPA of 6.0 and at most 2 active backlogs."
                        ),
                        "text/plain",
                    ),
                )
            ],
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["chunks_created"] == 1

        ask_resp = await client.post(
            "/ask",
            json={"question": "What is the minimum CGPA for placement?", "top_k": 3},
        )
        assert ask_resp.status_code == 200
        data = ask_resp.json()
        assert data["abstained"] is False
        assert "6.0" in data["answer"]
        assert len(data["citations"]) == 1
        assert data["citations"][0]["file"] == "placement.txt"

        stream_resp = await client.post(
            "/ask/stream",
            json={"question": "What is the minimum CGPA for placement?"},
        )
        assert stream_resp.status_code == 200
        body = stream_resp.text
        assert "event: meta" in body
        assert "event: token" in body
        assert "event: done" in body

        abstain_resp = await client.post(
            "/ask",
            json={"question": "What color are campus bicycles?"},
        )
        assert abstain_resp.status_code == 200
        assert abstain_resp.json()["abstained"] is True
        assert abstain_resp.json()["answer"] == ABSTAIN_MESSAGE
