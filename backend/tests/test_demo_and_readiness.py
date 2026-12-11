"""Tests for read-only DEMO_MODE, warm-up readiness gate, proxy rate limiting, and SPA serving."""

from pathlib import Path

import httpx
import pytest
from app.core.config import Settings
from app.core.deps import get_rag_service
from app.generation.rag import RAGService
from app.llm.mock import MockLLM
from app.llm.retry import redact_secrets
from app.main import create_app
from app.retrieval.dense import ChromaDenseStore
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse import BM25Retriever
from app.schemas.ingestion import ChunkRecord
from fastapi.testclient import TestClient
from tests.test_retrieval import DeterministicEmbedder, KeywordOverlapReranker


def _make_service(tmp_path: Path, settings: Settings) -> RAGService:
    dense = ChromaDenseStore(
        persist_dir=tmp_path / "chroma",
        collection_name="demo_test",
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
                file="regulations.pdf",
                page=1,
                section_title="Attendance",
                chunk_index=0,
                text="Minimum 75% aggregate attendance is required.",
                token_count=7,
                content_hash="ch-demo-1",
                file_hash="fh-demo-1",
            )
        ]
    )
    return RAGService(settings=settings, retriever=retriever, llm=MockLLM())


async def test_demo_mode_blocks_mutations_and_keeps_queries_readonly(tmp_path: Path) -> None:
    """DEMO_MODE=true disables uploads, deletions, and resets while allowing Q&A."""
    settings = Settings(
        _env_file=None,
        app_env="test",
        llm_provider="mock",
        demo_mode=True,
        guardrails_enabled=False,
        max_query_length=35,
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
        rerank_abstain_threshold=0.1,
    )
    service = _make_service(tmp_path, settings)
    app = create_app(settings)
    app.dependency_overrides[get_rag_service] = lambda: service

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["demo_mode"] is True
        assert health.json()["max_query_length"] == 35

        ingest = await client.post(
            "/ingest",
            files={"files": ("test.txt", b"hello world", "text/plain")},
        )
        assert ingest.status_code == 403

        del_one = await client.delete("/documents/fh-demo-1")
        assert del_one.status_code == 403

        del_all = await client.delete("/documents?confirm=true")
        assert del_all.status_code == 403

        reset = await client.post("/conversations/shared-sess/reset")
        assert reset.status_code == 403

        # Even if guardrails_enabled=False, demo_mode enforces max_query_length
        too_long = await client.post("/ask", json={"question": "x" * 50})
        assert too_long.status_code == 400

        ok = await client.post("/api/ask", json={"question": "minimum attendance?"})
        assert ok.status_code == 200


async def test_warmup_readiness_gate_transitions_from_503_to_200(tmp_path: Path) -> None:
    """/health returns 503 until the warm-up query completes inside lifespan."""
    called = {"count": 0}

    def fake_warmup(_: Settings) -> int:
        called["count"] += 1
        return 12

    settings = Settings(
        _env_file=None,
        app_env="production",
        llm_provider="mock",
        warmup_on_startup=True,
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
    )
    app = create_app(settings, warmup_fn=fake_warmup)

    # Without lifespan triggered yet, service reports 503 starting
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        pre = await client.get("/health")
        assert pre.status_code == 503
        assert pre.json()["ready"] is False
        assert pre.json()["status"] == "starting"

    # Inside lifespan context, warmup runs and flips /health to 200 ready=True
    with TestClient(app) as sync_client:
        assert called["count"] == 1
        ready_resp = sync_client.get("/api/health")
        assert ready_resp.status_code == 200
        assert ready_resp.json()["ready"] is True
        assert ready_resp.json()["status"] == "ok"


async def test_proxy_forwarded_ip_rate_limit_and_spa_static_serving(tmp_path: Path) -> None:
    """Rate limiter isolates proxy IPs and serves static SPA without consuming quota."""
    static_dir = tmp_path / "static"
    assets_dir = static_dir / "assets"
    assets_dir.mkdir(parents=True)
    html_content = "<html><body>CampusGPT SPA</body></html>"
    (static_dir / "index.html").write_text(html_content, encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    settings = Settings(
        _env_file=None,
        app_env="test",
        llm_provider="mock",
        rate_limit_per_minute=2,
        static_dir=str(static_dir),
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
        rerank_abstain_threshold=0.1,
    )
    service = _make_service(tmp_path, settings)
    app = create_app(settings)
    app.dependency_overrides[get_rag_service] = lambda: service

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Static SPA loads do not consume Q&A quota
        for _ in range(4):
            spa = await client.get("/", headers={"X-Forwarded-For": "203.0.113.10"})
            assert spa.status_code == 200
            assert "CampusGPT SPA" in spa.text

        # Client A can make 2 API calls; 3rd is 429
        for _ in range(2):
            r = await client.post(
                "/api/ask",
                json={"question": "minimum attendance?"},
                headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.1"},
            )
            assert r.status_code == 200
        r3 = await client.post(
            "/api/ask",
            json={"question": "minimum attendance?"},
            headers={"X-Forwarded-For": "203.0.113.10, 10.0.0.1"},
        )
        assert r3.status_code == 429

        # Distinct IP Client B still has fresh quota
        other = await client.post(
            "/api/ask",
            json={"question": "minimum attendance?"},
            headers={"X-Forwarded-For": "198.51.100.77"},
        )
        assert other.status_code == 200

        unknown_api = await client.get("/api/does-not-exist")
        assert unknown_api.status_code == 404


def test_redact_secrets_masks_provider_api_keys(caplog: pytest.LogCaptureFixture) -> None:
    """API key patterns are masked before any log emission."""
    del caplog
    sample = "Failed calling ?key=AIzaFakeSecretKey123456 with Bearer gsk_FakeGroqSecretKey98765"
    masked = redact_secrets(sample)
    assert "AIzaFakeSecretKey123456" not in masked
    assert "gsk_FakeGroqSecretKey98765" not in masked
