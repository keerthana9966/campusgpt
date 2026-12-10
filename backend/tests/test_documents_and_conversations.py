"""Tests for document deletion across all stores and conversation reset/isolation."""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from app.core.config import Settings
from app.core.deps import get_ingestion_pipeline, get_rag_service, get_retriever
from app.generation.rag import RAGService, normalize_display_math
from app.generation.rewriter import ConversationMemory
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.store import SQLiteChunkStore
from app.llm.mock import MockLLM
from app.main import create_app
from app.retrieval.dense import ChromaDenseStore
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse import BM25Retriever
from app.schemas.ingestion import ChunkRecord
from app.schemas.qa import AskRequest, ChatTurn
from tests.test_retrieval import DeterministicEmbedder, KeywordOverlapReranker


def _build_test_app(
    tmp_path: Path,
) -> tuple[httpx.AsyncClient, HybridRetriever, IngestionPipeline, RAGService]:
    settings = Settings(
        _env_file=None,
        app_env="test",
        llm_provider="mock",
        raw_data_dir=str(tmp_path / "raw"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
        rerank_abstain_threshold=0.1,
    )
    dense = ChromaDenseStore(
        persist_dir=tmp_path / "chroma",
        collection_name="doc_mgmt_test",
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
        settings=settings,
        store=store,
        on_chunks_updated=retriever.sync_corpus,
        on_document_deleted=retriever.remove_document,
        on_corpus_reset=retriever.reset_indexes,
    )
    memory = ConversationMemory(max_turns=3)
    rag_service = RAGService(settings=settings, retriever=retriever, llm=MockLLM(), memory=memory)

    app = create_app(settings)
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_ingestion_pipeline] = lambda: pipeline
    app.dependency_overrides[get_rag_service] = lambda: rag_service
    transport = httpx.ASGITransport(app=app)
    client = httpx.AsyncClient(transport=transport, base_url="http://testserver")
    return client, retriever, pipeline, rag_service


async def test_delete_single_document_purges_all_stores_and_allows_reupload(
    tmp_path: Path,
) -> None:
    """Deleting one fixture doc purges Chroma, BM25, SQLite, and cached uploads cleanly."""
    client, retriever, _pipeline, _rag = _build_test_app(tmp_path)
    uploads_dir = tmp_path / "raw" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    cached_upload = uploads_dir / "personal_resume.txt"
    cached_upload.write_text("cached upload", encoding="utf-8")

    resume_bytes = (
        b"# Resume\nKeerthana achieved a CGPA of 9.45 in Computer Science and interned at Acme."
    )
    policy_bytes = (
        b"# Academic Policy\nMinimum attendance required for final examinations is 75 percent."
    )

    async with client:
        r1 = await client.post(
            "/ingest",
            files=[("files", ("personal_resume.txt", resume_bytes, "text/plain"))],
        )
        r2 = await client.post(
            "/ingest",
            files=[("files", ("academic_policy.txt", policy_bytes, "text/plain"))],
        )
        assert r1.status_code == 200
        assert r2.status_code == 200

        docs_before = (await client.get("/documents")).json()
        assert len(docs_before) == 2
        resume_doc = next(d for d in docs_before if d["file_name"] == "personal_resume.txt")
        policy_doc = next(d for d in docs_before if d["file_name"] == "academic_policy.txt")

        # Delete resume by its stable id
        del_resp = await client.delete(f"/documents/{resume_doc['id']}")
        assert del_resp.status_code == 200
        assert del_resp.json()["status"] == "deleted"
        assert del_resp.json()["file_name"] == "personal_resume.txt"
        assert del_resp.json()["chunks_removed"] >= 1
        assert not cached_upload.exists()

        # (a) Removed from GET /documents
        docs_after = (await client.get("/documents")).json()
        assert [d["id"] for d in docs_after] == [policy_doc["id"]]

        # (b) Gone from dense and BM25 search results
        dense_hits = retriever.dense_store.search("Keerthana CGPA 9.45", top_k=5)
        assert all(h.file != "personal_resume.txt" for h in dense_hits)
        bm25_hits = retriever.sparse_store.search("Keerthana CGPA 9.45", top_k=5)
        assert all(h.file != "personal_resume.txt" for h in bm25_hits)

        # (c) Other document untouched
        policy_dense = retriever.dense_store.search("minimum attendance 75 percent", top_k=5)
        assert any(h.file == "academic_policy.txt" for h in policy_dense)
        policy_bm25 = retriever.sparse_store.search("minimum attendance 75 percent", top_k=5)
        assert any(h.file == "academic_policy.txt" for h in policy_bm25)

        # (d) Re-uploading the deleted file succeeds without dedup skip
        reupload = await client.post(
            "/ingest",
            files=[("files", ("personal_resume.txt", resume_bytes, "text/plain"))],
        )
        assert reupload.status_code == 200
        assert reupload.json()["results"][0]["status"] == "ingested"
        assert reupload.json()["chunks_created"] == 1

        # (e) Deleting non-existent document returns 404
        missing = await client.delete("/documents/does-not-exist-hash")
        assert missing.status_code == 404


async def test_clear_all_documents_requires_confirm_and_resets_stores(tmp_path: Path) -> None:
    """DELETE /documents requires ?confirm=true and clears all stores when confirmed."""
    client, retriever, _pipeline, _rag = _build_test_app(tmp_path)
    async with client:
        await client.post(
            "/ingest",
            files=[("files", ("doc_a.txt", b"# Doc A\nAttendance rule 75%.", "text/plain"))],
        )
        no_confirm = await client.delete("/documents")
        assert no_confirm.status_code == 400

        confirmed = await client.delete("/documents?confirm=true")
        assert confirmed.status_code == 200
        assert confirmed.json()["status"] == "cleared"
        assert confirmed.json()["documents_removed"] == 1
        assert (await client.get("/documents")).json() == []
        assert retriever.dense_store.count() == 0
        assert retriever.sparse_store.size == 0


def test_remove_document_rolls_back_chroma_if_bm25_fails(tmp_path: Path) -> None:
    """If BM25 rebuild fails during deletion, ChromaDB is restored to stay consistent."""
    settings = Settings(
        _env_file=None,
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
    )
    dense = ChromaDenseStore(
        persist_dir=tmp_path / "chroma",
        collection_name="rollback_test",
        embedder=DeterministicEmbedder(),
    )
    sparse = BM25Retriever(index_path=tmp_path / "bm25.json")
    retriever = HybridRetriever(
        settings=settings,
        dense_store=dense,
        sparse_store=sparse,
        reranker=KeywordOverlapReranker(),
    )
    chunk = ChunkRecord(
        chunk_id="c1",
        file="doc.txt",
        page=1,
        section_title="Rules",
        chunk_index=0,
        text="Policy text.",
        token_count=3,
        content_hash="ch1",
        file_hash="fh1",
    )
    retriever.sync_corpus([chunk])

    def boom(_chunks: list[ChunkRecord]) -> None:
        raise OSError("disk full")

    sparse.build = boom  # type: ignore[method-assign]
    with pytest.raises(OSError, match="disk full"):
        retriever.remove_document("fh1", "doc.txt", [], [chunk])

    assert dense.count() == 1


async def test_conversation_reset_and_session_isolation(tmp_path: Path) -> None:
    """Resetting a conversation clears its memory and sessions never leak into each other."""
    client, _retriever, _pipeline, rag = _build_test_app(tmp_path)
    async with client:
        await client.post(
            "/ingest",
            files=[
                (
                    "files",
                    (
                        "rules.txt",
                        (
                            b"# Attendance\n"
                            b"Minimum attendance is 75 percent.\n"
                            b"Condonation fee is INR 1500."
                        ),
                        "text/plain",
                    ),
                )
            ],
        )

        # Turn 1 in session A
        r_a1 = await client.post(
            "/ask",
            json={"question": "What is minimum attendance?", "session_id": "sess-a"},
        )
        assert r_a1.status_code == 200
        assert len(rag.memory.get_history("sess-a")) == 2
        assert rag.memory.get_history("sess-b") == []

        # Session B starts clean (no rewritten query from session A)
        r_b1 = await client.post(
            "/ask",
            json={"question": "What is the condonation fee?", "session_id": "sess-b"},
        )
        assert r_b1.status_code == 200
        assert r_b1.json()["rewritten_query"] is None

        # Reset session A
        reset_resp = await client.post("/conversations/sess-a/reset")
        assert reset_resp.status_code == 200
        assert reset_resp.json() == {"status": "reset", "conversation_id": "sess-a"}
        assert rag.memory.get_history("sess-a") == []
        # Session B untouched
        assert len(rag.memory.get_history("sess-b")) == 2


async def test_stream_ask_emits_error_event_on_llm_failure(tmp_path: Path) -> None:
    """Mid-stream LLM exceptions emit an SSE error event instead of silently truncating."""

    class FailingStreamLLM(MockLLM):
        async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
            yield "Partial "
            raise RuntimeError("upstream stream failure")

    client, retriever, _pipeline, _rag = _build_test_app(tmp_path)
    failing_rag = RAGService(
        settings=Settings(
            _env_file=None,
            rerank_abstain_threshold=0.1,
            chroma_persist_dir=str(tmp_path / "chroma"),
            bm25_index_path=str(tmp_path / "bm25.json"),
        ),
        retriever=retriever,
        llm=FailingStreamLLM(),
    )
    app = create_app(
        Settings(
            _env_file=None,
            app_env="test",
            llm_provider="mock",
            chroma_persist_dir=str(tmp_path / "chroma"),
            bm25_index_path=str(tmp_path / "bm25.json"),
        )
    )
    app.dependency_overrides[get_rag_service] = lambda: failing_rag

    async with client:
        await client.post(
            "/ingest",
            files=[("files", ("rules.txt", b"# Rules\nAttendance minimum is 75%.", "text/plain"))],
        )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as stream_client:
        resp = await stream_client.post(
            "/ask/stream",
            json={"question": "What is attendance minimum?"},
        )
        assert resp.status_code == 200
        assert "event: error" in resp.text
        assert "The AI service is busy. Please try again in a moment." in resp.text
        assert "upstream stream failure" not in resp.text


async def test_two_turn_lateral_entry_comparison_uses_resolved_history_and_normalizes_math(
    tmp_path: Path,
) -> None:
    """Two-turn follow-up preserves prior 160-credit value, avoids abstention, and normalizes >=."""

    class TwoTurnCreditLLM(MockLLM):
        async def generate(self, system_prompt: str, user_prompt: str) -> str:
            self.calls.append((system_prompt, user_prompt))
            q_block = user_prompt.split("<question>")[-1]
            if "Rewrite follow-up queries" in system_prompt:
                assert "160 credits" in user_prompt
                return (
                    "Does the 160-credit graduation requirement for regular-entry "
                    "B.Tech students apply to lateral-entry students?"
                )
            if "lateral-entry" in q_block:
                assert "<conversation_history>" in user_prompt
                assert "160 credits" in user_prompt
                return (
                    "No, lateral-entry students need 120 credits with CGPA $\\ge$ 5.0 [1], "
                    "compared with 160 credits for regular entry."
                )
            if "regular-entry" in q_block:
                return "Regular-entry B.Tech students must earn 160 credits with CGPA $\\ge$ 5 [1]."
            return "I couldn't find this in the provided documents."

    client, retriever, _pipeline, _rag = _build_test_app(tmp_path)
    rag_with_llm = RAGService(
        settings=Settings(
            _env_file=None,
            rerank_abstain_threshold=0.1,
            chroma_persist_dir=str(tmp_path / "chroma"),
            bm25_index_path=str(tmp_path / "bm25.json"),
        ),
        retriever=retriever,
        llm=TwoTurnCreditLLM(),
    )
    app = create_app(
        Settings(
            _env_file=None,
            app_env="test",
            llm_provider="mock",
            chroma_persist_dir=str(tmp_path / "chroma"),
            bm25_index_path=str(tmp_path / "bm25.json"),
        )
    )
    app.dependency_overrides[get_rag_service] = lambda: rag_with_llm

    retriever.sync_corpus(
        [
            ChunkRecord(
                chunk_id="r22__p10",
                file="VNR-R22.pdf",
                page=10,
                section_title="Semester Scheme:",
                chunk_index=0,
                text=(
                    "Regular-entry B.Tech student must secure a total of 160 credits "
                    "with a CGPA >= 5 to graduate."
                ),
                token_count=20,
                content_hash="ch-r1",
                file_hash="fh-r22",
            ),
            ChunkRecord(
                chunk_id="r22__p40",
                file="VNR-R22.pdf",
                page=40,
                section_title="33.1 Award of B.Tech. Degree:",
                chunk_index=1,
                text=(
                    "A lateral entry B.Tech student shall register for 120 credits and "
                    "secure a minimum of 120 credits with CGPA >= 5.0 from II year to IV year."
                ),
                token_count=28,
                content_hash="ch-r2",
                file_hash="fh-r22",
            ),
        ]
    )

    async with client:
        pass  # fixture helper not used for /ask directly below
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as api_client:
        r1 = await api_client.post(
            "/ask",
            json={
                "question": (
                    "Under VNR VJIET R22, how many credits must a regular-entry "
                    "B.Tech student earn to graduate?"
                ),
                "session_id": "lat-sess",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["abstained"] is False
        assert "160 credits" in d1["answer"]
        assert "CGPA ≥ 5 [1]" in d1["answer"]
        assert "$\\ge$" not in d1["answer"]

        r2 = await api_client.post(
            "/ask",
            json={
                "question": "Does that same credit requirement apply to lateral-entry students?",
                "session_id": "lat-sess",
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["abstained"] is False
        assert "120 credits" in d2["answer"]
        assert "160" in d2["answer"]
        assert "CGPA ≥ 5.0 [1]" in d2["answer"]
        assert "$\\ge$" not in d2["answer"]
        assert d2["citations"]
        assert d2["citations"][0]["page"] == 40

    assert normalize_display_math("CGPA $\\ge$ 5.0 and $\\le 10$ plus $10\\%$") == (
        "CGPA ≥ 5.0 and ≤ 10 plus 10%"
    )


async def test_stream_ask_exact_screenshot_rewrite_never_depends_on_rewriter_wording(
    tmp_path: Path,
) -> None:
    """SSE stream with exact rewrite 'Does the 160 credits...' retrieves p.40 and answers."""
    exact_rewrite = "Does the 160 credits requirement apply to lateral-entry students?"

    class StreamExactRewriteLLM(MockLLM):
        async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
            self.calls.append((system_prompt, user_prompt))
            assert exact_rewrite in user_prompt
            assert "120 credits" in user_prompt
            assert "160 credits" in user_prompt
            yield "No, lateral-entry students need 120 credits with CGPA $\\ge$ 5.0 [1], "
            yield "compared with 160 credits for regular entry."

    _client, retriever, _pipeline, _rag = _build_test_app(tmp_path)
    retriever.sync_corpus(
        [
            ChunkRecord(
                chunk_id="r22__p10",
                file="VNR-R22.pdf",
                page=10,
                section_title="Semester Scheme:",
                chunk_index=0,
                text=(
                    "Each regular-entry B.Tech student shall secure a total of 160 credits "
                    "with a CGPA >= 5 to graduate."
                ),
                token_count=18,
                content_hash="ch-reg",
                file_hash="fh-r22",
            ),
            ChunkRecord(
                chunk_id="r22__p40",
                file="VNR-R22.pdf",
                page=40,
                section_title="33.1 Award of B.Tech. Degree:",
                chunk_index=1,
                text=(
                    "A lateral-entry student must register for 120 credits and secure "
                    "120 credits with CGPA >= 5.0 requirement to graduate."
                ),
                token_count=22,
                content_hash="ch-lat",
                file_hash="fh-r22",
            ),
        ]
    )
    rag_stream = RAGService(
        settings=Settings(
            _env_file=None,
            rerank_abstain_threshold=0.35,
            chroma_persist_dir=str(tmp_path / "chroma"),
            bm25_index_path=str(tmp_path / "bm25.json"),
        ),
        retriever=retriever,
        llm=StreamExactRewriteLLM(),
    )

    events: list[tuple[str, dict[str, object]]] = []
    req = AskRequest(
        question="Does that same credit requirement apply to lateral-entry students?",
        history=[
            ChatTurn(
                role="user",
                content=(
                    "Under VNR VJIET R22, how many credits must a regular-entry "
                    "B.Tech student earn to graduate?"
                ),
            ),
            ChatTurn(
                role="assistant",
                content="Regular-entry students must earn 160 credits with CGPA ≥ 5 [1].",
            ),
        ],
        session_id="exact-rw-stream",
    )
    async for raw_frame in rag_stream.stream_ask(req, rewritten_query=exact_rewrite):
        ev_name = ""
        data_line = ""
        for line in raw_frame.strip().splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_line = line[5:].strip()
        if ev_name and data_line:
            events.append((ev_name, json.loads(data_line)))

    meta_payload = next(d for name, d in events if name == "meta")
    candidates = meta_payload["candidates"]
    assert isinstance(candidates, list) and candidates[0]["page"] == 40
    done_payload = next(d for name, d in events if name == "done")
    assert done_payload["abstained"] is False
    assert "120 credits" in str(done_payload["answer"])
    assert "160" in str(done_payload["answer"])
    assert "CGPA ≥ 5.0 [1]" in str(done_payload["answer"])
    cits = done_payload["citations"]
    assert isinstance(cits, list) and cits[0]["page"] == 40
