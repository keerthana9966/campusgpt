"""Unit and integration tests for dense, BM25, RRF, and cross-encoder reranking."""

import hashlib
from pathlib import Path

from app.core.config import Settings
from app.retrieval.dense import ChromaDenseStore
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker, _sigmoid
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.sparse import BM25Retriever, tokenize
from app.schemas.ingestion import ChunkRecord
from app.schemas.retrieval import RetrievalFilter, RetrievedChunk


class DeterministicEmbedder:
    """Lightweight deterministic bag-of-words embedder for offline unit tests."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = digest[0] % self.dim
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        else:
            vec[0] = 1.0
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)


class KeywordOverlapReranker:
    """Deterministic reranker scoring query-chunk overlap in [0, 1] for unit tests."""

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int = 5
    ) -> list[RetrievedChunk]:
        q_tokens = set(tokenize(query))
        scored: list[RetrievedChunk] = []
        for chunk in candidates:
            c_tokens = set(tokenize(chunk.text))
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            updated = chunk.model_copy()
            updated.rerank_score = round(overlap, 6)
            updated.score = round(overlap, 6)
            scored.append(updated)
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]


def _sample_chunks() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id="reg__p1__c0",
            file="regulations.pdf",
            page=1,
            section_title="Attendance",
            chunk_index=0,
            text="Minimum attendance requirement is 75% in theory and lab courses.",
            token_count=12,
            content_hash="h1",
            file_hash="fh1",
        ),
        ChunkRecord(
            chunk_id="reg__p2__c1",
            file="regulations.pdf",
            page=2,
            section_title="Grading",
            chunk_index=1,
            text="Medical condonation up to 10% requires Dean approval and INR 1500 fee.",
            token_count=14,
            content_hash="h2",
            file_hash="fh1",
        ),
        ChunkRecord(
            chunk_id="place__p1__c0",
            file="placement.docx",
            page=1,
            section_title="Offer Tiers",
            chunk_index=0,
            text="Super-Dream tier is 15 LPA and above; Dream tier is 8 to 14.99 LPA.",
            token_count=15,
            content_hash="h3",
            file_hash="fh2",
        ),
    ]


def test_reciprocal_rank_fusion_merges_and_preserves_scores() -> None:
    """RRF ranks items appearing high in both lists above single-list hits."""
    dense_list = [
        RetrievedChunk(
            chunk_id="c1", file="a.pdf", page=1, text="alpha", dense_score=0.9, score=0.9
        ),
        RetrievedChunk(
            chunk_id="c2", file="a.pdf", page=2, text="beta", dense_score=0.8, score=0.8
        ),
    ]
    bm25_list = [
        RetrievedChunk(chunk_id="c2", file="a.pdf", page=2, text="beta", bm25_score=3.5, score=3.5),
        RetrievedChunk(
            chunk_id="c3", file="b.pdf", page=1, text="gamma", bm25_score=2.0, score=2.0
        ),
    ]
    fused = reciprocal_rank_fusion([dense_list, bm25_list], k=60, top_n=5)
    assert [c.chunk_id for c in fused] == ["c2", "c1", "c3"]
    assert fused[0].dense_score == 0.8
    assert fused[0].bm25_score == 3.5
    assert fused[0].rrf_score is not None


def test_bm25_persistence_and_metadata_filtering(tmp_path: Path) -> None:
    """BM25 persists index to JSON and filters by file/section/page."""
    index_path = tmp_path / "bm25" / "index.json"
    bm25 = BM25Retriever(index_path=index_path)
    bm25.build(_sample_chunks())
    assert bm25.size == 3

    reloaded = BM25Retriever(index_path=index_path)
    hits = reloaded.search("attendance 75%", top_k=5)
    assert hits[0].chunk_id == "reg__p1__c0"

    filtered = reloaded.search(
        "attendance 75% Super-Dream",
        top_k=5,
        filters=RetrievalFilter(file="placement.docx"),
    )
    assert len(filtered) == 1
    assert filtered[0].file == "placement.docx"


def test_dense_store_and_hybrid_retriever_modes(tmp_path: Path) -> None:
    """HybridRetriever supports dense, bm25, hybrid, and hybrid_rerank modes."""
    settings = Settings(
        _env_file=None,
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_index_path=str(tmp_path / "bm25.json"),
        top_k=2,
        retrieval_candidates=5,
    )
    dense = ChromaDenseStore(
        persist_dir=tmp_path / "chroma",
        collection_name="test_chunks",
        embedder=DeterministicEmbedder(),
    )
    sparse = BM25Retriever(index_path=tmp_path / "bm25.json")
    retriever = HybridRetriever(
        settings=settings,
        dense_store=dense,
        sparse_store=sparse,
        reranker=KeywordOverlapReranker(),
    )
    retriever.sync_corpus(_sample_chunks())

    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        res = retriever.retrieve("Super-Dream tier 15 LPA", top_k=2, mode=mode)  # type: ignore[arg-type]
        assert res.chunks
        assert res.chunks[0].chunk_id == "place__p1__c0"
        assert res.retrieve_ms >= 0.0

    reranked = retriever.retrieve("Super-Dream tier 15 LPA", top_k=2, mode="hybrid_rerank")
    assert reranked.top_rerank_score > 0.5


def test_sigmoid_bounds() -> None:
    """Sigmoid maps extreme negative/positive logits cleanly into (0, 1)."""
    assert 0.0 < _sigmoid(-20.0) < 0.01
    assert abs(_sigmoid(0.0) - 0.5) < 1e-9
    assert 0.99 < _sigmoid(20.0) <= 1.0


def test_cross_encoder_reranker_avoids_double_sigmoid() -> None:
    """When SentenceTransformer CrossEncoder already uses Sigmoid, scores are not re-sigmoided."""

    class Sigmoid:
        pass

    class FakeModel:
        activation_fn = Sigmoid()

        def predict(
            self, pairs: list[tuple[str, str]], show_progress_bar: bool = False
        ) -> list[float]:
            return [0.002, 0.985]

    reranker = CrossEncoderReranker(max_chars=50)
    reranker._model = FakeModel()
    chunks = [
        RetrievedChunk(chunk_id="c1", file="a.txt", page=1, text="irrelevant", score=0.5),
        RetrievedChunk(chunk_id="c2", file="a.txt", page=1, text="relevant", score=0.4),
    ]
    out = reranker.rerank("query", chunks, top_k=2)
    assert out[0].chunk_id == "c2"
    assert out[0].score == 0.985
    assert out[1].score == 0.002


def test_cross_encoder_reranker_truncates_passages() -> None:
    """Reranker truncates candidate passages to max_chars before model prediction."""
    captured_lengths: list[int] = []

    class TruncCheckModel:
        activation_fn = None

        def predict(
            self, pairs: list[tuple[str, str]], show_progress_bar: bool = False
        ) -> list[float]:
            captured_lengths.extend(len(passage) for _q, passage in pairs)
            return [0.5]

    reranker = CrossEncoderReranker(max_chars=120)
    reranker._model = TruncCheckModel()
    long_chunk = RetrievedChunk(
        chunk_id="c1", file="a.txt", page=1, text="word " * 100, score=0.5
    )
    out = reranker.rerank("query", [long_chunk], top_k=1)
    assert len(out) == 1
    assert captured_lengths == [120]
