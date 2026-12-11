"""Hybrid retrieval orchestrator combining dense, BM25, RRF, and cross-encoder reranking."""

import time
from concurrent.futures import ThreadPoolExecutor

from app.core.config import Settings
from app.core.logging import get_logger
from app.retrieval.dense import ChromaDenseStore
from app.retrieval.reranker import CrossEncoderReranker, Reranker
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.sparse import BM25Retriever
from app.schemas.ingestion import ChunkRecord
from app.schemas.retrieval import RetrievalFilter, RetrievalMode, RetrievalResult, RetrievedChunk

logger = get_logger("app.retrieval.hybrid")


class HybridRetriever:
    """Coordinates indexing and multi-stage hybrid retrieval."""

    def __init__(
        self,
        settings: Settings,
        dense_store: ChromaDenseStore | None = None,
        sparse_store: BM25Retriever | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.dense_store = dense_store or ChromaDenseStore(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.chroma_collection_name,
            embedding_model_name=settings.embedding_model,
        )
        self.sparse_store = sparse_store or BM25Retriever(index_path=settings.bm25_index_path)
        self.reranker: Reranker = reranker or CrossEncoderReranker(
            model_name=settings.reranker_model,
            max_chars=settings.rerank_max_chars,
        )

    def sync_corpus(
        self,
        all_chunks: list[ChunkRecord],
        updated_files: list[str] | None = None,
    ) -> None:
        """Synchronize ChromaDB and BM25 indexes with the canonical chunk list."""
        if updated_files:
            for filename in updated_files:
                self.dense_store.delete_file(filename)
            updated_set = set(updated_files)
            chunks_to_upsert = [c for c in all_chunks if c.file in updated_set]
            self.dense_store.upsert_chunks(chunks_to_upsert)
        else:
            self.dense_store.reset()
            self.dense_store.upsert_chunks(all_chunks)

        self.sparse_store.build(all_chunks)

    def remove_document(
        self,
        document_id: str,
        filename: str,
        remaining_chunks: list[ChunkRecord],
        deleted_chunks_snapshot: list[ChunkRecord] | None = None,
    ) -> None:
        """Remove a document from ChromaDB and rebuild BM25, rolling back Chroma on failure."""
        self.dense_store.delete_document(document_id, filename=filename)
        try:
            self.sparse_store.build(remaining_chunks)
        except Exception:
            if deleted_chunks_snapshot:
                self.dense_store.upsert_chunks(deleted_chunks_snapshot)
            raise

    def reset_indexes(self) -> None:
        """Clear both ChromaDB and BM25 indexes."""
        self.dense_store.reset()
        self.sparse_store.build([])

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: RetrievalFilter | None = None,
        mode: RetrievalMode = "hybrid_rerank",
    ) -> RetrievalResult:
        """Execute retrieval in the specified mode and return chunks with stage latencies."""
        k_final = top_k or self.settings.top_k
        candidates_n = max(self.settings.retrieval_candidates, k_final)

        t_ret_start = time.perf_counter()
        dense_ms = 0.0
        bm25_ms = 0.0
        if mode == "dense":
            candidates = self.dense_store.search(query, top_k=k_final, filters=filters)
            dense_ms = round((time.perf_counter() - t_ret_start) * 1000, 2)
        elif mode == "bm25":
            candidates = self.sparse_store.search(query, top_k=k_final, filters=filters)
            bm25_ms = round((time.perf_counter() - t_ret_start) * 1000, 2)
        else:

            def _run_dense() -> tuple[list[RetrievedChunk], float]:
                t0 = time.perf_counter()
                hits = self.dense_store.search(query, top_k=candidates_n, filters=filters)
                return hits, round((time.perf_counter() - t0) * 1000, 2)

            def _run_sparse() -> tuple[list[RetrievedChunk], float]:
                t0 = time.perf_counter()
                hits = self.sparse_store.search(query, top_k=candidates_n, filters=filters)
                return hits, round((time.perf_counter() - t0) * 1000, 2)

            with ThreadPoolExecutor(max_workers=2) as pool:
                dense_future = pool.submit(_run_dense)
                sparse_future = pool.submit(_run_sparse)
                dense_hits, dense_ms = dense_future.result()
                bm25_hits, bm25_ms = sparse_future.result()

            fusion_top_n = candidates_n if mode == "hybrid_rerank" else k_final
            candidates = reciprocal_rank_fusion(
                [dense_hits, bm25_hits],
                k=self.settings.rrf_k,
                top_n=fusion_top_n,
            )
        retrieve_ms = round((time.perf_counter() - t_ret_start) * 1000, 2)

        rerank_ms = 0.0
        final_chunks: list[RetrievedChunk] = candidates[:k_final]
        if mode == "hybrid_rerank" and candidates:
            t_rerank_start = time.perf_counter()
            final_chunks = self.reranker.rerank(query, candidates, top_k=k_final)
            rerank_ms = round((time.perf_counter() - t_rerank_start) * 1000, 2)

        top_score = final_chunks[0].score if final_chunks else 0.0
        logger.info(
            "retrieval_completed",
            extra={
                "extra_fields": {
                    "mode": mode,
                    "hits": len(final_chunks),
                    "top_score": top_score,
                    "dense_ms": dense_ms,
                    "bm25_ms": bm25_ms,
                    "retrieve_ms": retrieve_ms,
                    "rerank_ms": rerank_ms,
                }
            },
        )
        return RetrievalResult(
            chunks=final_chunks,
            top_rerank_score=top_score,
            retrieve_ms=retrieve_ms,
            rerank_ms=rerank_ms,
            mode=mode,
        )
