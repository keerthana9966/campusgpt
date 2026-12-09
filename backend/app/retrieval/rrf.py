"""Reciprocal Rank Fusion (RRF) for merging ranked retrieval lists."""

from app.schemas.retrieval import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int = 60,
    top_n: int = 20,
) -> list[RetrievedChunk]:
    """Merge multiple ranked candidate lists using Reciprocal Rank Fusion.

    RRF(d) = sum_i 1 / (k + rank_i(d)), where rank_i(d) is 1-indexed.
    """
    if k <= 0:
        raise ValueError("RRF smoothing constant k must be positive.")

    rrf_scores: dict[str, float] = {}
    merged_chunks: dict[str, RetrievedChunk] = {}

    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
            existing = merged_chunks.get(item.chunk_id)
            if existing is None:
                merged_chunks[item.chunk_id] = item.model_copy()
            else:
                if item.dense_score is not None:
                    existing.dense_score = item.dense_score
                if item.bm25_score is not None:
                    existing.bm25_score = item.bm25_score

    ordered_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_n]
    results: list[RetrievedChunk] = []
    for cid in ordered_ids:
        chunk = merged_chunks[cid]
        rrf_val = round(rrf_scores[cid], 6)
        chunk.rrf_score = rrf_val
        chunk.score = rrf_val
        results.append(chunk)
    return results
