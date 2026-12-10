"""FastAPI dependency providers for shared retrieval and ingestion services."""

from functools import lru_cache

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.generation.rag import RAGService
from app.generation.rewriter import ConversationMemory
from app.ingestion.pipeline import IngestionPipeline
from app.llm.base import BaseLLM
from app.llm.factory import create_llm
from app.retrieval.hybrid import HybridRetriever


@lru_cache(maxsize=4)
def _cached_retriever(
    chroma_dir: str,
    collection_name: str,
    bm25_path: str,
    embedding_model: str,
    reranker_model: str,
    top_k: int,
    retrieval_candidates: int,
    rrf_k: int,
    rerank_max_chars: int,
) -> HybridRetriever:
    settings = Settings(
        chroma_persist_dir=chroma_dir,
        chroma_collection_name=collection_name,
        bm25_index_path=bm25_path,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        top_k=top_k,
        retrieval_candidates=retrieval_candidates,
        rrf_k=rrf_k,
        rerank_max_chars=rerank_max_chars,
    )
    return HybridRetriever(settings=settings)


def get_retriever(settings: Settings = Depends(get_settings)) -> HybridRetriever:
    """Return a cached HybridRetriever configured from application settings."""
    return _cached_retriever(
        chroma_dir=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
        bm25_path=settings.bm25_index_path,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
        top_k=settings.top_k,
        retrieval_candidates=settings.retrieval_candidates,
        rrf_k=settings.rrf_k,
        rerank_max_chars=settings.rerank_max_chars,
    )


def get_ingestion_pipeline(
    settings: Settings = Depends(get_settings),
    retriever: HybridRetriever = Depends(get_retriever),
) -> IngestionPipeline:
    """Return an IngestionPipeline wired to synchronize dense + BM25 indexes."""
    return IngestionPipeline(
        settings=settings,
        on_chunks_updated=retriever.sync_corpus,
        on_document_deleted=retriever.remove_document,
        on_corpus_reset=retriever.reset_indexes,
    )


def get_llm(settings: Settings = Depends(get_settings)) -> BaseLLM:
    """Return the configured LLM adapter."""
    return create_llm(settings)


@lru_cache(maxsize=4)
def _cached_memory(max_turns: int) -> ConversationMemory:
    return ConversationMemory(max_turns=max_turns)


def get_memory(settings: Settings = Depends(get_settings)) -> ConversationMemory:
    """Return shared ConversationMemory instance."""
    return _cached_memory(settings.max_history_turns)


def get_rag_service(
    settings: Settings = Depends(get_settings),
    retriever: HybridRetriever = Depends(get_retriever),
    llm: BaseLLM = Depends(get_llm),
    memory: ConversationMemory = Depends(get_memory),
) -> RAGService:
    """Return a RAGService wired with configured retriever, LLM, and conversation memory."""
    return RAGService(settings=settings, retriever=retriever, llm=llm, memory=memory)
