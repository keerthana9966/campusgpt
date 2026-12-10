"""Sparse BM25 retrieval using rank_bm25 with JSON persistence and metadata filtering."""

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.schemas.ingestion import ChunkRecord
from app.schemas.retrieval import RetrievalFilter, RetrievedChunk

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized lowercase alphanumeric terms."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class BM25Retriever:
    """Persistent BM25 sparse retriever supporting metadata filtering."""

    def __init__(self, index_path: str | Path) -> None:
        self.index_path = Path(index_path)
        self._chunks: list[ChunkRecord] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        if self.index_path.exists():
            self.load()

    @property
    def size(self) -> int:
        """Number of chunks currently indexed."""
        return len(self._chunks)

    def build(self, chunks: list[ChunkRecord]) -> None:
        """Rebuild the BM25 index from the given chunk records and persist to disk."""
        self._chunks = list(chunks)
        self._tokenized_corpus = [tokenize(c.text) for c in self._chunks]
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None
        self.save()

    def save(self) -> None:
        """Persist chunk metadata and text safely as JSON."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [chunk.model_dump() for chunk in self._chunks]
        self.index_path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self) -> None:
        """Load persisted chunks from disk and initialize BM25Okapi."""
        if not self.index_path.exists():
            self._chunks = []
            self._tokenized_corpus = []
            self._bm25 = None
            return
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        self._chunks = [ChunkRecord(**item) for item in raw]
        self._tokenized_corpus = [tokenize(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

    def search(
        self,
        query: str,
        top_k: int = 20,
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Score chunks via BM25, applying optional metadata filters."""
        if self._bm25 is None or not self._chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        scored_indices: list[tuple[int, float]] = []
        small_corpus = len(self._chunks) <= 3
        query_token_set = set(query_tokens)
        for idx, score in enumerate(raw_scores):
            chunk = self._chunks[idx]
            if not _matches_filter(chunk, filters):
                continue
            final_score = float(score)
            if final_score <= 0.0:
                if not small_corpus:
                    continue
                overlap = len(query_token_set & set(self._tokenized_corpus[idx]))
                if overlap == 0:
                    continue
                # BM25Okapi yields <= 0 IDF when a term appears in >= N/2 chunks on tiny corpora.
                final_score = overlap / max(1, len(query_token_set))
            scored_indices.append((idx, final_score))

        scored_indices.sort(key=lambda pair: pair[1], reverse=True)
        results: list[RetrievedChunk] = []
        for idx, score in scored_indices[:top_k]:
            chunk = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    file=chunk.file,
                    page=chunk.page,
                    section_title=chunk.section_title,
                    text=chunk.text,
                    bm25_score=round(score, 6),
                    score=round(score, 6),
                )
            )
        return results


def _matches_filter(chunk: ChunkRecord, filters: RetrievalFilter | None) -> bool:
    """Return True if chunk satisfies all provided metadata filter fields."""
    if filters is None:
        return True
    if filters.file and chunk.file != filters.file:
        return False
    if filters.section_title and chunk.section_title != filters.section_title:
        return False
    return not (filters.page is not None and chunk.page != filters.page)
