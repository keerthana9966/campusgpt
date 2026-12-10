"""Dense vector retrieval backed by ChromaDB and BGE embeddings."""

from pathlib import Path
from typing import Any, Protocol

from app.schemas.ingestion import ChunkRecord
from app.schemas.retrieval import RetrievalFilter, RetrievedChunk

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Protocol for text embedding models."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document passages."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        ...


class BGEEmbedder:
    """Lazy-loading SentenceTransformer wrapper for BAAI/bge-small-en-v1.5."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, vec)) for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        prefixed = f"{BGE_QUERY_PREFIX}{query}"
        vector = model.encode([prefixed], normalize_embeddings=True, show_progress_bar=False)[0]
        return list(map(float, vector))


class ChromaDenseStore:
    """Persistent ChromaDB vector store for document chunks."""

    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = "campusgpt_chunks",
        embedder: Embedder | None = None,
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedder: Embedder = embedder or BGEEmbedder(embedding_model_name)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return total number of stored vectors in the collection."""
        return int(self._collection.count())

    def delete_file(self, filename: str) -> None:
        """Delete all vectors belonging to a specific source file."""
        self._collection.delete(where={"file": filename})

    def delete_document(self, document_id: str, filename: str | None = None) -> None:
        """Delete all vectors matching document_id (and legacy records matching filename)."""
        self._collection.delete(where={"document_id": document_id})
        if filename:
            self._collection.delete(where={"file": filename})

    def reset(self) -> None:
        """Drop and recreate the Chroma collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[ChunkRecord]) -> int:
        """Embed and upsert chunks into ChromaDB."""
        if not chunks:
            return 0
        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        embeddings = self.embedder.embed_documents(docs)
        metadatas: list[dict[str, str | int | float | bool]] = [
            {
                "document_id": c.file_hash,
                "file": c.file,
                "page": c.page,
                "section_title": c.section_title,
                "chunk_index": c.chunk_index,
                "content_hash": c.content_hash,
            }
            for c in chunks
        ]
        self._collection.upsert(
            ids=ids,
            documents=docs,
            embeddings=embeddings,  # type: ignore[arg-type]
            metadatas=metadatas,  # type: ignore[arg-type]
        )
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 20,
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense cosine similarity search with optional metadata filters."""
        total = self.count()
        if total == 0 or not query.strip():
            return []

        query_embedding = self.embedder.embed_query(query)
        where = _build_chroma_where(filters)
        n_results = min(top_k, total)

        result = self._collection.query(
            query_embeddings=[query_embedding],  # type: ignore[arg-type]
            n_results=n_results,
            where=where,  # type: ignore[arg-type]
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (result.get("ids") or [[]])[0]
        docs_list = (result.get("documents") or [[]])[0]
        metas_list = (result.get("metadatas") or [[]])[0]
        dists_list = (result.get("distances") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, dist in zip(
            ids_list, docs_list, metas_list, dists_list, strict=False
        ):
            metadata = meta or {}
            raw_page = metadata.get("page", 1)
            page_num = raw_page if isinstance(raw_page, int) else int(str(raw_page or 1))
            # Cosine distance in [0, 2]; convert to similarity in [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - float(dist) / 2.0))
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    file=str(metadata.get("file", "")),
                    page=page_num,
                    section_title=str(metadata.get("section_title", "General")),
                    text=str(doc_text),
                    dense_score=round(similarity, 6),
                    score=round(similarity, 6),
                )
            )
        return chunks


def _build_chroma_where(filters: RetrievalFilter | None) -> dict[str, Any] | None:
    """Translate RetrievalFilter into a ChromaDB `where` clause."""
    if filters is None:
        return None
    clauses: list[dict[str, Any]] = []
    if filters.file:
        clauses.append({"file": filters.file})
    if filters.section_title:
        clauses.append({"section_title": filters.section_title})
    if filters.page is not None:
        clauses.append({"page": filters.page})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}
