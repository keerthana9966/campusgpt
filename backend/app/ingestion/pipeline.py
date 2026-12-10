"""End-to-end document ingestion pipeline orchestrator."""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from app.core.config import Settings
from app.core.logging import get_logger
from app.ingestion.chunker import chunk_pages, sha256_bytes
from app.ingestion.cleaner import clean_pages
from app.ingestion.parsers import SUPPORTED_EXTENSIONS, parse_bytes
from app.ingestion.store import ChunkSink, SQLiteChunkStore
from app.schemas.ingestion import (
    ChunkRecord,
    ClearDocumentsResponse,
    DeleteDocumentResponse,
    DocumentSummary,
    IngestedFileSummary,
    IngestResponse,
)

logger = get_logger("app.ingestion.pipeline")

IndexHook = Callable[[list[ChunkRecord], list[str]], None]
DeleteHook = Callable[[str, str, list[ChunkRecord], list[ChunkRecord] | None], None]
ResetHook = Callable[[], None]


class DocumentNotFoundError(KeyError):
    """Raised when attempting to delete or inspect an unknown document_id."""


class IngestionPipeline:
    """Coordinates parsing, cleaning, chunking, deduplication, and chunk persistence."""

    def __init__(
        self,
        settings: Settings,
        store: ChunkSink | None = None,
        on_chunks_updated: IndexHook | None = None,
        on_document_deleted: DeleteHook | None = None,
        on_corpus_reset: ResetHook | None = None,
    ) -> None:
        self.settings = settings
        default_db = Path(settings.chroma_persist_dir) / "chunks_manifest.db"
        self.store: ChunkSink = store or SQLiteChunkStore(default_db)
        self.on_chunks_updated = on_chunks_updated
        self.on_document_deleted = on_document_deleted
        self.on_corpus_reset = on_corpus_reset

    def ingest_bytes(
        self, filename: str, data: bytes, force: bool = False
    ) -> tuple[IngestedFileSummary, int]:
        """Ingest one file's bytes; returns (summary, chunks_skipped)."""
        file_hash = sha256_bytes(data)
        existing_hash = self.store.get_file_hash(filename)

        if existing_hash == file_hash and not force:
            logger.info("ingest_skipped_duplicate", extra={"extra_fields": {"file": filename}})
            return (
                IngestedFileSummary(
                    file=filename,
                    file_hash=file_hash,
                    status="skipped_duplicate",
                    pages=0,
                    chunks_created=0,
                ),
                0,
            )

        is_reingest = existing_hash is not None
        try:
            pages = parse_bytes(filename=filename, data=data)
            cleaned = clean_pages(pages)
            chunks = chunk_pages(
                cleaned,
                file_hash=file_hash,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            if is_reingest:
                self.store.delete_file_chunks(filename)
            inserted, skipped = self.store.upsert_chunks(filename, file_hash, chunks)
            if self.on_chunks_updated is not None:
                self.on_chunks_updated(self.store.list_chunks(), [filename])

            status: Literal["ingested", "reingested"] = "reingested" if is_reingest else "ingested"
            logger.info(
                "ingest_completed",
                extra={
                    "extra_fields": {
                        "file": filename,
                        "status": status,
                        "pages": len(cleaned),
                        "chunks_created": inserted,
                        "chunks_skipped": skipped,
                    }
                },
            )
            return (
                IngestedFileSummary(
                    file=filename,
                    file_hash=file_hash,
                    status=status,
                    pages=len(cleaned),
                    chunks_created=inserted,
                ),
                skipped,
            )
        except Exception as exc:
            logger.warning(
                "ingest_failed",
                extra={"extra_fields": {"file": filename, "error": str(exc)}},
            )
            return (
                IngestedFileSummary(
                    file=filename,
                    file_hash=file_hash,
                    status="failed",
                    error=str(exc),
                ),
                0,
            )

    def ingest_directory(self, directory: Path, force: bool = False) -> IngestResponse:
        """Recursively ingest all supported documents under directory."""
        if not directory.exists():
            raise FileNotFoundError(f"Directory does not exist: {directory}")

        files = sorted(
            p
            for p in directory.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        return self.ingest_paths(files, force=force)

    def ingest_paths(self, paths: list[Path], force: bool = False) -> IngestResponse:
        """Ingest an explicit list of document paths."""
        results: list[IngestedFileSummary] = []
        total_created = 0
        total_skipped = 0

        for path in paths:
            summary, skipped = self.ingest_bytes(
                filename=path.name, data=path.read_bytes(), force=force
            )
            results.append(summary)
            total_created += summary.chunks_created
            total_skipped += skipped

        return IngestResponse(
            files_processed=len(results),
            chunks_created=total_created,
            chunks_skipped=total_skipped,
            results=results,
        )

    def list_documents(self) -> list[DocumentSummary]:
        """Return all currently ingested documents."""
        return self.store.list_documents()

    def _remove_cached_upload(self, filename: str) -> bool:
        """Delete cached upload under data/raw/uploads if present (never touches samples)."""
        uploads_dir = (Path(self.settings.raw_data_dir) / "uploads").resolve()
        candidate = (uploads_dir / Path(filename).name).resolve()
        if candidate.parent == uploads_dir and candidate.is_file():
            candidate.unlink()
            return True
        return False

    def delete_document(self, document_id: str) -> DeleteDocumentResponse:
        """Remove a document across ChromaDB, BM25, SQLite, and cached uploads."""
        doc = self.store.get_document_by_id(document_id)
        if doc is None:
            raise DocumentNotFoundError(f"Document '{document_id}' not found.")

        doc_chunks = self.store.list_chunks(file_filter=doc.file_name)
        remaining_chunks = [c for c in self.store.list_chunks() if c.file != doc.file_name]

        if self.on_document_deleted is not None:
            self.on_document_deleted(document_id, doc.file_name, remaining_chunks, doc_chunks)

        try:
            removed_rows = self.store.delete_document_by_id(document_id)
        except Exception:
            if self.on_chunks_updated is not None:
                self.on_chunks_updated(self.store.list_chunks(), [doc.file_name])
            raise

        upload_removed = self._remove_cached_upload(doc.file_name)
        logger.info(
            "document_deleted",
            extra={
                "extra_fields": {
                    "document_id": document_id,
                    "file_name": doc.file_name,
                    "chunks_removed": max(removed_rows, len(doc_chunks)),
                    "remaining_chunks": len(remaining_chunks),
                    "upload_removed": upload_removed,
                }
            },
        )
        return DeleteDocumentResponse(
            id=document_id,
            file_name=doc.file_name,
            chunks_removed=max(removed_rows, len(doc_chunks)),
        )

    def clear_all_documents(self) -> ClearDocumentsResponse:
        """Clear all ingested documents from vector, BM25, SQLite, and cached uploads."""
        if self.on_corpus_reset is not None:
            self.on_corpus_reset()
        docs_removed, chunks_removed = self.store.clear_all()

        uploads_dir = Path(self.settings.raw_data_dir) / "uploads"
        uploads_removed = 0
        if uploads_dir.is_dir():
            for item in uploads_dir.iterdir():
                if item.is_file():
                    item.unlink()
                    uploads_removed += 1

        logger.info(
            "corpus_cleared",
            extra={
                "extra_fields": {
                    "documents_removed": docs_removed,
                    "chunks_removed": chunks_removed,
                    "uploads_removed": uploads_removed,
                }
            },
        )
        return ClearDocumentsResponse(
            documents_removed=docs_removed,
            chunks_removed=chunks_removed,
        )
