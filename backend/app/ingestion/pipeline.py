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
from app.schemas.ingestion import ChunkRecord, IngestedFileSummary, IngestResponse

logger = get_logger("app.ingestion.pipeline")

IndexHook = Callable[[list[ChunkRecord], list[str]], None]


class IngestionPipeline:
    """Coordinates parsing, cleaning, chunking, deduplication, and chunk persistence."""

    def __init__(
        self,
        settings: Settings,
        store: ChunkSink | None = None,
        on_chunks_updated: IndexHook | None = None,
    ) -> None:
        self.settings = settings
        default_db = Path(settings.chroma_persist_dir) / "chunks_manifest.db"
        self.store: ChunkSink = store or SQLiteChunkStore(default_db)
        self.on_chunks_updated = on_chunks_updated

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
