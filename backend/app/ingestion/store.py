"""Persistent chunk manifest & text store with hash-based deduplication."""

import sqlite3
from pathlib import Path
from typing import Protocol

from app.schemas.ingestion import ChunkRecord, DocumentSummary


class ChunkSink(Protocol):
    """Protocol implemented by chunk storage/indexing backends."""

    def get_file_hash(self, filename: str) -> str | None:
        """Return stored file hash for filename, or None if not yet ingested."""
        ...

    def delete_file_chunks(self, filename: str) -> int:
        """Delete all chunks belonging to filename and return count removed."""
        ...

    def upsert_chunks(
        self, filename: str, file_hash: str, chunks: list[ChunkRecord]
    ) -> tuple[int, int]:
        """Persist chunks deduplicating by content_hash. Returns (inserted, skipped)."""
        ...

    def list_chunks(self, file_filter: str | None = None) -> list[ChunkRecord]:
        """Return persisted chunks, optionally filtered by filename."""
        ...

    def get_document_by_id(self, document_id: str) -> DocumentSummary | None:
        """Look up document metadata by its stable document_id (file_hash)."""
        ...

    def delete_document_by_id(self, document_id: str) -> int:
        """Delete all chunks and manifest rows for document_id; return chunks removed."""
        ...

    def clear_all(self) -> tuple[int, int]:
        """Remove all documents and chunks from SQLite; return (docs_removed, chunks_removed)."""
        ...

    def list_documents(self) -> list[DocumentSummary]:
        """Return summary metadata (id, file_name, chunk_count, ingested_at) for documents."""
        ...


class SQLiteChunkStore:
    """SQLite-backed chunk store tracking file hashes and content-hash deduplication."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ingested_files (
                    file TEXT PRIMARY KEY,
                    file_hash TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    file TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    section_title TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    file_hash TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file);
                """
            )

    def get_file_hash(self, filename: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT file_hash FROM ingested_files WHERE file = ?",
                (filename,),
            ).fetchone()
            return str(row["file_hash"]) if row else None

    def delete_file_chunks(self, filename: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM chunks WHERE file = ?", (filename,))
            conn.execute("DELETE FROM ingested_files WHERE file = ?", (filename,))
            return int(cursor.rowcount)

    def upsert_chunks(
        self, filename: str, file_hash: str, chunks: list[ChunkRecord]
    ) -> tuple[int, int]:
        inserted = 0
        skipped = 0
        with self._connect() as conn:
            existing_hashes = {
                str(r["content_hash"])
                for r in conn.execute("SELECT content_hash FROM chunks").fetchall()
            }
            for chunk in chunks:
                if chunk.content_hash in existing_hashes:
                    skipped += 1
                    continue
                conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, file, page, section_title, chunk_index,
                        text, token_count, content_hash, file_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.file,
                        chunk.page,
                        chunk.section_title,
                        chunk.chunk_index,
                        chunk.text,
                        chunk.token_count,
                        chunk.content_hash,
                        chunk.file_hash,
                    ),
                )
                existing_hashes.add(chunk.content_hash)
                inserted += 1

            conn.execute(
                """
                INSERT INTO ingested_files (file, file_hash)
                VALUES (?, ?)
                ON CONFLICT(file) DO UPDATE SET
                    file_hash = excluded.file_hash,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (filename, file_hash),
            )
        return inserted, skipped

    def list_chunks(self, file_filter: str | None = None) -> list[ChunkRecord]:
        with self._connect() as conn:
            if file_filter:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE file = ? ORDER BY page, chunk_index",
                    (file_filter,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM chunks ORDER BY file, page, chunk_index"
                ).fetchall()
        return [
            ChunkRecord(
                chunk_id=str(row["chunk_id"]),
                file=str(row["file"]),
                page=int(row["page"]),
                section_title=str(row["section_title"]),
                chunk_index=int(row["chunk_index"]),
                text=str(row["text"]),
                token_count=int(row["token_count"]),
                content_hash=str(row["content_hash"]),
                file_hash=str(row["file_hash"]),
            )
            for row in rows
        ]

    def get_document_by_id(self, document_id: str) -> DocumentSummary | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT f.file, f.file_hash, f.updated_at, COUNT(c.chunk_id) AS chunk_count
                FROM ingested_files f
                LEFT JOIN chunks c ON f.file = c.file
                WHERE f.file_hash = ?
                GROUP BY f.file, f.file_hash, f.updated_at
                """,
                (document_id,),
            ).fetchone()
        if not row:
            return None
        return DocumentSummary(
            id=str(row["file_hash"]),
            file_name=str(row["file"]),
            chunk_count=int(row["chunk_count"]),
            ingested_at=str(row["updated_at"]),
        )

    def delete_document_by_id(self, document_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT file FROM ingested_files WHERE file_hash = ?",
                (document_id,),
            ).fetchone()
            if not row:
                return 0
            filename = str(row["file"])
            cursor = conn.execute(
                "DELETE FROM chunks WHERE file_hash = ? OR file = ?",
                (document_id, filename),
            )
            conn.execute(
                "DELETE FROM ingested_files WHERE file_hash = ? OR file = ?",
                (document_id, filename),
            )
            return int(cursor.rowcount)

    def clear_all(self) -> tuple[int, int]:
        with self._connect() as conn:
            docs_cur = conn.execute("DELETE FROM ingested_files")
            chunks_cur = conn.execute("DELETE FROM chunks")
            return int(docs_cur.rowcount), int(chunks_cur.rowcount)

    def list_documents(self) -> list[DocumentSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.file, f.file_hash, f.updated_at, COUNT(c.chunk_id) AS chunk_count
                FROM ingested_files f
                LEFT JOIN chunks c ON f.file = c.file
                GROUP BY f.file, f.file_hash, f.updated_at
                ORDER BY f.file
                """
            ).fetchall()
        return [
            DocumentSummary(
                id=str(row["file_hash"]),
                file_name=str(row["file"]),
                chunk_count=int(row["chunk_count"]),
                ingested_at=str(row["updated_at"]),
            )
            for row in rows
        ]
