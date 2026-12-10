"""Pydantic schemas for document ingestion, chunk records, and document management."""

from typing import Literal

from pydantic import BaseModel, Field


class ParsedPage(BaseModel):
    """Extracted text and heading hints from a single document page."""

    file: str
    page: int = Field(ge=1)
    text: str
    headings: list[str] = Field(default_factory=list)


class ChunkRecord(BaseModel):
    """A single structure-aware chunk with provenance and deduplication hashes."""

    chunk_id: str
    file: str
    page: int = Field(ge=1)
    section_title: str = "General"
    chunk_index: int = Field(ge=0)
    text: str
    token_count: int = Field(ge=0)
    content_hash: str
    file_hash: str


class IngestedFileSummary(BaseModel):
    """Per-file outcome returned by the ingestion pipeline."""

    file: str
    file_hash: str
    status: Literal["ingested", "skipped_duplicate", "reingested", "failed"]
    pages: int = Field(default=0, ge=0)
    chunks_created: int = Field(default=0, ge=0)
    error: str | None = None


class IngestResponse(BaseModel):
    """Response schema for POST /ingest and batch directory ingestion."""

    files_processed: int = Field(ge=0)
    chunks_created: int = Field(ge=0)
    chunks_skipped: int = Field(ge=0)
    results: list[IngestedFileSummary] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    """Canonical representation of an ingested document returned by GET /documents."""

    id: str
    file_name: str
    chunk_count: int = Field(ge=0)
    ingested_at: str


class DeleteDocumentResponse(BaseModel):
    """Response returned when deleting a single ingested document."""

    status: Literal["deleted"] = "deleted"
    id: str
    file_name: str
    chunks_removed: int = Field(ge=0)


class ClearDocumentsResponse(BaseModel):
    """Response returned when resetting the entire corpus."""

    status: Literal["cleared"] = "cleared"
    documents_removed: int = Field(ge=0)
    chunks_removed: int = Field(ge=0)
