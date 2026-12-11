"""Ingestion API endpoints (`POST /ingest`)."""

from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from app.core.config import Settings, get_settings
from app.core.deps import get_ingestion_pipeline
from app.ingestion.parsers import SUPPORTED_EXTENSIONS
from app.ingestion.pipeline import DocumentNotFoundError, IngestionPipeline
from app.schemas.ingestion import (
    ClearDocumentsResponse,
    DeleteDocumentResponse,
    DocumentSummary,
    IngestedFileSummary,
    IngestResponse,
)

router = APIRouter(tags=["ingestion"])


def require_writable_corpus(settings: Settings = Depends(get_settings)) -> None:
    """Reject corpus mutations (uploads/deletions) when read-only DEMO_MODE is active."""
    if settings.demo_mode:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Document uploads and deletions are disabled in public demo mode.",
        )


@router.post("/ingest", response_model=IngestResponse, summary="Upload and ingest documents")
async def ingest_files(
    files: list[UploadFile] = File(..., description="One or more PDF, DOCX, or TXT files"),
    force: bool = Query(default=False, description="Force re-ingestion of unchanged files"),
    _: None = Depends(require_writable_corpus),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> IngestResponse:
    """Parse, clean, chunk, deduplicate, and store uploaded documents."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one file must be uploaded.",
        )

    results: list[IngestedFileSummary] = []
    total_created = 0
    total_skipped = 0

    for upload in files:
        filename = Path(upload.filename or "untitled").name
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type '{ext}' for '{filename}'.",
            )
        data = await upload.read()
        summary, skipped = pipeline.ingest_bytes(filename=filename, data=data, force=force)
        results.append(summary)
        total_created += summary.chunks_created
        total_skipped += skipped

    return IngestResponse(
        files_processed=len(results),
        chunks_created=total_created,
        chunks_skipped=total_skipped,
        results=results,
    )


@router.get(
    "/documents",
    response_model=list[DocumentSummary],
    summary="List ingested documents and chunk counts",
)
async def list_documents(
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> list[DocumentSummary]:
    """Return currently indexed documents with id, file_name, chunk_count, and ingested_at."""
    return pipeline.list_documents()


@router.delete(
    "/documents/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete an ingested document from all stores",
)
async def delete_document(
    document_id: str,
    _: None = Depends(require_writable_corpus),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> DeleteDocumentResponse:
    """Remove a document from ChromaDB, BM25, SQLite, and cached uploads."""
    try:
        return pipeline.delete_document(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete document '{document_id}': {exc}",
        ) from exc


@router.delete(
    "/documents",
    response_model=ClearDocumentsResponse,
    summary="Clear all ingested documents and indexes",
)
async def clear_documents(
    confirm: bool = Query(default=False, description="Must be true to delete all documents"),
    _: None = Depends(require_writable_corpus),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> ClearDocumentsResponse:
    """Clear all documents from ChromaDB, BM25, SQLite, and cached uploads."""
    if not confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Confirmation required: pass ?confirm=true to clear all documents.",
        )
    try:
        return pipeline.clear_all_documents()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to clear documents: {exc}",
        ) from exc
