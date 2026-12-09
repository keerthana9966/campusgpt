"""Ingestion API endpoints (`POST /ingest`)."""

from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from app.core.config import Settings, get_settings
from app.ingestion.parsers import SUPPORTED_EXTENSIONS
from app.ingestion.pipeline import IngestionPipeline
from app.schemas.ingestion import IngestedFileSummary, IngestResponse

router = APIRouter(tags=["ingestion"])


def get_ingestion_pipeline(settings: Settings = Depends(get_settings)) -> IngestionPipeline:
    """Dependency returning an IngestionPipeline instance."""
    return IngestionPipeline(settings=settings)


@router.post("/ingest", response_model=IngestResponse, summary="Upload and ingest documents")
async def ingest_files(
    files: list[UploadFile] = File(..., description="One or more PDF, DOCX, or TXT files"),
    force: bool = Query(default=False, description="Force re-ingestion of unchanged files"),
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
