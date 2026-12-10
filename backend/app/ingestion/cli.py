"""CLI entrypoint for batch ingestion, document deletion, and index reset."""

import argparse
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.ingestion.pipeline import DocumentNotFoundError, IngestionPipeline
from app.retrieval.hybrid import HybridRetriever


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run ingestion, delete-doc, or reset-index."""
    settings = get_settings()
    configure_logging(settings.log_level)

    parser = argparse.ArgumentParser(description="Manage CampusGPT ingested documents.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path(settings.raw_data_dir),
        help="Directory containing PDF, DOCX, or TXT files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingestion even if file content hash has not changed.",
    )
    parser.add_argument(
        "--delete",
        type=str,
        default=None,
        help="Delete a single document by file_name or document_id (SHA-256 hash).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear all documents from ChromaDB, BM25, and SQLite.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm destructive --reset operation.",
    )
    args = parser.parse_args(argv)

    retriever = HybridRetriever(settings=settings)
    pipeline = IngestionPipeline(
        settings=settings,
        on_chunks_updated=retriever.sync_corpus,
        on_document_deleted=retriever.remove_document,
        on_corpus_reset=retriever.reset_indexes,
    )

    if args.reset:
        if not args.yes:
            print("Refusing to reset index without --yes confirmation.", file=sys.stderr)
            return 2
        cleared = pipeline.clear_all_documents()
        print(cleared.model_dump_json(indent=2))
        return 0

    if args.delete:
        target = args.delete.strip()
        docs = pipeline.list_documents()
        matched = next(
            (d for d in docs if d.id == target or d.file_name == Path(target).name),
            None,
        )
        doc_id = matched.id if matched else target
        try:
            deleted = pipeline.delete_document(doc_id)
        except DocumentNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(deleted.model_dump_json(indent=2))
        return 0

    response = pipeline.ingest_directory(args.dir, force=args.force)
    print(response.model_dump_json(indent=2))
    has_failures = any(r.status == "failed" for r in response.results)
    return 1 if has_failures else 0


if __name__ == "__main__":
    sys.exit(main())
