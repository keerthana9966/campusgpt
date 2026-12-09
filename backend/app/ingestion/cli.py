"""CLI entrypoint for batch document ingestion (`make ingest`)."""

import argparse
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.hybrid import HybridRetriever


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run batch ingestion over a directory."""
    settings = get_settings()
    configure_logging(settings.log_level)

    parser = argparse.ArgumentParser(description="Ingest documents into CampusGPT.")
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
    args = parser.parse_args(argv)

    retriever = HybridRetriever(settings=settings)
    pipeline = IngestionPipeline(settings=settings, on_chunks_updated=retriever.sync_corpus)
    response = pipeline.ingest_directory(args.dir, force=args.force)
    print(response.model_dump_json(indent=2))
    has_failures = any(r.status == "failed" for r in response.results)
    return 1 if has_failures else 0


if __name__ == "__main__":
    sys.exit(main())
