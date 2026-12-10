"""Unit and API tests for document parsing, cleaning, chunking, and deduplication."""

from io import BytesIO
from pathlib import Path

import docx
import httpx
import pymupdf
import pytest
from app.core.config import Settings
from app.core.deps import get_ingestion_pipeline
from app.ingestion.chunker import chunk_pages, count_tokens, split_into_sections
from app.ingestion.cleaner import clean_pages, clean_text
from app.ingestion.parsers import (
    FileParseError,
    UnsupportedFileError,
    _looks_like_heading,
    parse_bytes,
)
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.store import SQLiteChunkStore
from app.main import create_app
from app.schemas.ingestion import ParsedPage


def _build_sample_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create a multi-page PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    for content in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), content, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _build_sample_docx_bytes() -> bytes:
    """Create a DOCX file in memory with headings, paragraphs, and a table."""
    document = docx.Document()
    document.add_heading("1. Attendance Policy", level=1)
    document.add_paragraph("Students must maintain at least 75% attendance in every course.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Category"
    table.cell(0, 1).text = "Minimum Attendance"
    table.cell(1, 0).text = "Medical Condonation"
    table.cell(1, 1).text = "65%"
    buf = BytesIO()
    document.save(buf)
    return buf.getvalue()


def test_parse_pdf_docx_and_txt() -> None:
    """Parsers extract text and page metadata for PDF, DOCX, and TXT."""
    pdf_bytes = _build_sample_pdf_bytes(["Page one regulation text.", "Page two placement text."])
    pdf_pages = parse_bytes("rules.pdf", pdf_bytes)
    assert len(pdf_pages) == 2
    assert pdf_pages[0].page == 1
    assert "regulation text" in pdf_pages[0].text

    docx_bytes = _build_sample_docx_bytes()
    docx_pages = parse_bytes("policy.docx", docx_bytes)
    assert len(docx_pages) == 1
    assert "1. Attendance Policy" in docx_pages[0].headings
    assert "Medical Condonation | 65%" in docx_pages[0].text

    txt_pages = parse_bytes("faq.txt", b"First page\fSecond page")
    assert len(txt_pages) == 2
    assert txt_pages[1].page == 2


def test_parse_rejects_unsupported_and_empty_files() -> None:
    """Unsupported extensions and empty payloads raise explicit errors."""
    with pytest.raises(UnsupportedFileError):
        parse_bytes("image.png", b"123")
    with pytest.raises(FileParseError):
        parse_bytes("empty.txt", b"")


def test_cleaner_strips_repeating_headers_footers_and_fixes_hyphenation() -> None:
    """Cleaner removes repeating headers/footers across pages and repairs hyphenation."""
    pages = [
        ParsedPage(
            file="handbook.pdf",
            page=i,
            text=(
                "National Institute Academic Handbook 2026\n"
                f"Section {i} discusses exam-\nination eligibility and grading.\n"
                f"Page {i} of 4"
            ),
        )
        for i in range(1, 5)
    ]
    cleaned = clean_pages(pages)
    assert len(cleaned) == 4
    for page in cleaned:
        assert "National Institute Academic Handbook 2026" not in page.text
        assert "Page " not in page.text
        assert "examination eligibility" in page.text


def test_clean_text_normalizes_whitespace() -> None:
    """clean_text collapses redundant spaces and excess newlines."""
    raw = "Hello   world\r\n\r\n\r\n\r\nNext   paragraph"
    assert clean_text(raw) == "Hello world\n\nNext paragraph"


def test_structure_aware_chunker_preserves_sections_and_overlap() -> None:
    """Chunker splits by headings first and applies token overlap within sections."""
    sec1_body = " ".join(f"alpha{i}" for i in range(45))
    sec2_body = " ".join(f"beta{i}" for i in range(45))
    page = ParsedPage(
        file="regulations.txt",
        page=3,
        text=f"# Grading Rules\n{sec1_body}\n\n# Placement Rules\n{sec2_body}",
    )
    sections = split_into_sections(page)
    assert [title for title, _ in sections] == ["Grading Rules", "Placement Rules"]

    chunks = chunk_pages([page], file_hash="abc123", chunk_size=35, chunk_overlap=10)
    assert len(chunks) >= 4
    grading_chunks = [c for c in chunks if c.section_title == "Grading Rules"]
    placement_chunks = [c for c in chunks if c.section_title == "Placement Rules"]
    assert len(grading_chunks) >= 2
    assert len(placement_chunks) >= 2
    assert all(c.page == 3 and c.file == "regulations.txt" for c in chunks)
    assert all(count_tokens(c.text) <= 45 for c in chunks)

    # Verify overlap words carry from end of chunk 0 into chunk 1 in Grading Rules
    first_tail = grading_chunks[0].text.split()[-3:]
    assert any(word in grading_chunks[1].text for word in first_tail)


def test_pipeline_deduplication_and_reingest(tmp_path: Path) -> None:
    """Re-ingesting identical files skips; modified files replace stale chunks cleanly."""
    settings = Settings(
        _env_file=None,
        chroma_persist_dir=str(tmp_path / "chroma"),
        chunk_size=120,
        chunk_overlap=20,
    )
    store = SQLiteChunkStore(tmp_path / "chunks.db")
    pipeline = IngestionPipeline(settings=settings, store=store)

    doc_v1 = b"# Placement Policy\nStudents may hold at most one dream offer and one core offer."
    summary1, skipped1 = pipeline.ingest_bytes("placement.txt", doc_v1)
    assert summary1.status == "ingested"
    assert summary1.chunks_created == 1
    assert skipped1 == 0

    # Duplicate upload with identical content
    summary2, _ = pipeline.ingest_bytes("placement.txt", doc_v1)
    assert summary2.status == "skipped_duplicate"
    assert len(store.list_chunks("placement.txt")) == 1

    # Different filename with identical chunk text deduplicates at chunk content_hash level
    summary_dup_chunk, skipped_dup = pipeline.ingest_bytes("placement_copy.txt", doc_v1)
    assert summary_dup_chunk.chunks_created == 0
    assert skipped_dup == 1

    # Modified file triggers re-ingestion and replaces old chunks
    doc_v2 = b"# Placement Policy\nStudents may hold up to two offers under the 2026 rules."
    summary3, _ = pipeline.ingest_bytes("placement.txt", doc_v2)
    assert summary3.status == "reingested"
    stored = store.list_chunks("placement.txt")
    assert len(stored) == 1
    assert "two offers" in stored[0].text


async def test_post_ingest_endpoint_and_directory_cli(tmp_path: Path) -> None:
    """POST /ingest accepts multipart uploads and rejects invalid extensions."""
    settings = Settings(
        _env_file=None,
        app_env="test",
        llm_provider="mock",
        chroma_persist_dir=str(tmp_path / "chroma"),
        chunk_size=200,
        chunk_overlap=30,
    )
    app = create_app(settings)
    app.dependency_overrides[get_ingestion_pipeline] = lambda: IngestionPipeline(
        settings=settings, store=SQLiteChunkStore(tmp_path / "chunks.db")
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/ingest",
            files=[("files", ("sample.txt", b"# Rules\nAttendance minimum is 75%.", "text/plain"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["files_processed"] == 1
        assert body["chunks_created"] == 1
        assert body["results"][0]["status"] == "ingested"

        docs_resp = await client.get("/documents")
        assert docs_resp.status_code == 200
        docs_list = docs_resp.json()
        assert len(docs_list) == 1
        assert docs_list[0]["file_name"] == "sample.txt"
        assert docs_list[0]["chunk_count"] == 1
        assert docs_list[0]["id"]
        assert docs_list[0]["ingested_at"]

        bad_resp = await client.post(
            "/ingest",
            files=[("files", ("bad.exe", b"mz", "application/octet-stream"))],
        )
        assert bad_resp.status_code == 400


def test_looks_like_heading_ignores_bold_inline_fragments() -> None:
    """Bold mid-sentence fragments are rejected while real section headings are kept."""
    assert _looks_like_heading(
        "13.0 ATTENDANCE REQUIREMENTS AND DETENTION POLICY:",
        size=11.0,
        median_size=11.0,
        is_bold=True,
    )
    assert _looks_like_heading(
        "❖ Courses to be Offered:",
        size=11.0,
        median_size=11.0,
        is_bold=True,
    )
    assert not _looks_like_heading(
        "semester shall stand cancelled, including all academic credentials",
        size=11.0,
        median_size=11.0,
        is_bold=True,
    )
    assert not _looks_like_heading(
        "End Examination (SEE).",
        size=11.0,
        median_size=11.0,
        is_bold=True,
    )
    assert not _looks_like_heading(
        "the next semester.",
        size=11.0,
        median_size=11.0,
        is_bold=True,
    )
