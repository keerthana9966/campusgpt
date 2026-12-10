"""Document parsers for PDF (PyMuPDF), DOCX (python-docx), and plain text."""

import re
from io import BytesIO
from pathlib import Path
from typing import Any

import docx
import pymupdf

from app.schemas.ingestion import ParsedPage

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class UnsupportedFileError(ValueError):
    """Raised when a document extension is not supported."""


class FileParseError(RuntimeError):
    """Raised when a document cannot be parsed."""


def parse_document(path: Path) -> list[ParsedPage]:
    """Parse a document from disk into a list of ParsedPage objects."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return parse_bytes(filename=path.name, data=path.read_bytes())


def parse_bytes(filename: str, data: bytes) -> list[ParsedPage]:
    """Parse raw document bytes into ParsedPage records."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported file extension '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if not data:
        raise FileParseError(f"File '{filename}' is empty.")

    if ext == ".pdf":
        return _parse_pdf(filename, data)
    if ext == ".docx":
        return _parse_docx(filename, data)
    return _parse_text(filename, data)


_NUMBERED_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*|[IVX]+)[.):\s]")


def _looks_like_heading(
    text: str, size: float, median_size: float, is_bold: bool
) -> bool:
    """Distinguish section headings from short bold inline sentence fragments."""
    cleaned = text.strip()
    if not cleaned or len(cleaned) > 100 or cleaned[0].islower():
        return False
    if cleaned.endswith((",", ";")):
        return False

    is_numbered = bool(_NUMBERED_HEADING_RE.match(cleaned))
    is_bullet_heading = cleaned.startswith(("❖", "■", "▪")) and cleaned.endswith(":")

    if size >= median_size * 1.15:
        return not (cleaned.endswith(".") and not is_numbered)

    if is_bold and len(cleaned.split()) <= 10:
        if is_numbered or is_bullet_heading or cleaned.endswith(":"):
            return True
        if cleaned.endswith("."):
            return False
        # Standalone short ALL-CAPS or Title Case header without trailing clause continuation
        words = [w for w in cleaned.split() if any(ch.isalpha() for ch in w)]
        return bool(words) and (
            cleaned.isupper() or all(w[0].isupper() for w in words[:3])
        )
    return False


def _extract_pdf_headings(page: pymupdf.Page) -> list[str]:
    """Identify candidate headings on a PDF page using font size and boldness heuristics."""
    headings: list[str] = []
    try:
        page_dict: dict[str, Any] = page.get_text("dict")
    except Exception:
        return headings

    span_sizes: list[float] = []
    candidates: list[tuple[str, float, bool]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_text_parts: list[str] = []
            max_size = 0.0
            is_bold = False
            for span in line.get("spans", []):
                txt = str(span.get("text", "")).strip()
                if not txt:
                    continue
                size = float(span.get("size", 0.0))
                flags = int(span.get("flags", 0))
                span_sizes.append(size)
                max_size = max(max_size, size)
                if flags & 16 or "bold" in str(span.get("font", "")).lower():
                    is_bold = True
                line_text_parts.append(txt)
            line_text = " ".join(line_text_parts).strip()
            if line_text:
                candidates.append((line_text, max_size, is_bold))

    if not span_sizes:
        return headings

    sorted_sizes = sorted(span_sizes)
    median_size = sorted_sizes[len(sorted_sizes) // 2]
    for text, size, is_bold in candidates:
        if _looks_like_heading(text, size, median_size, is_bold):
            headings.append(text)
    return headings


def _parse_pdf(filename: str, data: bytes) -> list[ParsedPage]:
    """Parse PDF bytes page-by-page with PyMuPDF."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise FileParseError(f"Failed to open PDF '{filename}': {exc}") from exc

    pages: list[ParsedPage] = []
    with doc:
        for idx in range(len(doc)):
            page = doc.load_page(idx)
            text = str(page.get_text("text") or "").strip()
            if not text:
                continue
            headings = _extract_pdf_headings(page)
            pages.append(ParsedPage(file=filename, page=idx + 1, text=text, headings=headings))

    if not pages:
        raise FileParseError(f"No extractable text found in PDF '{filename}'.")
    return pages


def _has_page_break(paragraph: Any) -> bool:
    """Detect explicit or rendered page breaks inside a python-docx paragraph XML."""
    xml = paragraph._p.xml
    return 'w:type="page"' in xml or "w:lastRenderedPageBreak" in xml


def _parse_docx(filename: str, data: bytes) -> list[ParsedPage]:
    """Parse DOCX bytes preserving headings, tables, and page breaks."""
    try:
        document = docx.Document(BytesIO(data))
    except Exception as exc:
        raise FileParseError(f"Failed to open DOCX '{filename}': {exc}") from exc

    pages: list[ParsedPage] = []
    current_lines: list[str] = []
    current_headings: list[str] = []
    page_num = 1

    for para in document.paragraphs:
        if _has_page_break(para) and current_lines:
            pages.append(
                ParsedPage(
                    file=filename,
                    page=page_num,
                    text="\n".join(current_lines).strip(),
                    headings=current_headings,
                )
            )
            page_num += 1
            current_lines = []
            current_headings = []

        text = para.text.strip()
        if not text:
            continue
        style_name = para.style.name if para.style and para.style.name else ""
        if style_name.startswith(("Heading", "Title")):
            current_headings.append(text)
        current_lines.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                current_lines.append(row_text)

    if current_lines:
        pages.append(
            ParsedPage(
                file=filename,
                page=page_num,
                text="\n".join(current_lines).strip(),
                headings=current_headings,
            )
        )

    if not pages:
        raise FileParseError(f"No extractable text found in DOCX '{filename}'.")
    return pages


def _parse_text(filename: str, data: bytes) -> list[ParsedPage]:
    """Parse UTF-8 plain text or markdown, splitting on form-feed page breaks if present."""
    raw_text = data.decode("utf-8", errors="replace")
    segments = raw_text.split("\f") if "\f" in raw_text else [raw_text]
    pages: list[ParsedPage] = []
    for idx, segment in enumerate(segments, start=1):
        cleaned = segment.strip()
        if cleaned:
            pages.append(ParsedPage(file=filename, page=idx, text=cleaned, headings=[]))

    if not pages:
        raise FileParseError(f"No extractable text found in text file '{filename}'.")
    return pages
