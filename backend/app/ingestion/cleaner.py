"""Text cleaning utilities: header/footer stripping, de-hyphenation, whitespace normalization."""

import re
from collections import Counter

from app.schemas.ingestion import ParsedPage

_PAGE_NUMBER_RE = re.compile(
    r"^\s*(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*/\s*\d+|-\s*\d+\s*-|\d+)\s*$",
    re.IGNORECASE,
)
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z]{2,})-\s*\n\s*([a-z]{2,})")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def _normalize_edge_line(line: str) -> str:
    """Normalize digits in a header/footer candidate so 'Page 1' and 'Page 2' match."""
    stripped = _MULTI_SPACE_RE.sub(" ", line.strip().lower())
    return re.sub(r"\d+", "#", stripped)


def detect_repeating_headers_footers(pages: list[ParsedPage]) -> tuple[set[str], set[str]]:
    """Find normalized top/bottom lines repeating across at least 60% of multi-page docs."""
    if len(pages) < 3:
        return set(), set()

    first_counts: Counter[str] = Counter()
    last_counts: Counter[str] = Counter()
    for page in pages:
        lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
        if not lines:
            continue
        first_counts[_normalize_edge_line(lines[0])] += 1
        if len(lines) > 1:
            last_counts[_normalize_edge_line(lines[-1])] += 1

    threshold = max(2, int(len(pages) * 0.6))
    headers = {
        line for line, count in first_counts.items() if count >= threshold and len(line) <= 100
    }
    footers = {
        line for line, count in last_counts.items() if count >= threshold and len(line) <= 100
    }
    return headers, footers


def clean_text(text: str) -> str:
    """Repair line-break hyphenation and normalize whitespace."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    dehyphenated = _HYPHEN_BREAK_RE.sub(r"\1\2", normalized)
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in dehyphenated.splitlines()]
    joined = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def clean_pages(pages: list[ParsedPage]) -> list[ParsedPage]:
    """Remove repeating headers/footers and clean text across all pages of a document."""
    headers, footers = detect_repeating_headers_footers(pages)
    cleaned_pages: list[ParsedPage] = []

    for page in pages:
        lines = page.text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()

        if lines and (_normalize_edge_line(lines[0]) in headers or _PAGE_NUMBER_RE.match(lines[0])):
            lines.pop(0)

        if lines and (
            _normalize_edge_line(lines[-1]) in footers or _PAGE_NUMBER_RE.match(lines[-1])
        ):
            lines.pop()

        cleaned_body = clean_text("\n".join(lines))
        if cleaned_body:
            cleaned_pages.append(
                ParsedPage(
                    file=page.file,
                    page=page.page,
                    text=cleaned_body,
                    headings=page.headings,
                )
            )
    return cleaned_pages
