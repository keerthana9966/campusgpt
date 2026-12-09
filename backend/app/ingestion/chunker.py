"""Structure-aware recursive chunker with token budgeting and overlap."""

import hashlib
import re
from pathlib import Path

from app.schemas.ingestion import ChunkRecord, ParsedPage

_MARKDOWN_HEADING_RE = re.compile(r"^#{1,4}\s+(.+)$")
_NUMBERED_HEADING_RE = re.compile(r"^(?:Section\s+)?\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,80}$")
_CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9\s,&:/-]{3,65}$")

_ENCODING: object | None
try:
    import tiktoken

    _ENCODING = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENCODING = None


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base with a word-based fallback."""
    if not text:
        return 0
    if _ENCODING is not None:
        try:
            encode_fn = getattr(_ENCODING, "encode", None)
            if callable(encode_fn):
                return len(encode_fn(text))
        except Exception:
            pass
    return max(1, int(len(text.split()) * 1.3))


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest for normalized text."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _is_heading_line(line: str, known_headings: set[str]) -> str | None:
    """Return normalized heading title if line looks like a section heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return None
    if stripped in known_headings:
        return stripped.lstrip("#").strip()
    md_match = _MARKDOWN_HEADING_RE.match(stripped)
    if md_match:
        return md_match.group(1).strip()
    if _NUMBERED_HEADING_RE.match(stripped):
        return stripped
    if _CAPS_HEADING_RE.match(stripped) and not stripped.endswith("."):
        return stripped.title()
    return None


def split_into_sections(page: ParsedPage) -> list[tuple[str, str]]:
    """Split a parsed page into (section_title, section_text) blocks."""
    known = {h.strip() for h in page.headings if h.strip()}
    sections: list[tuple[str, str]] = []
    current_title = "General"
    buffer: list[str] = []

    for line in page.text.splitlines():
        heading = _is_heading_line(line, known)
        if heading:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_title, body))
                buffer = []
            current_title = heading
            buffer.append(line.strip())
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_title, body))

    return sections or [("General", page.text.strip())]


def _recursive_split_units(text: str, max_tokens: int, separators: list[str]) -> list[str]:
    """Recursively split oversized text along natural boundaries down to <= max_tokens."""
    if count_tokens(text) <= max_tokens:
        return [text.strip()] if text.strip() else []

    if not separators:
        words = text.split()
        pieces: list[str] = []
        curr: list[str] = []
        for word in words:
            candidate = " ".join([*curr, word])
            if curr and count_tokens(candidate) > max_tokens:
                pieces.append(" ".join(curr))
                curr = [word]
            else:
                curr.append(word)
        if curr:
            pieces.append(" ".join(curr))
        return pieces

    sep = separators[0]
    parts = [p.strip() for p in text.split(sep) if p.strip()] if sep else list(text)
    if len(parts) <= 1:
        return _recursive_split_units(text, max_tokens, separators[1:])

    units: list[str] = []
    for part in parts:
        if count_tokens(part) <= max_tokens:
            units.append(part)
        else:
            units.extend(_recursive_split_units(part, max_tokens, separators[1:]))
    return units


def _merge_units_with_overlap(units: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """Pack atomic text units into ~chunk_size token chunks with ~chunk_overlap token overlap."""
    if not units:
        return []

    chunks: list[str] = []
    current_units: list[str] = []

    for unit in units:
        candidate = "\n\n".join([*current_units, unit]).strip()
        if current_units and count_tokens(candidate) > chunk_size:
            chunks.append("\n\n".join(current_units).strip())

            # Carry trailing units/words up to chunk_overlap tokens
            overlap_units: list[str] = []
            if chunk_overlap > 0:
                for prev in reversed(current_units):
                    trial = "\n\n".join([prev, *overlap_units]).strip()
                    if count_tokens(trial) <= chunk_overlap:
                        overlap_units.insert(0, prev)
                    else:
                        if not overlap_units:
                            words = prev.split()
                            tail: list[str] = []
                            for w in reversed(words):
                                if count_tokens(" ".join([w, *tail])) <= chunk_overlap:
                                    tail.insert(0, w)
                                else:
                                    break
                            if tail:
                                overlap_units.insert(0, " ".join(tail))
                        break
            current_units = [*overlap_units, unit]
        else:
            current_units.append(unit)

    if current_units:
        final_chunk = "\n\n".join(current_units).strip()
        if final_chunk:
            chunks.append(final_chunk)
    return chunks


def chunk_pages(
    pages: list[ParsedPage],
    file_hash: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[ChunkRecord]:
    """Chunk cleaned document pages using heading-first + recursive token splitting."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    records: list[ChunkRecord] = []
    chunk_idx = 0
    separators = ["\n\n", "\n", ". ", " "]

    for page in pages:
        stem = Path(page.file).stem
        for section_title, section_body in split_into_sections(page):
            units = _recursive_split_units(section_body, chunk_size, separators)
            chunk_texts = _merge_units_with_overlap(units, chunk_size, chunk_overlap)
            for text in chunk_texts:
                c_hash = sha256_text(text)
                chunk_id = f"{stem}__p{page.page}__c{chunk_idx}__{c_hash[:10]}"
                records.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        file=page.file,
                        page=page.page,
                        section_title=section_title,
                        chunk_index=chunk_idx,
                        text=text,
                        token_count=count_tokens(text),
                        content_hash=c_hash,
                        file_hash=file_hash,
                    )
                )
                chunk_idx += 1

    return records
